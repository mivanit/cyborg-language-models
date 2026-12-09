"""Readers for the published program set and rendered token lists."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest
from helpers import native

from cyborg_lm.clm.programs.published import (
    RENDERED_LIST,
    PublishedPrograms,
    RenderedList,
    read_ablation_programs,
    read_programs,
)
from cyborg_lm.core.data import FOLDS, Corpus
from cyborg_lm.core.programs.program import Program


class FakeHub:
    """Stands in for the dataset reader: a dictionary of JSON items by path."""

    def __init__(self, items: dict[str, Any]) -> None:
        """Store fixture payloads under their published dataset paths."""
        self.items: dict[str, Any] = items

    def json(self, path: str) -> Any:
        """Return the decoded fixture item for a dataset path."""
        return self.items[path]


def sha(text: str) -> str:
    """Hash source text using the publisher's UTF-8 representation."""
    return hashlib.sha256(text.encode()).hexdigest()


def dataset() -> dict[str, Any]:
    """A set with two members and three extra columns, one source filed for two latents."""
    sources: dict[str, str] = {
        name: f"def feature(prefix):\n    return prefix[-1] == {name!r}\n"
        for name in ("m0", "m5", "A", "B")
    }

    def row(name: str, **more: Any) -> dict[str, Any]:
        """Bind candidate metadata to the fixture source and its digest."""
        return {
            "family": "swarm",
            "candidate_id": f"main:{name}",
            "source": {
                "url": f"sources/{sha(sources[name])}.json",
                "sha256": sha(sources[name]),
                "verified": True,
            },
        } | more

    items: dict[str, Any] = {
        f"sources/{sha(text)}.json": {"source": text, "sha256": sha(text)}
        for text in sources.values()
    }
    items["set.json"] = {
        "predictors": [row("m0", latent=0), row("m5", latent=5)],
        "extras": [
            row("A", occurrences=2, parent_latents=[0, 5]),
            row("B", occurrences=1, parent_latents=[5]),
        ],
    }
    # The run interleaves the repeated source: A (latent 0), B, A (latent 5).
    items["run.json"] = {
        "extra_rules": {
            "sha256": [sha(sources["A"]), sha(sources["B"]), sha(sources["A"])],
            "parents": [0, 5, 5],
        }
    }
    return items


def test_program_set_is_read_in_the_runs_column_order():
    """Imported extras retain repeated sources and the run's recorded parent order."""
    # The reader only needs json(); this stand-in does no network I/O.
    hub: Any = FakeHub(dataset())
    programs: PublishedPrograms = read_programs(hub, "set.json", "run.json")
    assert [p.latent for p in programs.members] == [0, 5]
    assert [(p.latent, p.variant) for p in programs.extras] == [
        (0, "main:A"),
        (5, "main:B"),
        (5, "main:A"),
    ]
    assert all(p.extra for p in programs.extras)
    assert not any(p.extra for p in programs.members)
    assert len(programs.columns) == 5 and "'m5'" in programs.columns[1].source


def test_a_changed_source_or_a_different_extra_order_is_refused():
    """Source corruption and mismatched extra-column metadata fail during import."""
    items: dict[str, Any] = dataset()
    path: str = items["set.json"]["predictors"][0]["source"]["url"]
    items[path] = items[path] | {"source": "def feature(prefix):\n    return True\n"}
    hub: Any = FakeHub(items)
    with pytest.raises(AssertionError, match="hashes to"):
        read_programs(hub, "set.json", "run.json")
    items = dataset()
    items["run.json"]["extra_rules"]["parents"] = [5, 5, 0]
    hub: Any = FakeHub(items)
    with pytest.raises(AssertionError, match="parents"):
        read_programs(hub, "set.json", "run.json")
    items = dataset()
    items["run.json"]["extra_rules"]["sha256"].pop()
    hub: Any = FakeHub(items)
    with pytest.raises(AssertionError, match="which extras"):
        read_programs(hub, "set.json", "run.json")


def test_ablation_programs_are_found_through_the_catalog():
    """Each latent gets its explainer's original candidate; a rendering wins over a record."""
    written: str = "def feature(prefix):\n    return prefix[-1] == 'w'\n"
    rendered: str = "def feature(prefix):\n    return prefix[-1] == 'r'\n"
    items: dict[str, Any] = {
        "ablate/table.json": {
            "programs": {
                "features": [
                    {"feature": 7, "type": "list"},
                    {"feature": 2, "type": "llm"},
                ]
            }
        },
        "size/catalog.json.gz": {
            "candidates": [
                {
                    "candidate_id": "main:2:original:llm",
                    "family": "LLM program",
                    "source_url": f"sources/{sha(written)}.json",
                },
                {
                    "candidate_id": "main:7:original:list",
                    "family": "Bigram list",
                    "source_url": "records/unused.json",
                    "rendered_source_url": f"sources/{sha(rendered)}.json",
                },
                {
                    "candidate_id": "main:7:original:llm",
                    "family": "LLM program",
                    "source_url": f"sources/{sha(written)}.json",
                },
            ]
        },
        f"size/sources/{sha(written)}.json": {"source": written},
        f"size/sources/{sha(rendered)}.json": {"source": rendered},
    }
    hub: Any = FakeHub(items)
    programs: list[Program] = read_ablation_programs(
        hub, "ablate/table.json", "size/catalog.json.gz"
    )
    assert [(p.latent, p.family, p.source) for p in programs] == [
        (7, "Bigram list", rendered),
        (2, "LLM program", written),
    ]
    assert programs[0].variant == "main:7:original:list" and not programs[0].extra
    items[f"size/sources/{sha(written)}.json"] = {"source": rendered}
    with pytest.raises(AssertionError, match="hashes to"):
        read_ablation_programs(hub, "ablate/table.json", "size/catalog.json.gz")


def render(tokens: list[str], previous: list[str], pairs: list[tuple[str, str]]) -> str:
    """A token list as the paper's exporter wrote it."""
    return (
        RENDERED_LIST
        + f"TOKENS = set({tuple(sorted(set(tokens)))!r})\n"
        + f"PREVIOUS = set({tuple(sorted(set(previous)))!r})\n"
        + f"PAIRS = set({tuple(sorted(set(pairs)))!r})\n"
        + "\ndef feature(prefix: list[str]) -> bool:\n"
        + "    prev = prefix[-2] if len(prefix) > 1 else '<START>'\n"
        + "    score = float(prefix[-1] in TOKENS or prev in PREVIOUS"
        + " or (prev, prefix[-1]) in PAIRS)\n"
        + "    return score >= 0.5\n"
    )


def test_rendered_lists_fire_exactly_as_their_python_does():
    """Parsed list evaluation matches Python across random rules and unusual tokens."""
    vocab: list[str] = ["<bos>", " a", "b\n", "'q'", " a", "é", "-"] + [
        f" w{i}" for i in range(6)
    ]
    rng: np.random.Generator = np.random.default_rng(0)
    tokens: np.ndarray = rng.integers(1, len(vocab), (200, 9))
    tokens[:, 0] = 0
    corpus: Corpus = Corpus(
        tokens=tokens,
        folds=np.full(200, FOLDS.index("fit")),
        docs=np.arange(200),
        vocab=vocab,
    )
    rows: np.ndarray = np.arange(200)
    words: list[str] = sorted(set(vocab[1:])) + [" unseen"]
    fired: int = 0
    for _ in range(40):
        source: str = render(
            rng.choice(words, rng.integers(0, 3)).tolist(),
            rng.choice(words, rng.integers(0, 2)).tolist(),
            [
                (rng.choice(words + ["<START>"]).item(), rng.choice(words).item())
                for _ in range(rng.integers(0, 5))
            ],
        )
        rendered: RenderedList | None = RenderedList.parse(source)
        assert rendered is not None
        fast: np.ndarray = rendered.fires(corpus, rows)
        assert np.array_equal(fast, native(source, corpus.strings(rows))), source
        fired += int(fast.sum())
    assert fired > 500
    constant: str = RENDERED_LIST + (
        "def feature(prefix: list[str]) -> bool:\n    return True\n"
    )
    always: RenderedList | None = RenderedList.parse(constant)
    assert always is not None and always.fires(corpus, rows).all()
    assert RenderedList.parse("def feature(prefix):\n    return True\n") is None
