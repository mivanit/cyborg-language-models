"""The pooled mask builder against the core's serial one, comparison, the paper's masks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import model_corpus, native

from cyborg_lm.clm.config import MasksConfig
from cyborg_lm.clm.programs.published import RENDERED_LIST
from cyborg_lm.clm.replacement.masks import (
    Agreement,
    OriginalMasks,
    build,
    compare,
    read_original_masks,
    window_slice,
)
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.replacement.masks import Masks, program_masks

LISTED: str = (
    RENDERED_LIST
    + "TOKENS = set(('3', '7'))\nPREVIOUS = set(('11',))\nPAIRS = set((('2', '5'),))\n"
    + "\ndef feature(prefix: list[str]) -> bool:\n"
    + "    prev = prefix[-2] if len(prefix) > 1 else '<START>'\n"
    + "    score = float(prefix[-1] in TOKENS or prev in PREVIOUS"
    + " or (prev, prefix[-1]) in PAIRS)\n"
    + "    return score >= 0.5\n"
)
# Fails on any window whose first token is "9".
PICKY: str = "def feature(prefix):\n    return [True][prefix[0] == '9']\n"


def programs() -> list[Program]:
    """Mix native lists, rendered lists and Python rules with one failing predicate."""
    python: list[Program] = [
        Program(
            latent=i,
            kind="python",
            family="swarm",
            source=f"def feature(prefix):\n    return prefix[-1] == '{i + 1}'\n",
        )
        for i in range(7)
    ]
    return [
        *python,
        Program(latent=7, kind="python", family="unigram", source=LISTED),
        Program(latent=8, kind="lists", family="bigram", pairs=[["<START>", "4"]]),
        Program(latent=9, kind="python", family="swarm", source=PICKY),
    ]


def test_pooled_build_equals_the_serial_one_and_resumes(tmp_path: Path):
    """Parallel blocks match serial masks and completed blocks are reused intact."""
    corpus: Corpus = model_corpus(["train"] * 23)
    config: MasksConfig = MasksConfig(block=5, workers=3, group=4)
    built: Masks = build(programs(), corpus, native, config, tmp_path / "cache")
    serial: Masks = Masks.join(
        [
            program_masks(
                programs(), corpus, np.arange(start, min(start + 5, 23)), native
            )
            for start in range(0, 23, 5)
        ]
    )
    assert np.array_equal(built.ptr, serial.ptr)
    assert np.array_equal(built.idx, serial.idx)
    assert np.array_equal(built.crashed, serial.crashed)
    assert built.crashed[:9].sum() == 0 and 0 < built.crashed[9] <= 5
    assert built.take(np.arange(23))[..., 7].sum() > 0  # the rendered list fired
    assert sorted(p.name for p in (tmp_path / "cache").iterdir()) == sorted(
        f"{i}.{kind}" for i in range(5) for kind in ("zanj", "failed.json")
    )
    failures: list[dict] = [
        failure
        for i in range(5)
        for failure in json.loads((tmp_path / "cache" / f"{i}.failed.json").read_text())
    ]
    assert len(failures) == built.crashed[9]
    assert all(f["column"] == 9 and f["latent"] == 9 and f["error"] for f in failures)

    def refuse(source: str, sequences: list[list[str]]) -> np.ndarray:
        """Expose any attempt to execute a program from a cached block."""
        raise AssertionError("a finished block was run again")

    again: Masks = build(programs(), corpus, refuse, config, tmp_path / "cache")
    assert np.array_equal(again.idx, built.idx)


def test_comparison_counts_differences_by_column():
    """Agreement reports identify changed columns and respect sliced window ranges."""
    rng: np.random.Generator = np.random.default_rng(3)
    fires: np.ndarray = rng.random((4, 9, 6)) < 0.4  # programs, windows, width
    changed: np.ndarray = fires.copy()
    changed[1, 2, 3] = not changed[1, 2, 3]
    changed[3] = False
    first: Masks = Masks.build(iter(fires), n_windows=9, context=7)
    second: Masks = Masks.build(iter(changed), n_windows=9, context=7)
    same: Agreement = compare(first, first)
    assert same.differing.tolist() == [] and same.both.sum() == fires.sum()
    found: Agreement = compare(first, second)
    assert found.differing.tolist() == [1, 3]
    assert found.only_first[3] == fires[3].sum() and found.only_second[3] == 0
    assert found.only_first[1] + found.only_second[1] == 1
    assert found.both[0] == fires[0].sum() and found.both[2] == fires[2].sum()

    part: Masks = window_slice(first, 4, 7)
    assert np.array_equal(part.take(np.arange(3)), first.take(np.arange(4, 7)))
    assert (
        compare(part, window_slice(second, 4, 7)).only_first[3] == fires[3, 4:7].sum()
    )


def test_original_masks_load_into_the_core_layout(tmp_path: Path):
    """Published sparse arrays retain firings and column metadata in the new layout."""
    rng: np.random.Generator = np.random.default_rng(2)
    fires: np.ndarray = rng.random((5, 6, 7)) < 0.3  # programs, windows, width
    ours: Masks = Masks.build(iter(fires), n_windows=6, context=8)
    np.save(tmp_path / "val.ptr.npy", ours.ptr)
    np.save(tmp_path / "val.idx.npy", ours.idx.astype(np.uint16))

    def read(name: str) -> bytes:
        """One file of the mask directory."""
        return (tmp_path / name).read_bytes()

    manifest: dict[str, Any] = {
        "splits": {
            "val": {"n_rows": 6, "n_ctx": 8, "n_cols": 5, "tokens_sha256": "abc"}
        },
        "columns": {
            "latent": [0, 4, 9],
            "rule_parent": [4, 4],
            "rule_sha": ["s1", "s2"],
        },
        "files_sha256": {
            name: hashlib.sha256(read(name)).hexdigest()
            for name in ("val.ptr.npy", "val.idx.npy")
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    original: OriginalMasks = read_original_masks(read, "val")
    assert np.array_equal(original.masks.take(np.arange(6)), ours.take(np.arange(6)))
    assert original.latents == [0, 4, 9] and original.extra_parents == [4, 4]
    assert original.tokens_sha256 == "abc" and original.masks.idx.dtype == np.int32

    # A file that is not the one the manifest recorded is refused.
    np.save(tmp_path / "val.idx.npy", ours.idx.astype(np.uint16)[::-1])
    with pytest.raises(AssertionError, match="val.idx.npy is not the file"):
        read_original_masks(read, "val")
