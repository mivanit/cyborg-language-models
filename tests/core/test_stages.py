"""One run through the stages on a tiny model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import EXAMPLE, model_corpus, native

from cyborg_lm.core import stages
from cyborg_lm.core.collect import Acts
from cyborg_lm.core.config import Config
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.explainers.swarm import Swarm
from cyborg_lm.core.model import Bundle
from cyborg_lm.core.programs.program import Program, read_programs
from cyborg_lm.core.replacement.masks import Masks
from cyborg_lm.core.replacement.train import Trained

EXTRA: str = "def feature(prefix):\n    return prefix[-1] in ('3', '7')\n"


def test_stages_run_end_to_end(
    tmp_path: Path, bundle: Bundle, monkeypatch: pytest.MonkeyPatch
):
    """Selected lists and a submitted extra reach trained weights and saved reports."""
    text: str = EXAMPLE.read_text()
    for old, new in (
        ('"runs/example"', '"run"'),
        ("hidden = 16384", "hidden = 8"),
        ("batch_size = 32", "batch_size = 4"),
        ("init_windows = 4096", "init_windows = 16"),
        ("min_firing_rate = 1e-4", "min_firing_rate = 0.02"),
    ):
        assert old in text
        text = text.replace(old, new)
    (tmp_path / "run.toml").write_text(text)
    config: Config = Config.read(tmp_path / "run.toml")
    folds: list[str] = (
        ["census"] * 40 + ["fit"] * 40 + ["tune"] * 20 + ["val"] * 20 + ["test"] * 20
    )
    folds += ["train"] * 24 + ["dev"] * 8 + ["lm_test"] * 8
    corpus: Corpus = model_corpus(folds)
    corpus.save(config.run / "corpus.zanj")
    monkeypatch.setattr(stages, "load", lambda model: bundle)

    for stage in ("collect", "lists"):
        stages.STAGES[stage](config)
    # A swarm worker files one extra for the first latent that has a program.
    lists: list[Program] = stages.written_programs(config.run)
    swarm: Swarm = Swarm(
        corpus,
        Acts.read(config.run / "acts.zanj"),
        config.llm,
        native,
        config.run / "swarm",
        {program.latent: program for program in lists},
    )
    parent: int = swarm.next("worker1")["latent"]
    swarm.score("worker1", parent, EXTRA, extra=True)
    for stage in ("select", "masks", "train", "eval"):
        stages.STAGES[stage](config)

    selected: list[Program] = read_programs(config.run / "selected.jsonl")
    assert selected and all(p.kind == "lists" and "val" in p.wf1 for p in selected)
    assert len({p.latent for p in selected}) == len(selected)
    extras: list[Program] = read_programs(config.run / "extras.jsonl")
    assert [(e.latent, e.source) for e in extras] == [(parent, EXTRA)]
    trained: Trained = Trained.read(config.run / "replacement.zanj")
    assert trained.weights["extra_parents"].tolist() == [parent]
    assert trained.weights["V"].shape == (1, 16) and len(trained.dev_kl) == 7
    masks: Masks = Masks.read(config.run / "masks.zanj")
    assert masks.n_columns == len(selected) + 1 and masks.crashed.sum() == 0
    results: dict = json.loads((config.run / "results.json").read_text())
    assert set(results["explanations"]) == {
        "unigram-insample",
        "unigram-heldout",
        "bigram-insample",
        "bigram-heldout",
        "selected",
    }
    assert results["replacement"]["kl"] > 0
    assert "| selected |" in (config.run / "results.md").read_text()
