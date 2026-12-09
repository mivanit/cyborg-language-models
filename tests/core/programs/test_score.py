"""Scoring a program against its latent."""

from __future__ import annotations

import numpy as np
import pytest

from cyborg_lm.core.collect import Acts
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.programs.program import Fires, Program, ProgramError
from cyborg_lm.core.programs.score import Metrics, Scored, metrics, score


def test_metrics_weight_recall_by_strength():
    """Recovering a stronger activation earns more recall at the same ordinary F1."""
    actual: np.ndarray = np.array([True, True, False, False])
    bins: np.ndarray = np.array([10, 1, 0, 0], dtype=np.uint8)
    strong: Metrics = metrics(actual, np.array([True, False, True, False]), bins)
    weak: Metrics = metrics(actual, np.array([False, True, True, False]), bins)
    assert strong.f1 == weak.f1 == 0.5
    assert strong.weighted_recall == pytest.approx(10 / 11)
    assert strong.wf1 > weak.wf1
    assert metrics(actual, np.zeros(4, dtype=bool), bins).wf1 == 0.0


def test_a_crashing_program_scores_zero(corpus: Corpus, acts: Acts):
    """Execution failure records its message, zero firings and zero score."""

    def crash(source: str, sequences: list[list[str]]) -> Fires:
        """Fail before producing any predictions."""
        raise ProgramError("boom")

    program: Program = Program(latent=0, kind="python", family="llm", source="broken")
    scored: Scored = score(program, corpus, acts, "fit", crash)
    assert (
        scored.error == "boom" and scored.metrics.wf1 == 0.0 and not scored.fires.any()
    )
