"""How well a program predicts a latent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, UInt8
from muutils.json_serialize import serializable_dataclass

from cyborg_lm.core.collect import Acts, Dense
from cyborg_lm.core.config import FoldName
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.programs.program import (
    Fires,
    Program,
    ProgramError,
    RunPython,
    run_program,
)
from cyborg_lm.core.records import Record

F1_CUTS: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
"""Methods are compared by the share of latents scoring above each of these."""


@serializable_dataclass
class Metrics(Record):
    """Agreement between a program and a latent over a set of positions.

    ``wf1`` is the score programs are judged by: the harmonic mean of precision
    and ``weighted_recall``, where each caught firing counts by its strength
    bin. Missing a strong firing costs more than missing a weak one.
    """

    positive: int
    predicted: int
    tp: int
    precision: float
    recall: float
    f1: float
    weighted_recall: float
    wf1: float


def metrics(
    actual: Bool[np.ndarray, "*positions"],
    predicted: Bool[np.ndarray, "*positions"],
    bins: UInt8[np.ndarray, "*positions"],
) -> Metrics:
    """Score predictions against firings; every ratio with a zero denominator is zero."""
    tp: int = int((actual & predicted).sum())
    positive: int = int(actual.sum())
    marked: int = int(predicted.sum())
    precision: float = tp / marked if marked else 0.0
    weight: np.ndarray = np.where(actual, bins, 0).astype(np.float64)
    total: float = float(weight.sum())
    weighted_recall: float = float(weight[predicted].sum()) / total if total else 0.0
    both: float = precision + weighted_recall
    return Metrics(
        positive=positive,
        predicted=marked,
        tp=tp,
        precision=precision,
        recall=tp / positive if positive else 0.0,
        f1=2 * tp / (positive + marked) if positive + marked else 0.0,
        weighted_recall=weighted_recall,
        wf1=2 * precision * weighted_recall / both if both else 0.0,
    )


@dataclass
class Scored:
    """A program's score on one fold, with the predictions behind it.

    ``error`` is the program's own failure, if it had one; its predictions are
    then all false, so a crashing program scores zero.
    """

    metrics: Metrics
    fires: Fires
    error: str | None


def measure(
    program: Program,
    corpus: Corpus,
    acts: Acts,
    fold: FoldName,
    run_python: RunPython,
) -> Scored:
    """Run a program on one fold and compare it with the latent it predicts."""
    rows: Rows = corpus.rows(fold)
    values: Dense = acts.dense(program.latent, rows)
    error: str | None = None
    fires: Fires
    try:
        fires = run_program(program, corpus, rows, run_python)
    except ProgramError as failure:
        error = str(failure)
        fires = np.zeros(values.shape, dtype=bool)
    measured: Metrics = metrics(values > 0, fires, acts.bins(program.latent, values))
    return Scored(measured, fires, error)


def score(
    program: Program,
    corpus: Corpus,
    acts: Acts,
    fold: FoldName,
    run_python: RunPython,
) -> Scored:
    """Measure a program on one fold and write the scores into the program."""
    scored: Scored = measure(program, corpus, acts, fold, run_python)
    program.f1[fold] = scored.metrics.f1
    program.wf1[fold] = scored.metrics.wf1
    return scored


def share_above(scores: list[float]) -> dict[float, float]:
    """Share of scores above each cut in ``F1_CUTS``."""
    values: np.ndarray = np.array(scores, dtype=np.float64)
    return {cut: float((values > cut).mean()) for cut in F1_CUTS}
