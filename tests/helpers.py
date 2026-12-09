"""Helpers shared by the core and paper-layer tests: tiny corpora and a trusted runner."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from jaxtyping import Bool, Int

from cyborg_lm.core.collect import Acts
from cyborg_lm.core.config import LLMConfig
from cyborg_lm.core.data import FOLDS, Corpus
from cyborg_lm.core.programs.program import Fires, ProgramError

EXPLANATION_FOLDS: tuple[str, ...] = ("census", "fit", "tune", "val", "test")
EXAMPLE: Path = Path(__file__).parents[1] / "example.toml"

LLM: LLMConfig = LLMConfig(
    model="fake",
    rounds=3,
    max_tokens=100,
    max_spend=1.0,
    prices=[1.0, 2.0],
    seed=42,
    examples=10,
    weak_examples=3,
    lexicon_rows=20,
)
ONLY_B: str = "def feature(prefix):\n    return prefix[-1] == 'b'\n"
EXACT: str = (
    "def feature(prefix):\n    return prefix[-1] == 'b' or prefix[-2:] == ['x', 'a']\n"
)


def acts_from(fires: Fires, corpus: Corpus) -> Acts:
    """Activations of a single latent that fires with strength one where told."""
    positions: Int[np.ndarray, " active"] = np.flatnonzero(fires.ravel())
    census: Bool[np.ndarray, " windows"] = corpus.folds == FOLDS.index("census")
    active: int = int(fires[census].sum())
    return Acts(
        n_windows=len(corpus.tokens),
        width=corpus.width,
        indptr=np.array([0, len(positions)]),
        positions=positions,
        values=np.ones(len(positions), dtype=np.float32),
        scales=np.ones(1, dtype=np.float32),
        census_active=np.array([active]),
        census_bins=np.array([[0] * 9 + [active]]),
        census_positions=int(census.sum()) * corpus.width,
    )


def model_corpus(folds: list[str], seed: int = 42) -> Corpus:
    """Random token windows for the tiny model, one document per window."""
    rng: np.random.Generator = np.random.default_rng(seed)
    tokens: Int[np.ndarray, "windows context"] = np.column_stack(
        [np.zeros(len(folds), dtype=int), rng.integers(1, 16, size=(len(folds), 4))]
    )
    return Corpus(
        tokens=tokens,
        folds=np.array([FOLDS.index(fold) for fold in folds]),
        docs=np.arange(len(folds)),
        vocab=[str(token) for token in range(16)],
    )


def native(source: str, sequences: list[list[str]]) -> Fires:
    """Run program source in this interpreter: fast, and only for trusted test code.

    Like the sandbox, it pads the rows of shorter sequences with ``False``.
    """
    namespace: dict = {}
    fires: Fires = np.zeros((len(sequences), max(map(len, sequences))), dtype=bool)
    try:
        exec(source, namespace)
        index: int
        s: list[str]
        for index, s in enumerate(sequences):
            fires[index, : len(s)] = [
                namespace["feature"](s[: i + 1]) for i in range(len(s))
            ]
    except Exception as failure:
        raise ProgramError(repr(failure)) from failure
    return fires


def install_harness(
    monkeypatch: pytest.MonkeyPatch, task: str, requests: list[tuple[str, str]]
) -> list[dict[str, Any]]:
    """Put a stand-in for lm-eval in place and return the settings it is called with.

    Its ``simple_evaluate`` asks the model for the likelihood of each
    ``(context, continuation)`` in ``requests`` and reports them as one sample.
    """
    harness: ModuleType = ModuleType("lm_eval")
    api: ModuleType = ModuleType("lm_eval.api.model")
    calls: list[dict[str, Any]] = []

    class HarnessModel:
        """Stands in for the harness's base class."""

    def evaluate(**settings: Any) -> dict[str, Any]:
        """Record harness options and score the supplied continuation requests."""
        calls.append(settings)
        scores: list[tuple[float, bool]] = settings["model"].loglikelihood(
            [SimpleNamespace(args=request) for request in requests]
        )
        return {
            "results": {task: {"acc_norm,none": 0.5}},
            "samples": {task: [{"doc_id": 0, "resps": scores}]},
            "configs": {task: {"num_fewshot": settings["num_fewshot"]}},
            "versions": {task: 1},
        }

    harness.__dict__.update(simple_evaluate=evaluate, __version__="fixture")
    api.__dict__["LM"] = HarnessModel
    monkeypatch.setitem(sys.modules, "lm_eval", harness)
    monkeypatch.setitem(sys.modules, "lm_eval.api.model", api)
    return calls
