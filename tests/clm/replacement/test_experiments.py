"""The arms of the replacement experiment on a tiny model."""

from __future__ import annotations

import numpy as np
from helpers import model_corpus

from cyborg_lm.clm.config import Arm, Training
from cyborg_lm.clm.replacement.experiments import ArmResult, Columns, columns, run_arm
from cyborg_lm.core.collect import collect, on_values
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.model import Bundle
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.replacement.masks import Masks

FOLDS: list[str] = (
    ["fit"] * 12 + ["tune"] * 6 + ["train"] * 24 + ["dev"] * 4 + ["lm_test"] * 6
)
TRAINING: Training = Training(
    hidden=8, batch_size=4, init_windows=16, dev_evals=2, lrs=[1e-2], seeds=[0]
)


def test_each_arm_trains_and_extras_change_the_start(bundle: Bundle):
    """All six arms train with their intended columns and distinct starting losses."""
    corpus: Corpus = model_corpus(FOLDS)
    means, rates = on_values(collect(bundle, corpus, batch_size=8), corpus)
    programs: list[Program] = [
        Program(latent=latent, kind="lists", family="unigram") for latent in (1, 3, 6)
    ] + [Program(latent=3, kind="python", family="swarm", extra=True)]
    rng: np.random.Generator = np.random.default_rng(0)
    masks: Masks = Masks.build(
        iter(rng.random((4, len(FOLDS), 4)) < 0.3), n_windows=len(FOLDS), context=5
    )
    starts: dict[str, float] = {}
    name: str
    arm: Arm
    for name, arm in {
        "alone": Arm(firing="none", masks="none", extras=False, readout="embed1"),
        "oracle": Arm(firing="oracle", masks="none", extras=False, readout="embed1"),
        "programs": Arm(firing="program", masks="built", extras=False, readout="mlp2"),
        "extras": Arm(firing="program", masks="built", extras=True, readout="mlp2"),
        "shuffled": Arm(
            firing="shuffled_extras", masks="built", extras=True, readout="mlp2"
        ),
        "random": Arm(
            firing="random_tokens", masks="none", extras=False, readout="embed1"
        ),
    }.items():
        chosen: Columns = columns(
            arm, bundle, programs, masks, rates, corpus, block=8, seed=0
        )
        result: ArmResult = run_arm(
            bundle, corpus, chosen, TRAINING.settings(arm, 1e-2, 0), means, rates
        )
        assert result.dev.kl.shape == (4,) and result.lm_test.kl.shape == (6,)
        assert result.trained.dev_steps == [0, 3, 6]
        assert np.isfinite(result.trained.dev_kl).all()
        starts[name] = result.trained.dev_kl[0]
        extra_rows: int = result.trained.weights["V"].shape[0]
        assert extra_rows == (1 if name in ("extras", "shuffled") else 0)
        members: list[int] = result.trained.weights["members"].tolist()
        every: list[int] = np.flatnonzero(rates).tolist()
        assert members == {"alone": [], "oracle": every, "random": every}.get(
            name, [1, 3, 6]
        )
    assert len(set(starts.values())) == 6
