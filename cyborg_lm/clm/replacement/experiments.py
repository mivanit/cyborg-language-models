"""Train and measure one arm of the replacement experiment.

An arm says what decides where vectors are written (nothing, the programs'
masks, the SAE's own latents, or one of the two controls), whether extras take
part, and which readout is added. Everything else is the core's: this module only chooses the latents,
the source of firings and the settings, then calls ``train`` and ``evaluate``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from jaxtyping import Float
from sae_lens import SAE
from torch import Tensor

from cyborg_lm.clm.config import Arm
from cyborg_lm.clm.replacement.controls import random_tokens, shuffled_extras
from cyborg_lm.core.config import TrainConfig
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Bundle, Residual, Tokens
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.replacement.evaluate import Evaluation, evaluate
from cyborg_lm.core.replacement.masks import Fired, Firings, Masks, program_firings
from cyborg_lm.core.replacement.model import Replacement
from cyborg_lm.core.replacement.train import Trained, train


def oracle(sae: SAE, members: list[int]) -> Firings:
    """Fire exactly where the SAE's own latents do: the best any program could."""

    def firings(rows: Rows, tokens: Tokens, residual: Residual) -> Fired:
        """Encode the clean residual stream; nothing fires at BOS."""
        fired: Tensor = (sae.encode(residual)[..., members] > 0).float()
        fired[:, 0] = 0
        return fired

    return firings


def silent(rows: Rows, tokens: Tokens, residual: Residual) -> Fired:
    """No programs at all: the firings of a readout trained alone."""
    return residual.new_zeros((*tokens.shape, 0), dtype=torch.float32)


@dataclass
class Columns:
    """What an arm's replacement is built from.

    ``members`` are the latents that write a vector, ``extra_parents`` the
    latent each extra belongs to, and ``firings`` says where they fire.
    """

    members: list[int]
    extra_parents: list[int]
    firings: Firings


def columns(
    arm: Arm,
    bundle: Bundle,
    programs: list[Program],
    masks: Masks | None,
    rates: Float[np.ndarray, " latents"],
    corpus: Corpus,
    block: int,
    seed: int,
) -> Columns:
    """Choose an arm's latents and its source of firings.

    A program arm writes for every latent that has a program, and for the
    extras if the arm uses them; the masks hold members first, then extras.
    The oracle arm writes for every latent that fired on fit and tune. An arm
    with no firings has only its readout.

    The controls take ``seed``. Random token sets replace the oracle's firings
    on the oracle's latents. Shuffled extras are a program arm whose extras
    fire at random tokens, moved within ``block`` windows of ``corpus``.
    """
    if arm.firing == "none":
        return Columns([], [], silent)
    if arm.firing in ("oracle", "random_tokens"):
        latents: list[int] = np.flatnonzero(rates).tolist()
        sources: dict[str, Callable[[], Firings]] = {
            "oracle": lambda: oracle(bundle.sae, latents),
            "random_tokens": lambda: random_tokens(latents, rates, seed, bundle.device),
        }
        return Columns(latents, [], sources[arm.firing]())
    assert masks is not None, "a program arm needs masks"
    members: list[int] = [p.latent for p in programs if not p.extra]
    parents: list[int] = [p.latent for p in programs if p.extra and arm.extras]
    if arm.firing == "shuffled_extras":
        assert parents, "shuffled extras need an arm with extras"
        masks = shuffled_extras(masks, corpus, len(members), seed, block)
    return Columns(
        members,
        parents,
        program_firings(masks, len(members) + len(parents), bundle.device),
    )


@dataclass
class ArmResult:
    """A trained arm and its losses on the two held-out folds."""

    trained: Trained
    dev: Evaluation
    lm_test: Evaluation


def run_arm(
    bundle: Bundle,
    corpus: Corpus,
    chosen: Columns,
    settings: TrainConfig,
    means: Float[np.ndarray, " latents"],
    rates: Float[np.ndarray, " latents"],
) -> ArmResult:
    """Initialise and train one replacement, then measure it on dev and lm_test."""
    replacement: Replacement = Replacement(
        bundle.model.cfg.d_model,
        bundle.sae.cfg.d_sae,
        chosen.members,
        chosen.extra_parents,
        settings.readout,
        settings.hidden,
        settings.seed,
    ).to(bundle.device)
    trained: Trained = train(
        bundle, corpus, replacement, chosen.firings, means, rates, settings
    )
    return ArmResult(
        trained,
        evaluate(
            bundle,
            corpus,
            replacement,
            None,
            chosen.firings,
            "dev",
            settings.batch_size,
        ),
        evaluate(
            bundle,
            corpus,
            replacement,
            None,
            chosen.firings,
            "lm_test",
            settings.batch_size,
        ),
    )
