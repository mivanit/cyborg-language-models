"""Least-squares initialisation of the replacement against the true residual stream."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import numpy as np
import torch
from jaxtyping import Float, Int
from sae_lens import SAE
from torch import Tensor

from cyborg_lm.core.model import Residual
from cyborg_lm.core.replacement.batch import Batch
from cyborg_lm.core.replacement.masks import Fired
from cyborg_lm.core.replacement.model import Replacement

type Regression = tuple[
    Float[Tensor, "batch content inputs"], Float[Tensor, "batch content width"]
]
"""Inputs and residual-stream targets of one batch, BOS position removed."""


@torch.no_grad()
def fit_affine(
    batches: Iterable[Regression],
) -> tuple[Float[Tensor, "inputs width"], Float[Tensor, " width"]]:
    """Least-squares linear map with intercept, accumulated batch by batch.

    Solved in float64 from the normal equations, with a ridge of ``1e-6`` times
    the mean squared input on the map and none on the intercept.
    """
    gram: Float[Tensor, "augmented augmented"] | None = None
    moment: Float[Tensor, "augmented width"] | None = None
    features: Tensor
    targets: Tensor
    for features, targets in batches:
        ones: Tensor = torch.ones_like(features[..., :1])
        x: Tensor = torch.cat((features, ones), dim=-1).double().flatten(0, -2)
        y: Tensor = targets.double().flatten(0, -2)
        gram = x.T @ x if gram is None else gram + x.T @ x
        moment = x.T @ y if moment is None else moment + x.T @ y
    assert gram is not None and moment is not None
    gram.diagonal()[:-1].add_(1e-6 * float(gram.diagonal()[:-1].mean()))
    solution: Tensor = torch.linalg.solve(gram, moment).float()
    return solution[:-1].contiguous(), solution[-1].contiguous()


@torch.no_grad()
def fit_programs(
    batches: Iterable[Regression], prior: Float[Tensor, "programs width"]
) -> Float[Tensor, "programs width"]:
    """Least-squares write vectors for binary firings, shrunk toward ``prior``.

    The ridge on each program is ``0.05`` times its firing count (at least one),
    so a program that fires rarely keeps a vector close to its prior. Each
    batch's products are formed in float32, where counts of firings are exact,
    then summed and solved in float64 on the prior's device: with thousands of
    programs the system is too ill-conditioned to solve in float32.
    """
    n: int = len(prior)
    gram: Float[Tensor, "programs programs"] = torch.zeros(
        n, n, dtype=torch.float64, device=prior.device
    )
    moment: Float[Tensor, "programs width"] = torch.zeros(
        prior.shape, dtype=torch.float64, device=prior.device
    )
    features: Tensor
    targets: Tensor
    for features, targets in batches:
        x: Tensor = features.float().flatten(0, -2)
        y: Tensor = targets.float().flatten(0, -2)
        gram += (x.T @ x).double()
        moment += (x.T @ y).double()
    ridge: Float[Tensor, " programs"] = 0.05 * gram.diagonal().clamp(min=1)
    gram.diagonal().add_(ridge)
    return torch.linalg.solve(gram, moment + ridge[:, None] * prior.double())


@torch.no_grad()
def initialize(
    replacement: Replacement,
    sae: SAE,
    batches: Callable[[], Iterator[Batch]],
    on_values: Float[np.ndarray, " latents"],
    rates: Float[np.ndarray, " latents"],
) -> None:
    """Fit the replacement to the true residual stream, programs first.

    With programs: ``W`` starts as the SAE decoder; the bias is the decoder bias
    plus the average contribution of every latent that has no program; then the
    vectors of latents with programs are refitted by least squares, with the
    decoder rows as prior. A member that never fired on fit and tune (on-value
    zero) has no column to fit and keeps its decoder row.

    The readout is then fitted to whatever the programs leave unexplained.
    ``batches`` is called once per pass and must yield the same windows each time.
    """
    device: torch.device = replacement.W.device
    if replacement.W.requires_grad:
        members: Int[Tensor, " members"] = replacement.members
        n: int = len(members)
        replacement.W.copy_(sae.W_dec)
        replacement.on_values.copy_(torch.from_numpy(on_values))
        unexplained: Float[Tensor, " latents"] = (
            replacement.on_values * torch.from_numpy(rates).to(device)
        )
        unexplained[members] = 0
        replacement.bias.copy_(sae.b_dec + unexplained @ sae.W_dec)
        scales: Float[Tensor, " members"] = replacement.on_values[members]
        decoder: Float[Tensor, "members width"] = replacement.W[members]
        prior: Float[Tensor, "programs width"] = torch.cat(
            (scales[:, None] * decoder, torch.zeros_like(replacement.V))
        )

        def program_regressions() -> Iterator[Regression]:
            """Firings against the residual stream minus the fixed bias."""
            batch: Batch
            for batch in batches():
                fired: Fired = batch.fired[:, 1:].clone()
                fired[..., :n] *= (scales > 0).float()
                yield fired, (batch.residual - replacement.bias)[:, 1:]

        solution: Float[Tensor, "programs width"] = fit_programs(
            program_regressions(), prior
        )
        replacement.W[members] = torch.where(
            (scales > 0)[:, None],
            solution[:n] / scales.double().clamp(min=1e-12)[:, None],
            decoder.double(),
        ).float()
        replacement.V.copy_(solution[n:].float())
    if replacement.A is not None:

        def readout_regressions() -> Iterator[Regression]:
            """Embeddings against what the program write leaves over."""
            batch: Batch
            for batch in batches():
                rest: Residual = batch.residual - replacement.write(batch.fired)
                yield replacement.inputs(batch.embeddings)[:, 1:], rest[:, 1:]

        replacement.A[:], replacement.c[:] = fit_affine(readout_regressions())
