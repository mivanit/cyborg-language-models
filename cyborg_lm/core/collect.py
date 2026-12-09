"""Run the model over a corpus and keep every nonzero SAE activation."""

from __future__ import annotations

import math

import numpy as np
import torch
from jaxtyping import Float, Int, UInt8
from muutils.json_serialize import serializable_dataclass
from torch import Tensor

from cyborg_lm.core.data import FOLDS, Corpus, Rows
from cyborg_lm.core.model import Bundle
from cyborg_lm.core.progress import bar
from cyborg_lm.core.records import Record

N_BINS: int = 10
"""Activation strengths are reported in ten bins of a latent's census scale."""

type Dense = Float[np.ndarray, "rows width"]
type Bins = UInt8[np.ndarray, "rows width"]


@serializable_dataclass
class Acts(Record):
    """Nonzero activations of every latent, stored latent by latent.

    Latent ``f`` owns entries ``indptr[f]:indptr[f + 1]`` of ``positions`` and
    ``values``. A position is ``window * width + column`` over content tokens
    (BOS excluded), ascending within a latent.

    The census fold measures each latent on text nothing else is fitted to:
    ``scales`` is the 99th percentile of its nonzero activations (NaN if it
    never fired there), ``census_active`` how often it fired, and
    ``census_bins`` its histogram over the ten strength bins.
    """

    n_windows: int
    width: int
    indptr: Int[np.ndarray, " latents_plus_one"]
    positions: Int[np.ndarray, " active"]
    values: Float[np.ndarray, " active"]
    scales: Float[np.ndarray, " latents"]
    census_active: Int[np.ndarray, " latents"]
    census_bins: Int[np.ndarray, "latents bins"]
    census_positions: int

    def dense(self, latent: int, rows: Rows) -> Dense:
        """One latent's activations on the chosen windows."""
        entries: slice = slice(self.indptr[latent], self.indptr[latent + 1])
        flat: Float[np.ndarray, " positions"] = np.zeros(
            self.n_windows * self.width, dtype=np.float32
        )
        flat[self.positions[entries]] = self.values[entries]
        return flat.reshape(self.n_windows, self.width)[rows]

    def bins(self, latent: int, values: Dense) -> Bins:
        """Strength bin of each activation: 0 where silent, else 1 to 10.

        Activations at or above the census scale all land in the top bin.
        """
        scale: float = float(self.scales[latent])
        assert math.isfinite(scale), f"latent {latent} never fired on the census fold"
        scaled: Dense = np.ceil(values * N_BINS / scale)
        return np.where(values > 0, np.clip(scaled, 1, N_BINS), 0).astype(np.uint8)

    def rate(self, latent: int) -> float:
        """Share of census tokens on which the latent fires."""
        return float(self.census_active[latent]) / self.census_positions


def census_scale(values: Float[np.ndarray, " active"]) -> tuple[float, list[int]]:
    """Estimate a latent's 99th-percentile activation and its ten-bin histogram.

    The estimate comes from 1,024 log-spaced bins rather than a sort, so it can
    be accumulated in one streaming pass over a large census. Order statistics
    are interpolated in log space within a bin, and the true minimum and
    maximum are kept exactly. The histogram counts each log bin at its centre.
    """
    n_bins: int = 1024
    acts: Float[Tensor, " active"] = torch.from_numpy(values).float()
    smallest: Float[Tensor, ""] = acts.min()
    largest: Float[Tensor, ""] = acts.max()
    # Binning is done in float32 like the activations; quantiles in float64.
    step32: Float[Tensor, ""] = (largest.log() - smallest.log()) / n_bins
    index: Int[Tensor, " active"] = (
        ((acts.log() - smallest.log()) / step32.clamp(min=torch.finfo().tiny))
        .floor()
        .long()
        .clamp(0, n_bins - 1)
    )
    counts: Int[Tensor, " bins"] = torch.bincount(index, minlength=n_bins)
    cumulative: Float[Tensor, " bins"] = counts.double().cumsum(0)
    low: Float[Tensor, ""] = smallest.double().log()
    high: Float[Tensor, ""] = largest.double().log()
    step: Float[Tensor, ""] = (high - low) / n_bins

    def order_statistic(rank: int) -> Float[Tensor, ""]:
        """Value of the ``rank``-th smallest activation, read off the histogram."""
        if rank <= 0:
            return low.exp()
        if rank >= len(values) - 1:
            return high.exp()
        found: int = int(torch.searchsorted(cumulative, float(rank), right=True))
        bin_index: int = min(found, n_bins - 1)
        before: Float[Tensor, ""] = (
            cumulative[bin_index - 1]
            if bin_index
            else torch.zeros((), dtype=torch.float64)
        )
        inside: Float[Tensor, ""] = ((rank - before + 0.5) / counts[bin_index]).clamp(
            0, 1
        )
        return (low + (bin_index + inside) * step).exp()

    rank: float = 0.99 * (len(values) - 1)
    below: int = math.floor(rank)
    lower: Float[Tensor, ""] = order_statistic(below)
    upper: Float[Tensor, ""] = order_statistic(min(below + 1, len(values) - 1))
    scale: Float[Tensor, ""] = (
        (lower + (rank - below) * (upper - lower))
        .clamp(min=smallest.double(), max=largest.double())
        .float()
    )
    centres: Float[Tensor, " bins"] = (
        low + (torch.arange(n_bins, dtype=torch.float64) + 0.5) * step
    ).exp()
    labels: Int[Tensor, " bins"] = (
        torch.ceil(centres * N_BINS / scale.double()).clamp(1, N_BINS).long() - 1
    )
    histogram: Int[Tensor, " ten"] = torch.zeros(N_BINS, dtype=torch.long).scatter_add_(
        0, labels, counts
    )
    return float(scale), histogram.tolist()


@torch.no_grad()
def collect(
    bundle: Bundle, corpus: Corpus, batch_size: int, census: Acts | None = None
) -> Acts:
    """Encode every window with the SAE and store the nonzero activations.

    Census statistics come from this corpus's census fold, unless ``census``
    supplies ones measured elsewhere: activations collected on a second corpus
    must be binned on the same scales as the first.
    """
    n_latents: int = bundle.sae.cfg.d_sae
    latents: list[Int[np.ndarray, " active"]] = []
    positions: list[Int[np.ndarray, " active"]] = []
    values: list[Float[np.ndarray, " active"]] = []
    start: int
    for start in bar(
        range(0, len(corpus.tokens), batch_size), desc="collect", unit="batch"
    ):
        tokens: Int[Tensor, "batch context"] = torch.from_numpy(
            corpus.tokens[start : start + batch_size]
        ).to(bundle.device)
        acts: Float[Tensor, "batch width latents"] = bundle.sae.encode(
            bundle.residual(tokens)
        )[:, 1:].float()
        window: Int[Tensor, " active"]
        column: Int[Tensor, " active"]
        latent: Int[Tensor, " active"]
        window, column, latent = acts.nonzero(as_tuple=True)
        latents.append(latent.cpu().numpy())
        positions.append(((start + window) * corpus.width + column).cpu().numpy())
        values.append(acts[window, column, latent].cpu().numpy())
    all_latents: Int[np.ndarray, " active"] = np.concatenate(latents)
    # Batches arrive in position order, so a stable sort keeps positions ascending.
    order: Int[np.ndarray, " active"] = np.argsort(all_latents, kind="stable")
    indptr: Int[np.ndarray, " latents_plus_one"] = np.concatenate(
        ([0], np.cumsum(np.bincount(all_latents, minlength=n_latents)))
    )
    sorted_positions: Int[np.ndarray, " active"] = np.concatenate(positions)[order]
    sorted_values: Float[np.ndarray, " active"] = np.concatenate(values)[order]
    if census is not None:
        return Acts(
            n_windows=len(corpus.tokens),
            width=corpus.width,
            indptr=indptr,
            positions=sorted_positions,
            values=sorted_values,
            scales=census.scales,
            census_active=census.census_active,
            census_bins=census.census_bins,
            census_positions=census.census_positions,
        )
    scales: Float[np.ndarray, " latents"] = np.full(n_latents, np.nan, dtype=np.float32)
    active: Int[np.ndarray, " latents"] = np.zeros(n_latents, dtype=np.int64)
    histograms: Int[np.ndarray, "latents bins"] = np.zeros(
        (n_latents, N_BINS), dtype=np.int64
    )
    in_census: np.ndarray = corpus.folds == FOLDS.index("census")
    index: int
    for index in bar(range(n_latents), desc="census scales", unit="latent"):
        entries: slice = slice(indptr[index], indptr[index + 1])
        fired: Float[np.ndarray, " active"] = sorted_values[entries][
            in_census[sorted_positions[entries] // corpus.width]
        ]
        if len(fired):
            scales[index], histograms[index] = census_scale(fired)
            active[index] = len(fired)
    return Acts(
        n_windows=len(corpus.tokens),
        width=corpus.width,
        indptr=indptr,
        positions=sorted_positions,
        values=sorted_values,
        scales=scales,
        census_active=active,
        census_bins=histograms,
        census_positions=int(in_census.sum()) * corpus.width,
    )


def on_values(
    acts: Acts, corpus: Corpus
) -> tuple[Float[np.ndarray, " latents"], Float[np.ndarray, " latents"]]:
    """Each latent's mean activation when it fires, and how often it fires.

    Both are measured on fit and tune. A program only says whether a latent
    fires; the mean is the strength the replacement writes when it does. The
    rate gives the average contribution of latents that have no program.
    """
    n_latents: int = len(acts.indptr) - 1
    rows: Rows = np.concatenate((corpus.rows("fit"), corpus.rows("tune")))
    chosen: np.ndarray = np.zeros(acts.n_windows, dtype=bool)
    chosen[rows] = True
    keep: np.ndarray = chosen[acts.positions // acts.width]
    latent: Int[np.ndarray, " active"] = np.repeat(
        np.arange(n_latents), np.diff(acts.indptr)
    )[keep]
    counts: Int[np.ndarray, " latents"] = np.bincount(latent, minlength=n_latents)
    totals: Float[np.ndarray, " latents"] = np.bincount(
        latent, weights=acts.values[keep].astype(np.float64), minlength=n_latents
    )
    means: Float[np.ndarray, " latents"] = totals / np.maximum(counts, 1)
    rates: Float[np.ndarray, " latents"] = counts / (len(rows) * acts.width)
    return means.astype(np.float32), rates.astype(np.float32)
