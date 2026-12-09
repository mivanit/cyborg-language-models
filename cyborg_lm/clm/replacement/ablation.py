"""Programs as stand-ins for SAE latents, with nothing trained.

The residual stream at the SAE's layer is replaced by an SAE reconstruction
built from chosen latents, and the rest of the model predicts the next token
from it. Each row is one way of giving the *member* latents (those that have a
program) their values; in all but the full SAE every other latent is zero.

- ``clean``: the untouched model.
- ``sae``: the SAE's own reconstruction, every latent at its true activation.
- ``reference``: members at their true activations. The other rows are read
  against this one.
- ``oracle``: members at their on-value wherever they truly fire: the best a
  program that only says "fires" could do.
- ``cyborg``: members at their on-value wherever their program fires.
- ``mean``: members at their average activation, at every token.
- ``zero``: nothing written, so only the decoder bias is left.

The model always runs on the reconstruction itself. What the SAE fails to
reconstruct is never added back, there is no readout and there are no extras.
"""

from __future__ import annotations

import numpy as np
import torch
from jaxtyping import Float, Int
from muutils.json_serialize import serializable_dataclass
from sae_lens import SAE
from torch import Tensor

from cyborg_lm.clm.config import AblationConfig
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Bundle, Logits, Residual
from cyborg_lm.core.progress import bar
from cyborg_lm.core.records import Record
from cyborg_lm.core.replacement.batch import Batch, make_batch
from cyborg_lm.core.replacement.evaluate import losses
from cyborg_lm.core.replacement.masks import Firings

type Written = Float[Tensor, "batch context members"]
"""The value each member latent is given at each token."""

ROWS: tuple[str, ...] = (
    "clean",
    "sae",
    "reference",
    "oracle",
    "cyborg",
    "mean",
    "zero",
)
"""The rows, in the order they are reported."""


def ablation_rows(corpus: Corpus, config: AblationConfig) -> Rows:
    """One window from each of ``config.windows`` test documents, as the paper drew them.

    The test windows are shuffled and the first window met of each document is
    kept, so a document gets one random window and the documents come out in
    random order. The first ``windows`` of them are returned in corpus order.
    Windows of one document are not independent; this gives each one vote.
    """
    rows: Rows = corpus.rows("test")
    seed: int = int(np.random.SeedSequence([config.seed, 0, 0]).generate_state(1)[0])
    order: Rows = np.random.default_rng(seed).permutation(len(rows))
    first: Int[np.ndarray, " documents"]
    _, first = np.unique(corpus.docs[rows][order], return_index=True)
    assert len(first) >= config.windows, (
        f"{len(first)} test documents, {config.windows} windows asked for"
    )
    return np.sort(rows[order][np.sort(first)][: config.windows])


def decode_members(
    sae: SAE, members: list[int], values: Written, bos: Float[Tensor, "batch width"]
) -> Residual:
    """The SAE's reconstruction from ``members`` alone, every other latent zero.

    Position zero keeps the clean BOS state, as in every replacement.
    """
    out: Residual = values @ sae.W_dec[members] + sae.b_dec
    return torch.cat((bos[:, None], out[:, 1:].to(bos.dtype)), dim=1)


def row_residuals(
    sae: SAE,
    batch: Batch,
    members: list[int],
    on: Float[Tensor, " members"],
    mean: Float[Tensor, " members"],
) -> dict[str, Residual]:
    """The residual stream each row hands to the rest of the model, by row name.

    ``batch.fired`` holds one column per member. ``on`` is each member's
    on-value and ``mean`` its average activation over all tokens.
    """
    acts: Float[Tensor, "batch context latents"] = sae.encode(batch.residual)
    true: Written = acts[..., members]
    written: dict[str, Written] = {
        "reference": true,
        "oracle": (true > 0) * on,
        "cyborg": batch.fired * on,
        "mean": mean.expand_as(true),
        "zero": torch.zeros_like(true),
    }
    bos: Float[Tensor, "batch width"] = batch.residual[:, 0]
    every: list[int] = list(range(sae.cfg.d_sae))
    return {
        "clean": batch.residual,
        "sae": decode_members(sae, every, acts, bos),
    } | {
        name: decode_members(sae, members, values, bos)
        for name, values in written.items()
    }


@serializable_dataclass
class AblationResult(Record):
    """Per-window cross-entropy of every row, all on the same windows.

    ``rows`` are the windows' indices in the corpus and ``docs`` their
    documents, one window per document, so rows can be compared pairwise.
    """

    rows: Int[np.ndarray, " windows"]
    docs: Int[np.ndarray, " windows"]
    clean: Float[np.ndarray, " windows"]
    sae: Float[np.ndarray, " windows"]
    reference: Float[np.ndarray, " windows"]
    oracle: Float[np.ndarray, " windows"]
    cyborg: Float[np.ndarray, " windows"]
    mean: Float[np.ndarray, " windows"]
    zero: Float[np.ndarray, " windows"]


@torch.no_grad()
def evaluate_ablation(
    bundle: Bundle,
    corpus: Corpus,
    members: list[int],
    on_values: Float[np.ndarray, " latents"],
    rates: Float[np.ndarray, " latents"],
    firings: Firings,
    config: AblationConfig,
) -> AblationResult:
    """Measure every row's next-token cross-entropy on the sampled test windows.

    ``firings`` gives one column per member, in the order of ``members``.
    ``on_values`` and ``rates`` are each latent's mean activation when it fires
    and how often it fires, on fit and tune; their product is the latent's
    average over all tokens, which the mean row writes.

    The reconstruction is computed here as ``values @ W_dec + b_dec``, which is
    the SAE's own decoder only if the SAE does not normalise its input.
    """
    sae: SAE = bundle.sae
    assert sae.cfg.normalize_activations == "none", (
        f"decoding by hand does not undo {sae.cfg.normalize_activations} normalisation"
    )
    rows: Rows = ablation_rows(corpus, config)
    on: Float[Tensor, " members"] = torch.from_numpy(on_values).to(sae.W_dec)[members]
    mean: Float[Tensor, " members"] = on * torch.from_numpy(rates).to(on)[members]
    ce: dict[str, list[Tensor]] = {}
    start: int
    for start in bar(
        range(0, len(rows), config.batch_size), desc="ablate", unit="batch"
    ):
        batch: Batch = make_batch(
            bundle, corpus, rows[start : start + config.batch_size], firings
        )
        name: str
        residual: Residual
        for name, residual in row_residuals(sae, batch, members, on, mean).items():
            logits: Logits = bundle.downstream(residual, batch.tokens)
            ce.setdefault(name, []).append(losses(logits, logits, batch.tokens)[0])
    return AblationResult(
        rows=rows,
        docs=corpus.docs[rows],
        **{name: torch.cat(parts).cpu().numpy() for name, parts in ce.items()},
    )
