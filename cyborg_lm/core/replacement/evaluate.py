"""What swapping in the replacement costs: per-window cross-entropy and KL on a fold."""

from __future__ import annotations

import numpy as np
import torch
from jaxtyping import Float, Int
from muutils.json_serialize import serializable_dataclass
from torch import Tensor
from transformer_lens import HookedTransformer

from cyborg_lm.core.config import FoldName
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Bundle, Logits, Residual, Tokens
from cyborg_lm.core.progress import bar
from cyborg_lm.core.records import Record
from cyborg_lm.core.replacement.batch import Batch, make_batch
from cyborg_lm.core.replacement.masks import Firings
from cyborg_lm.core.replacement.model import Replacement


def losses(
    logits: Logits, teacher: Logits, tokens: Tokens
) -> tuple[Float[Tensor, " batch"], Float[Tensor, " batch"]]:
    """Per-window next-token cross-entropy, and KL from the teacher's predictions.

    BOS is skipped as a predictor, and the last position has no next token.
    """
    log_p: Tensor = logits[:, 1:-1].float().log_softmax(-1)
    log_q: Tensor = teacher[:, 1:-1].detach().float().log_softmax(-1)
    ce: Float[Tensor, " batch"] = (
        -log_p.gather(-1, tokens[:, 2:, None]).squeeze(-1).mean(-1)
    )
    kl: Float[Tensor, " batch"] = (log_q.exp() * (log_q - log_p)).sum(-1).mean(-1)
    return ce, kl


@serializable_dataclass
class Evaluation(Record):
    """Per-window losses on one fold, for the replaced model and the clean one."""

    fold: FoldName
    docs: Int[np.ndarray, " windows"]
    ce: Float[np.ndarray, " windows"]
    kl: Float[np.ndarray, " windows"]
    clean_ce: Float[np.ndarray, " windows"]


@torch.no_grad()
def evaluate(
    bundle: Bundle,
    corpus: Corpus,
    replacement: Replacement,
    student: HookedTransformer | None,
    firings: Firings,
    fold: FoldName,
    batch_size: int,
) -> Evaluation:
    """Measure what swapping in the replacement costs on a held-out fold."""
    rows: Rows = corpus.rows(fold)
    ce: list[Tensor] = []
    kl: list[Tensor] = []
    clean: list[Tensor] = []
    start: int
    for start in bar(
        range(0, len(rows), batch_size),
        desc=f"evaluate {fold}",
        unit="batch",
        leave=False,
    ):
        batch: Batch = make_batch(
            bundle, corpus, rows[start : start + batch_size], firings
        )
        teacher: Logits = bundle.downstream(batch.residual, batch.tokens)
        replaced: Residual = replacement(
            batch.embeddings, batch.fired, batch.residual[:, 0]
        ).to(batch.residual.dtype)
        batch_ce: Tensor
        batch_kl: Tensor
        batch_ce, batch_kl = losses(
            bundle.downstream(replaced, batch.tokens, student), teacher, batch.tokens
        )
        ce.append(batch_ce)
        kl.append(batch_kl)
        clean.append(losses(teacher, teacher, batch.tokens)[0])
    return Evaluation(
        fold=fold,
        docs=corpus.docs[rows],
        ce=torch.cat(ce).cpu().numpy(),
        kl=torch.cat(kl).cpu().numpy(),
        clean_ce=torch.cat(clean).cpu().numpy(),
    )
