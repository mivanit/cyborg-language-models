"""One batch of windows: the frozen model's states and the programs' firings."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Bundle, Residual, Tokens
from cyborg_lm.core.replacement.masks import Fired, Firings


@dataclass
class Batch:
    """A batch of windows with everything the replacement and its loss need."""

    tokens: Tokens
    residual: Residual
    embeddings: Residual
    fired: Fired


@torch.no_grad()
def make_batch(bundle: Bundle, corpus: Corpus, rows: Rows, firings: Firings) -> Batch:
    """Run the frozen model up to the replaced layer and look up the firings."""
    tokens: Tokens = torch.from_numpy(corpus.tokens[rows]).to(bundle.device)
    residual: Residual = bundle.residual(tokens)
    return Batch(
        tokens, residual, bundle.embeddings(tokens), firings(rows, tokens, residual)
    )
