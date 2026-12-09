"""The paper's two controls for what the programs add.

*Random token sets* ask whether thousands of trained vectors help by
themselves: every latent fires wherever the current token is in a random set
of tokens, drawn to match how often the latent fires. Such a feature is
consistent and readable from the prefix, and means nothing.

*Shuffled extras* ask whether the extras help through where they fire: each
extra fires as often as before, at random tokens.
"""

from __future__ import annotations

import numpy as np
import torch
from jaxtyping import Float, Int
from torch import Tensor

from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Residual, Tokens
from cyborg_lm.core.replacement.masks import Fired, Firings, Masks

HASH: tuple[int, int, int] = (
    0x9E3779B97F4A7C15 - 2**64,
    0xBF58476D1CE4E5B9 - 2**64,
    0x94D049BB133111EB - 2**64,
)
"""The paper's hash multipliers, as the signed 64-bit integers torch computes with."""


def token_uniform(
    tokens: Tokens, latents: Int[Tensor, " members"], seed: int
) -> Float[Tensor, "batch context members"]:
    """A number in [0, 1) for each token id and latent, the same wherever the token occurs.

    This is the paper's hash bit for bit: 64-bit integers that wrap around,
    right shifts that do not copy the sign, and the lowest 24 bits kept. The
    random token sets made from it are therefore the paper's own.
    """
    k1: int
    k2: int
    k3: int
    k1, k2, k3 = HASH
    x: Int[Tensor, "batch context members"] = (
        tokens.long()[..., None] * k1 + latents * k3 + seed
    )
    x = x ^ ((x >> 31) & ((1 << 33) - 1))
    x = x * k2
    x = x ^ ((x >> 29) & ((1 << 35) - 1))
    x = x * k3
    x = x ^ ((x >> 32) & ((1 << 32) - 1))
    return (x & 0xFFFFFF).float() / float(1 << 24)


def random_tokens(
    members: list[int],
    rates: Float[np.ndarray, " latents"],
    seed: int,
    device: torch.device,
) -> Firings:
    """Fire each latent on its own random set of tokens.

    A token is in a latent's set when the two hash to less than the latent's
    firing rate on fit and tune, so about that share of the vocabulary is.

    The paper drew the sets once, with seed 0, whatever the training seed.
    Here they follow ``seed``: the paper's sets at seed 0, others elsewhere.
    """
    latents: Int[Tensor, " members"] = torch.tensor(members, device=device)
    limits: Float[Tensor, " members"] = (
        torch.from_numpy(rates).float().to(device)[latents]
    )

    def firings(rows: Rows, tokens: Tokens, residual: Residual) -> Fired:
        """Look only at the tokens; nothing fires at BOS."""
        fired: Fired = (token_uniform(tokens, latents, seed) < limits).float()
        fired[:, 0] = 0
        return fired

    return firings


def shuffled_extras(
    masks: Masks, corpus: Corpus, members: int, seed: int, block: int
) -> Masks:
    """Move every extra's firings to random tokens, keeping how often it fires.

    The windows of each fold are taken ``block`` at a time, as the paper took
    them when it built its masks. Within a block an extra fires at as many
    tokens as before, drawn at random from all the block's tokens but BOS. The
    first ``members`` columns are left as they are.

    A firing is handled as one number, ``token * n_columns + column``; sorting
    those numbers puts the firings back in the order masks are stored in.
    """
    n: int = masks.n_columns
    content: int = masks.context - 1
    keys: list[Int[np.ndarray, " entries"]] = []
    fold: int
    for fold in np.unique(corpus.folds).tolist():
        rows: Rows = np.flatnonzero(corpus.folds == fold)
        number: int
        start: int
        for number, start in enumerate(range(0, len(rows), block)):
            windows: Rows = rows[start : start + block]
            rng: np.random.Generator = np.random.default_rng([seed, fold, number])
            place: Int[np.ndarray, " entries"]
            position: Int[np.ndarray, " entries"]
            program: Int[np.ndarray, " entries"]
            place, position, program = masks.entries(windows)
            token: Int[np.ndarray, " entries"] = (
                windows[place] * masks.context + position
            )
            extra: np.ndarray = program >= members
            keys.append(token[~extra] * n + program[~extra])
            counts: Int[np.ndarray, " programs"] = np.bincount(
                program[extra], minlength=n
            )
            column: int
            for column in np.flatnonzero(counts).tolist():
                drawn: Int[np.ndarray, " firings"] = rng.choice(
                    len(windows) * content, size=counts[column], replace=False
                )
                moved: Int[np.ndarray, " firings"] = (
                    windows[drawn // content] * masks.context + drawn % content + 1
                )
                keys.append(moved * n + column)
    key: Int[np.ndarray, " entries"] = np.sort(np.concatenate(keys))
    return Masks(
        n_columns=n,
        context=masks.context,
        ptr=np.searchsorted(key, np.arange(len(masks.ptr)) * n),
        idx=(key % n).astype(np.int32),
        crashed=masks.crashed,
    )
