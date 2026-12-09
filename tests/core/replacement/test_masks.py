"""Masks: sparse storage, joining blocks, and programs that fail on a block."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from helpers import native
from torch import Tensor

from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Residual, Tokens
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.replacement.masks import Masks, program_masks


def test_masks_round_trip_through_sparse_storage(tmp_path: Path):
    """Sparse persistence preserves reordered rows, empty masks and zero BOS firings."""
    rng: np.random.Generator = np.random.default_rng(0)
    fires: np.ndarray = rng.random((3, 5, 4)) < 0.3  # programs, windows, width
    masks: Masks = Masks.build(iter(fires), n_windows=5, context=5)
    masks.save(tmp_path / "masks.zanj")
    taken: np.ndarray = Masks.read(tmp_path / "masks.zanj").take(np.array([4, 0, 2]))
    assert taken.shape == (3, 5, 3) and not taken[:, 0].any()
    assert np.array_equal(taken[:, 1:], fires[:, [4, 0, 2]].transpose(1, 2, 0))
    empty: Masks = Masks.build(iter(()), n_windows=5, context=5)
    assert empty.take(np.array([1])).shape == (1, 5, 0)


def test_masks_built_in_blocks_join_into_the_same_masks():
    """Joining uneven blocks reproduces the arrays and served rows of a whole build."""
    rng: np.random.Generator = np.random.default_rng(1)
    fires: np.ndarray = rng.random((3, 7, 4)) < 0.4  # programs, windows, width
    whole: Masks = Masks.build(iter(fires), n_windows=7, context=5)
    joined: Masks = Masks.join(
        [
            Masks.build(iter(fires[:, :3]), n_windows=3, context=5),
            Masks.build(iter(fires[:, 3:4]), n_windows=1, context=5),
            Masks.build(iter(fires[:, 4:]), n_windows=3, context=5),
        ]
    )
    assert np.array_equal(joined.ptr, whole.ptr) and joined.ptr.dtype == np.int64
    assert np.array_equal(joined.idx, whole.idx) and joined.idx.dtype == np.int32
    rows: Rows = np.array([6, 0, 3])
    tokens: Tokens = torch.zeros((len(rows), whole.context), dtype=torch.long)
    residual: Residual = torch.zeros((len(rows), whole.context, 1))
    served: Tensor = joined.firings(torch.device("cpu"))(rows, tokens, residual)
    assert np.array_equal(served.numpy(), whole.take(rows))


def test_a_program_that_fails_on_a_block_fires_nowhere_on_it(corpus: Corpus):
    """A failed program clears only its own block and increments its crash count."""
    good: Program = Program(latent=0, kind="lists", family="unigram", tokens=["b"])
    picky: Program = Program(
        latent=1,
        kind="python",
        family="swarm",
        source="def feature(prefix):\n    return [True][prefix.count('a') - 1]\n",
    )
    blocks: list[Masks] = [
        program_masks([good, picky], corpus, np.arange(start, start + 5), native)
        for start in (0, 5)
    ]
    # Odd windows end in "x": only one "a", so the program is fine there alone.
    alone: Masks = program_masks([good, picky], corpus, np.array([1, 3]), native)
    masks: Masks = Masks.join(blocks)
    assert masks.crashed.tolist() == [0, 2] and alone.crashed.tolist() == [0, 0]
    assert masks.take(np.arange(10))[..., 1].sum() == 0
    assert masks.take(np.arange(10))[..., 0].sum() == 10
    assert alone.take(np.arange(2))[..., 1].sum() > 0
