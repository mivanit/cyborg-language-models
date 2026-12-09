"""The two controls: random token sets from the paper's hash, and shuffled extras."""

from __future__ import annotations

import numpy as np
import torch
from helpers import model_corpus
from jaxtyping import Float
from torch import Tensor

from cyborg_lm.clm.replacement.controls import (
    random_tokens,
    shuffled_extras,
    token_uniform,
)
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.replacement.masks import Fired, Masks

FOLDS: list[str] = ["train"] * 10 + ["dev"] * 3 + ["lm_test"] * 5


def test_the_token_hash_is_the_papers():
    """The expected numbers were printed by the original ``_token_uniform``."""
    tokens: Tensor = torch.tensor([[2, 5, 262143], [7, 5, 0]])
    latents: Tensor = torch.tensor([0, 3, 16383])
    expected: dict[int, list[list[list[int]]]] = {
        0: [
            [
                [3098112, 1861242, 15135227],
                [13761900, 7327597, 11209664],
                [13120069, 12837014, 11453047],
            ],
            [
                [15825655, 15693037, 6978074],
                [13761900, 7327597, 11209664],
                [0, 4170289, 9424189],
            ],
        ],
        7: [
            [
                [6992126, 11859043, 1741940],
                [16345786, 9228647, 4770867],
                [5811236, 12829580, 5746287],
            ],
            [
                [2346622, 4209900, 4429917],
                [16345786, 9228647, 4770867],
                [386782, 399600, 13487363],
            ],
        ],
    }
    seed: int
    for seed in expected:
        found: Tensor = token_uniform(tokens, latents, seed)
        assert (found * (1 << 24)).long().tolist() == expected[seed]


def test_random_token_sets_follow_the_rates_and_the_token_alone():
    """Firings follow latent rates and token identity, with seed variation and zero BOS."""
    rates: Float[np.ndarray, " latents"] = np.array([0.0, 0.5, 1.0, 0.1, 0.0])
    tokens: Tensor = torch.arange(8192).reshape(128, 64)
    rows: Rows = np.arange(128)
    fired: Fired = random_tokens([1, 2, 3, 4], rates, 0, torch.device("cpu"))(
        rows, tokens, torch.zeros(128, 64, 1)
    )
    assert fired.shape == (128, 64, 4) and fired[:, 0].sum() == 0
    assert fired[:, 1:, 1].all() and fired[..., 3].sum() == 0
    assert abs(float(fired[:, 1:, 0].mean()) - 0.5) < 0.03
    assert abs(float(fired[:, 1:, 2].mean()) - 0.1) < 0.02
    again: Fired = random_tokens([1, 2, 3, 4], rates, 0, torch.device("cpu"))(
        rows[:2], tokens[:2].flip(1), torch.zeros(2, 64, 1)
    )
    assert (again[:, 1:-1] == fired[:2].flip(1)[:, 1:-1]).all()
    other: Fired = random_tokens([1, 2, 3, 4], rates, 1, torch.device("cpu"))(
        rows, tokens, torch.zeros(128, 64, 1)
    )
    assert (other[..., 0] != fired[..., 0]).any()


def test_shuffled_extras_keep_each_count_per_block_and_leave_members_alone():
    """Extra shuffling preserves block counts and member firings while varying by seed."""
    corpus: Corpus = model_corpus(FOLDS)
    n: int = len(FOLDS)
    rng: np.random.Generator = np.random.default_rng(0)
    masks: Masks = Masks.build(iter(rng.random((5, n, 4)) < 0.3), n, context=5)
    shuffled: Masks = shuffled_extras(masks, corpus, members=2, seed=0, block=4)
    before: Float[np.ndarray, "windows context programs"] = masks.take(np.arange(n))
    after: Float[np.ndarray, "windows context programs"] = shuffled.take(np.arange(n))
    assert (after[..., :2] == before[..., :2]).all()
    assert (after[..., 2:] != before[..., 2:]).any()
    assert after[:, 0].sum() == 0 and after.max() == 1
    fold: str
    for fold in ("train", "dev", "lm_test"):
        rows: Rows = corpus.rows(fold)
        start: int
        for start in range(0, len(rows), 4):
            block: Rows = rows[start : start + 4]
            assert (after[block].sum((0, 1)) == before[block].sum((0, 1))).all()
    rebuilt: Masks = Masks.build(iter(after[:, 1:].transpose(2, 0, 1) > 0), n, 5)
    assert (rebuilt.ptr == shuffled.ptr).all() and (rebuilt.idx == shuffled.idx).all()
    again: Masks = shuffled_extras(masks, corpus, members=2, seed=0, block=4)
    assert (again.idx == shuffled.idx).all() and (again.ptr == shuffled.ptr).all()
    other: Masks = shuffled_extras(masks, corpus, members=2, seed=1, block=4)
    assert (other.take(np.arange(n)) != after).any()
