"""Tiny offline fixtures: a random transformer and SAE, and hand-built corpora."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from helpers import EXPLANATION_FOLDS, acts_from
from sae_lens import SAE
from transformer_lens import HookedTransformer, HookedTransformerConfig

from cyborg_lm.core.collect import Acts
from cyborg_lm.core.data import FOLDS, Corpus
from cyborg_lm.core.model import Bundle
from cyborg_lm.core.programs.program import Fires


@pytest.fixture
def corpus() -> Corpus:
    """Ten windows over the vocabulary x, a, b: two per explanation fold."""
    vocab: list[str] = ["<bos>", "x", "a", "b"]
    windows: list[list[int]] = [[0, 1, 2, 3, 2], [0, 1, 2, 3, 1]] * 5
    folds: list[int] = [FOLDS.index(f) for f in EXPLANATION_FOLDS for _ in range(2)]
    return Corpus(
        tokens=np.array(windows),
        folds=np.array(folds),
        docs=np.arange(len(windows)),
        vocab=vocab,
    )


@pytest.fixture
def acts(corpus: Corpus) -> Acts:
    """A latent needing both a token and a pair: fires on b, and on a after x."""
    strings: list[list[str]] = corpus.strings(np.arange(len(corpus.tokens)))
    fires: Fires = np.array(
        [
            [t == "b" or (t == "a" and s[i - 1] == "x") for i, t in enumerate(s)]
            for s in strings
        ]
    )
    return acts_from(fires, corpus)


@pytest.fixture
def bundle() -> Bundle:
    """A real two-layer transformer and SAE with random weights; no downloads."""
    torch.set_num_threads(1)
    torch.manual_seed(3)
    model: HookedTransformer = HookedTransformer(
        HookedTransformerConfig(
            n_layers=2,
            d_model=16,
            n_ctx=8,
            d_head=8,
            n_heads=2,
            d_mlp=32,
            d_vocab=16,
            act_fn="relu",
            normalization_type="LN",
            device="cpu",
        )
    )
    sae: SAE = SAE.from_dict(
        {
            "architecture": "standard",
            "d_in": 16,
            "d_sae": 8,
            "dtype": "float32",
            "device": "cpu",
            "metadata": {"hook_name": "blocks.0.hook_resid_post"},
        }
    )
    # A trained SAE has a decoder bias; the random one starts at exactly zero.
    sae.b_dec.data.normal_(std=0.1)
    return Bundle(model, sae, 0)
