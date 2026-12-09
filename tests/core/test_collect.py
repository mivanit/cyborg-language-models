"""Saved records, activation collection and the census scale on tiny data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from helpers import model_corpus

from cyborg_lm.core.collect import Acts, census_scale, collect, on_values
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.model import Bundle
from cyborg_lm.core.programs.program import Program, read_programs, save_programs


def test_records_round_trip(tmp_path: Path, corpus: Corpus, acts: Acts):
    """Saved corpora, sparse activations and programs retain their values and types."""
    corpus.save(tmp_path / "corpus.zanj")
    acts.save(tmp_path / "acts.zanj")
    corpus_back: Corpus = Corpus.read(tmp_path / "corpus.zanj")
    acts_back: Acts = Acts.read(tmp_path / "acts.zanj")
    assert np.array_equal(corpus_back.tokens, corpus.tokens)
    assert corpus_back.vocab == corpus.vocab
    assert np.array_equal(acts_back.positions, acts.positions)
    assert acts_back.values.dtype == np.float32
    program: Program = Program(latent=3, kind="lists", family="unigram", tokens=["a"])
    save_programs([program], tmp_path / "programs.jsonl")
    assert read_programs(tmp_path / "programs.jsonl")[0].tokens == ["a"]


def test_collect_matches_dense_encoding(bundle: Bundle):
    """Sparse collection matches direct SAE encoding and preserves reused census scales."""
    corpus: Corpus = model_corpus(["census"] * 6 + ["fit"] * 4 + ["tune"] * 2)
    acts: Acts = collect(bundle, corpus, batch_size=5)
    import torch

    # Encoded in collect's own batches: the last bits of a forward pass depend on the
    # batch size on some CPUs, and the values are compared exactly.
    tokens: torch.Tensor = torch.from_numpy(corpus.tokens)
    dense = torch.cat(
        [
            bundle.sae.encode(bundle.residual(tokens[start : start + 5]))[:, 1:]
            for start in range(0, len(tokens), 5)
        ]
    )
    rows: np.ndarray = np.arange(len(corpus.tokens))
    latent: int
    for latent in range(bundle.sae.cfg.d_sae):
        expected: np.ndarray = dense[..., latent].detach().numpy()
        assert np.array_equal(acts.dense(latent, rows), expected)
        census: np.ndarray = expected[corpus.rows("census")]
        assert acts.census_active[latent] == (census > 0).sum()
        if (census > 0).any():
            assert acts.census_bins[latent].sum() == (census > 0).sum()
            assert census[census > 0].min() <= acts.scales[latent] <= census.max()
    means: np.ndarray
    rates: np.ndarray
    means, rates = on_values(acts, corpus)
    fitted: np.ndarray = dense[6:].detach().numpy()
    counts: np.ndarray = (fitted > 0).sum((0, 1))
    assert np.allclose(rates, counts / (6 * corpus.width))
    assert np.allclose(means[counts > 0], (fitted.sum((0, 1)) / counts)[counts > 0])
    second: Acts = collect(bundle, model_corpus(["train"] * 3, seed=1), 2, census=acts)
    assert np.array_equal(second.scales, acts.scales, equal_nan=True)


def test_census_scale_is_near_the_exact_quantile():
    """Histogram scaling approximates the 99th percentile without losing counts."""
    values: np.ndarray = (
        np.random.default_rng(0).lognormal(size=5000).astype(np.float32)
    )
    scale: float
    histogram: list[int]
    scale, histogram = census_scale(values)
    assert abs(scale - np.quantile(values, 0.99)) / scale < 0.02
    assert sum(histogram) == len(values)
    assert census_scale(np.array([2.0], dtype=np.float32))[0] == 2.0
