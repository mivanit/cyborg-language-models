"""The replacement model: its initialisation, training and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from helpers import model_corpus
from torch import Tensor
from transformer_lens import HookedTransformer

from cyborg_lm.core.collect import Acts, collect, on_values
from cyborg_lm.core.config import Readout, TrainConfig
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Bundle, Residual, Tokens
from cyborg_lm.core.replacement.batch import Batch, make_batch
from cyborg_lm.core.replacement.evaluate import Evaluation, evaluate
from cyborg_lm.core.replacement.initialize import initialize
from cyborg_lm.core.replacement.masks import Firings
from cyborg_lm.core.replacement.model import Replacement
from cyborg_lm.core.replacement.train import Trained, learning_rate, train

FOLDS: list[str] = (
    ["fit"] * 12 + ["tune"] * 6 + ["train"] * 24 + ["dev"] * 4 + ["lm_test"] * 6
)


def settings(
    readout: Readout = "mlp2",
    *,
    extras: bool = False,
    dev_evals: int = 0,
    tune_layers: bool = False,
    tune_head: bool = False,
) -> TrainConfig:
    """Create a short training recipe with explicit per-test overrides."""
    return TrainConfig(
        readout=readout,
        hidden=8,
        extras=extras,
        seed=0,
        batch_size=4,
        lr=1e-2,
        init_windows=16,
        dev_evals=dev_evals,
        tune_layers=tune_layers,
        tune_head=tune_head,
    )


def oracle(bundle: Bundle, members: list[int]) -> Firings:
    """Fire exactly where the SAE's own latents do: the best any program could."""

    def firings(rows: Rows, tokens: Tokens, residual: Residual) -> Tensor:
        """Convert selected SAE activations to binary firings with BOS cleared."""
        fired: Tensor = (bundle.sae.encode(residual)[..., members] > 0).float()
        fired[:, 0] = 0
        return fired

    return firings


def setup(bundle: Bundle, config: TrainConfig, members: list[int]):
    """Pair a tiny corpus and replacement with measured activation means and rates."""
    corpus: Corpus = model_corpus(FOLDS)
    acts: Acts = collect(bundle, corpus, batch_size=8)
    replacement: Replacement = Replacement(
        16, 8, members, [], config.readout, config.hidden, config.seed
    )
    return corpus, replacement, on_values(acts, corpus)


def test_initialisation_is_at_least_as_close_as_the_sae(bundle: Bundle):
    """Fitted initialization improves on mean-scaled SAE writes and preserves BOS."""
    members: list[int] = list(range(8))
    config: TrainConfig = settings("none")
    corpus, replacement, (means, rates) = setup(bundle, config, members)
    rows: Rows = corpus.rows("train")[:16]
    batch: Batch = make_batch(bundle, corpus, rows, oracle(bundle, members))
    initialize(replacement, bundle.sae, lambda: iter([batch]), means, rates)
    written: Tensor = replacement(batch.embeddings, batch.fired, batch.residual[:, 0])
    binary: Tensor = (batch.fired * torch.from_numpy(means)) @ bundle.sae.W_dec
    error: Tensor = (written - batch.residual)[:, 1:].square().mean()
    sae_error: Tensor = (
        (binary + bundle.sae.b_dec - batch.residual)[:, 1:].square().mean()
    )
    assert error < sae_error
    assert torch.equal(written[:, 0], batch.residual[:, 0])


def test_training_lowers_kl_and_restores_exactly(tmp_path: Path, bundle: Bundle):
    """Training yields finite losses and saved weights reproduce evaluation exactly."""
    members: list[int] = [1, 3, 4, 6]
    config: TrainConfig = settings("mlp2")
    corpus, replacement, (means, rates) = setup(bundle, config, members)
    firings: Firings = oracle(bundle, members)
    trained: Trained = train(bundle, corpus, replacement, firings, means, rates, config)
    assert len(trained.losses) == 6 and np.isfinite(trained.losses).all()
    after: Evaluation = evaluate(
        bundle, corpus, replacement, None, firings, "lm_test", 4
    )
    assert after.kl.shape == (6,) and after.kl.mean() < 1.0
    assert np.allclose(after.ce - after.clean_ce, after.kl, atol=1.0)

    trained.save(tmp_path / "replacement.zanj")
    restored: Replacement
    student: HookedTransformer | None
    restored, student = Trained.read(tmp_path / "replacement.zanj").restore(
        bundle, config
    )
    again: Evaluation = evaluate(
        bundle, corpus, restored, student, firings, "lm_test", 4
    )
    assert student is None and np.array_equal(again.kl, after.kl)
    assert restored.members.tolist() == members


def test_extras_get_their_own_vectors_and_dev_is_measured(bundle: Bundle):
    """Extras acquire separate weights and affect the recorded development curve."""
    members: list[int] = [1, 3, 4, 6]
    parents: list[int] = [3, 3, 6]
    config: TrainConfig = settings("embed1", extras=True, dev_evals=3)
    corpus: Corpus = model_corpus(FOLDS)
    means, rates = on_values(collect(bundle, corpus, batch_size=8), corpus)
    replacement: Replacement = Replacement(16, 8, members, parents, "embed1", 8, 0)
    latents: Firings = oracle(bundle, members)

    def firings(rows: Rows, tokens: Tokens, residual: Residual) -> Tensor:
        """Members as the SAE fires; each extra fires on one token value."""
        extra: Tensor = torch.stack([tokens == value for value in (2, 5, 9)], dim=-1)
        extra[:, 0] = False
        return torch.cat((latents(rows, tokens, residual), extra.float()), dim=-1)

    trained: Trained = train(bundle, corpus, replacement, firings, means, rates, config)
    assert replacement.V.shape == (3, 16) and replacement.V.detach().abs().sum() > 0
    assert trained.dev_steps == [0, 2, 4, 6] and len(trained.dev_kl) == 4
    assert np.isfinite(trained.dev_kl).all() and np.isfinite(trained.dev_ce).all()
    alone: Replacement = Replacement(16, 8, members, [], "embed1", 8, 0)
    plain: Trained = train(bundle, corpus, alone, latents, means, rates, config)
    assert trained.dev_kl[0] != plain.dev_kl[0]


def test_readout_alone_trains_its_intercept_and_no_program_weights(bundle: Bundle):
    """An empty program set still learns a readout map and intercept."""
    config: TrainConfig = settings("embed1")
    corpus, replacement, (means, rates) = setup(bundle, config, [])
    assert replacement.c.requires_grad and not replacement.W.requires_grad
    trained: Trained = train(
        bundle, corpus, replacement, oracle(bundle, []), means, rates, config
    )
    assert not replacement.W.any() and not replacement.bias.any()
    assert replacement.c.any() and replacement.A.any() and len(trained.losses) == 6


def test_whole_model_finetuning_changes_a_copy_not_the_teacher(
    tmp_path: Path, bundle: Bundle
):
    """Finetuning changes downstream student weights while preserving the teacher."""
    members: list[int] = [0, 2, 5]
    config: TrainConfig = settings("embed1", tune_layers=True, tune_head=True)
    corpus, replacement, (means, rates) = setup(bundle, config, members)
    before: dict[str, Tensor] = {
        k: v.clone() for k, v in bundle.model.state_dict().items()
    }
    firings: Firings = oracle(bundle, members)
    trained: Trained = train(bundle, corpus, replacement, firings, means, rates, config)
    assert all(torch.equal(v, before[k]) for k, v in bundle.model.state_dict().items())
    assert any(k.startswith("blocks.1.") for k in trained.tuned)
    assert any(k.startswith("unembed.") for k in trained.tuned)
    assert not any(k.startswith("blocks.0.") for k in trained.tuned)
    changed: list[str] = [
        k for k, v in trained.tuned.items() if not torch.equal(v, before[k])
    ]
    assert "blocks.1.mlp.W_in" in changed and "unembed.W_U" in changed
    trained.save(tmp_path / "tuned.zanj")
    restored, student = Trained.read(tmp_path / "tuned.zanj").restore(bundle, config)
    assert student is not None
    live: Evaluation = evaluate(
        bundle, corpus, restored, student, firings, "lm_test", 4
    )
    frozen: Evaluation = evaluate(bundle, corpus, restored, None, firings, "lm_test", 4)
    assert not np.array_equal(live.kl, frozen.kl)


def test_learning_rate_warms_up_then_decays():
    """The schedule reaches its peak after warmup and then decreases toward zero."""
    rates: list[float] = [learning_rate(step, 100, 1.0) for step in range(100)]
    assert rates[0] == pytest.approx(0.1) and rates[9] == 1.0
    assert rates[10] == 1.0 and rates[-1] < 0.001
    assert all(a >= b for a, b in zip(rates[10:], rates[11:]))
