"""The decoder ablation on a tiny model: its windows, its rows, and what each row decodes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from helpers import model_corpus
from jaxtyping import Float
from torch import Tensor

from cyborg_lm.clm.config import AblationConfig
from cyborg_lm.clm.replacement.ablation import (
    AblationResult,
    ablation_rows,
    decode_members,
    evaluate_ablation,
    row_residuals,
)
from cyborg_lm.clm.replacement.experiments import oracle
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Bundle, Logits, Residual, Tokens
from cyborg_lm.core.replacement.batch import Batch, make_batch
from cyborg_lm.core.replacement.evaluate import losses
from cyborg_lm.core.replacement.masks import Firings, Masks

FOLDS: list[str] = ["fit"] * 4 + ["test"] * 6
CONFIG: AblationConfig = AblationConfig(
    table="unused", catalog="unused", windows=5, seed=1337, batch_size=2
)
ON_VALUES: Float[np.ndarray, " latents"] = np.linspace(0.5, 2.0, 8, dtype=np.float32)
RATES: Float[np.ndarray, " latents"] = np.linspace(0.1, 0.8, 8, dtype=np.float32)
ROWS: tuple[str, ...] = (
    "clean",
    "sae",
    "reference",
    "oracle",
    "cyborg",
    "mean",
    "zero",
)

type Activations = Float[Tensor, "batch context latents"]


def decoded_ce(
    bundle: Bundle, tokens: Tokens, activations: Activations
) -> Float[np.ndarray, " windows"]:
    """Cross-entropy of the model run on the SAE's own decoding, clean BOS kept."""
    residual: Residual = bundle.sae.decode(activations)
    residual[:, 0] = bundle.residual(tokens)[:, 0]
    logits: Logits = bundle.downstream(residual, tokens)
    return losses(logits, logits, tokens)[0].numpy()


def assert_row(
    found: Float[np.ndarray, " windows"], expected: Float[np.ndarray, " windows"]
) -> None:
    """Rows agree up to the float noise of batching the windows differently."""
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-5)


def test_rows_keep_one_window_per_document_and_follow_the_seed():
    """Three windows per test document: one is kept, chosen as the original chose it."""
    base: Corpus = model_corpus(["fit"] * 3 + ["test"] * 12)
    corpus: Corpus = Corpus(
        tokens=base.tokens,
        folds=base.folds,
        docs=np.array([0, 1, 2] + [3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6]),
        vocab=base.vocab,
    )
    config: AblationConfig = AblationConfig(
        table="unused", catalog="unused", windows=3, seed=1337, batch_size=2
    )
    rows: Rows = ablation_rows(corpus, config)
    test: Rows = corpus.rows("test")
    seed: int = int(np.random.SeedSequence([1337, 0, 0]).generate_state(1)[0])
    chosen: dict[int, int] = {}
    place: int
    for place in np.random.default_rng(seed).permutation(len(test)).tolist():
        chosen.setdefault(int(corpus.docs[test[place]]), int(test[place]))
    assert rows.tolist() == sorted(list(chosen.values())[:3])
    assert len(set(corpus.docs[rows].tolist())) == 3 and set(rows) <= set(test)
    assert (ablation_rows(corpus, config) == rows).all()
    drawn: set[tuple[int, ...]] = {
        tuple(
            ablation_rows(
                corpus,
                AblationConfig(
                    table="unused", catalog="unused", windows=3, seed=seed, batch_size=2
                ),
            ).tolist()
        )
        for seed in range(8)
    }
    assert len(drawn) > 1
    with pytest.raises(AssertionError, match="4 test documents"):
        ablation_rows(
            corpus,
            AblationConfig(
                table="unused", catalog="unused", windows=5, seed=0, batch_size=2
            ),
        )


@torch.no_grad()
def test_decoding_members_zeroes_the_rest_and_keeps_bos(bundle: Bundle):
    """Only the members' columns reach the decoder; zeros leave the decoder bias."""
    tokens: Tokens = torch.from_numpy(model_corpus(FOLDS).tokens[:3])
    clean: Residual = bundle.residual(tokens)
    values: Float[Tensor, "batch context members"] = torch.rand(3, 5, 2)
    activations: Activations = torch.zeros(3, 5, 8)
    activations[..., [5, 2]] = values
    expected: Residual = bundle.sae.decode(activations)
    found: Residual = decode_members(bundle.sae, [5, 2], values, clean[:, 0])
    torch.testing.assert_close(found[:, 1:], expected[:, 1:])
    assert torch.equal(found[:, 0], clean[:, 0])
    silent: Residual = decode_members(
        bundle.sae, [5, 2], torch.zeros(3, 5, 2), clean[:, 0]
    )
    assert torch.equal(silent[:, 1:], bundle.sae.b_dec.expand(3, 4, 16))


@torch.no_grad()
def test_every_row_keeps_the_clean_bos_and_changes_the_rest(bundle: Bundle):
    """Position zero is the clean residual in all seven rows; later positions are not."""
    corpus: Corpus = model_corpus(FOLDS)
    members: list[int] = [1, 2, 5]
    batch: Batch = make_batch(
        bundle, corpus, corpus.rows("test"), oracle(bundle.sae, members)
    )
    on: Tensor = torch.from_numpy(ON_VALUES)[members]
    mean: Tensor = on * torch.from_numpy(RATES)[members]
    residuals: dict[str, Residual] = row_residuals(bundle.sae, batch, members, on, mean)
    assert tuple(residuals) == ROWS
    name: str
    for name in ROWS:
        assert torch.equal(residuals[name][:, 0], batch.residual[:, 0])
        assert residuals[name].dtype == batch.residual.dtype
        changed: bool = not torch.allclose(
            residuals[name][:, 1:], batch.residual[:, 1:]
        )
        assert changed == (name != "clean")


@torch.no_grad()
def test_with_every_latent_and_true_firings_the_rows_are_the_saes(
    bundle: Bundle, tmp_path: Path
):
    """All latents as members, firing where they truly do: each row is known by hand."""
    corpus: Corpus = model_corpus(FOLDS)
    members: list[int] = list(range(8))
    result: AblationResult = evaluate_ablation(
        bundle, corpus, members, ON_VALUES, RATES, oracle(bundle.sae, members), CONFIG
    )
    assert (result.rows == ablation_rows(corpus, CONFIG)).all()
    assert (result.docs == corpus.docs[result.rows]).all() and len(result.rows) == 5
    tokens: Tokens = torch.from_numpy(corpus.tokens[result.rows])
    scored: Tensor = bundle.model(tokens)[:, 1:-1].log_softmax(-1)
    by_hand: Tensor = -scored.gather(-1, tokens[:, 2:, None]).squeeze(-1).mean(-1)
    assert_row(result.clean, by_hand.numpy())
    acts: Activations = bundle.sae.encode(bundle.residual(tokens))
    on: Tensor = torch.from_numpy(ON_VALUES)
    assert_row(result.sae, decoded_ce(bundle, tokens, acts))
    assert_row(result.reference, result.sae)
    assert_row(result.oracle, decoded_ce(bundle, tokens, (acts > 0) * on))
    assert_row(result.cyborg, result.oracle)
    assert_row(
        result.mean,
        decoded_ce(bundle, tokens, (on * torch.from_numpy(RATES)).expand_as(acts)),
    )
    assert_row(result.zero, decoded_ce(bundle, tokens, torch.zeros_like(acts)))
    assert len({round(float(getattr(result, name).mean()), 5) for name in ROWS}) == 5
    result.save(tmp_path / "ablation.zanj")
    again: AblationResult = AblationResult.read(tmp_path / "ablation.zanj")
    assert (again.rows == result.rows).all() and (again.cyborg == result.cyborg).all()


@torch.no_grad()
def test_program_masks_write_on_values_and_other_latents_are_zero(bundle: Bundle):
    """Two members with masks: the cyborg row decodes their firings and nothing else."""
    corpus: Corpus = model_corpus(FOLDS)
    members: list[int] = [5, 2]
    rng: np.random.Generator = np.random.default_rng(0)
    masks: Masks = Masks.build(
        iter(rng.random((2, len(FOLDS), 4)) < 0.4), n_windows=len(FOLDS), context=5
    )
    firings: Firings = masks.firings(bundle.device)
    result: AblationResult = evaluate_ablation(
        bundle, corpus, members, ON_VALUES, RATES, firings, CONFIG
    )
    tokens: Tokens = torch.from_numpy(corpus.tokens[result.rows])
    acts: Activations = bundle.sae.encode(bundle.residual(tokens))
    on: Tensor = torch.from_numpy(ON_VALUES)[members]
    kept: Activations = torch.zeros_like(acts)
    kept[..., members] = acts[..., members]
    assert bool((kept > 0).any()) and bool((acts > kept).any())
    assert_row(result.reference, decoded_ce(bundle, tokens, kept))
    truly: Activations = torch.zeros_like(acts)
    truly[..., members] = (acts[..., members] > 0) * on
    assert_row(result.oracle, decoded_ce(bundle, tokens, truly))
    fired: Activations = torch.zeros_like(acts)
    fired[..., members] = torch.from_numpy(masks.take(result.rows)) * on
    assert_row(result.cyborg, decoded_ce(bundle, tokens, fired))
    average: Activations = torch.zeros_like(acts)
    average[..., members] = on * torch.from_numpy(RATES)[members]
    assert_row(result.mean, decoded_ce(bundle, tokens, average))
    assert_row(result.zero, decoded_ce(bundle, tokens, torch.zeros_like(acts)))
    assert len({round(float(getattr(result, name).mean()), 5) for name in ROWS}) == 7


def test_an_sae_that_normalises_its_input_is_refused(bundle: Bundle):
    """Decoding by hand would skip the normalisation, so the run stops first."""
    corpus: Corpus = model_corpus(FOLDS)
    bundle.sae.cfg.normalize_activations = "layer_norm"
    with pytest.raises(AssertionError, match="layer_norm"):
        evaluate_ablation(
            bundle, corpus, [2], ON_VALUES, RATES, oracle(bundle.sae, [2]), CONFIG
        )
