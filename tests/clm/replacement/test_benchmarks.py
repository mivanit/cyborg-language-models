"""Benchmark scoring: prompt boundaries, truncation, batching, and the harness adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from helpers import install_harness, native
from torch import Tensor

from cyborg_lm.clm.config import BenchmarkConfig, Task
from cyborg_lm.clm.replacement.benchmarks import (
    PAD,
    BenchmarkResult,
    Likelihood,
    Prompt,
    encode_pair,
    make_prompt,
    prompt_corpus,
    prompt_firings,
    question_ids,
    real_tokens_only,
    replaced_logits,
    run_benchmarks,
    score,
)
from cyborg_lm.clm.replacement.experiments import oracle, silent
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Bundle
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.replacement.masks import Masks, program_masks
from cyborg_lm.core.replacement.model import Replacement

CPU: torch.device = torch.device("cpu")


class TinyTokenizer:
    """Character tokens, with one merge so that joint tokenisation matters."""

    bos_token_id: int = 0
    ids: dict[str, int] = {"a": 1, "b": 2, " ": 3, "é": 4, "bc": 5}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Tokenize characters with a context-sensitive merge at the answer boundary."""
        if text == "abc":
            return [1, 5]
        if text == "bc":
            return [2, 5]
        return [self.ids[character] for character in text]


def next_token_logits(rows: Rows, tokens: Tensor) -> Tensor:
    """Logits that favour the token after each one, so scores can be worked out by hand."""
    logits: Tensor = torch.zeros(*tokens.shape, 6)
    logits.scatter_(-1, ((tokens + 1) % 6)[..., None], 2.0)
    return logits


def test_prompts_keep_the_harness_boundary_and_cut_context_from_the_left():
    """Prompt construction preserves answers while trimming context to fit the limit."""
    tokenizer: Any = TinyTokenizer()
    assert encode_pair(tokenizer, "a", "bc") == ([1], [5])
    assert make_prompt(tokenizer, "", "ab", 8) == Prompt([0, 1, 2], 2, False)
    assert make_prompt(tokenizer, "a ", "b", 8) == Prompt([0, 1, 3, 2], 2, False)
    assert make_prompt(tokenizer, "a", "é", 8) == Prompt([0, 1, 4], 1, False)
    assert make_prompt(tokenizer, "aaaa", "b", 4) == Prompt([0, 1, 1, 2], 1, True)
    assert make_prompt(tokenizer, "a", "bbb", 4) == Prompt([0, 2, 2, 2], 3, True)
    with pytest.raises(AssertionError, match="at least one"):
        make_prompt(tokenizer, "a", "", 8)
    with pytest.raises(AssertionError, match="longer"):
        make_prompt(tokenizer, "", "bbbb", 4)


def test_scores_are_the_answer_tokens_log_probabilities_in_the_order_asked():
    """Batching preserves request order and sums only continuation log probabilities."""
    tokenizer: Any = TinyTokenizer()
    prompts: list[Prompt] = [
        make_prompt(tokenizer, context, continuation, 8)
        for context, continuation in (("", "ab"), ("aa", "a"), ("a ", "é"), ("", "b"))
    ]
    step: float = float(torch.tensor([0.0, 2, 0, 0, 0, 0]).log_softmax(0)[1])
    miss: float = float(torch.tensor([0.0, 2, 0, 0, 0, 0]).log_softmax(0)[0])
    expected: list[Likelihood] = [
        (2 * step, True),  # 0 -> a -> b: each the favoured next token
        (miss, False),  # a after a
        (miss + step, False),  # space after a misses, é after space is favoured
        (miss, False),  # b straight after BOS
    ]
    batch: int
    for batch in (1, 2, 8):
        found: list[Likelihood] = score(prompts, next_token_logits, batch, CPU)
        assert [greedy for _, greedy in found] == [greedy for _, greedy in expected]
        assert np.allclose([s for s, _ in found], [s for s, _ in expected])


def test_padding_a_batch_does_not_change_a_replaced_models_scores(bundle: Bundle):
    """Ragged prompts receive the same replacement scores alone or in padded batches."""
    rng: np.random.Generator = np.random.default_rng(0)
    prompts: list[Prompt] = [
        Prompt([0, *rng.integers(1, 16, size=length).tolist()], answer, False)
        for length, answer in ((7, 2), (3, 1), (5, 3), (2, 2), (6, 1))
    ]
    members: list[int] = [1, 3, 6]
    replacement: Replacement = Replacement(16, 8, members, [], "mlp2", 8, 0)
    with torch.no_grad():
        parameter: Tensor
        for parameter in replacement.parameters():
            parameter.normal_(std=0.3)
    arm: Any
    for arm in (oracle(bundle.sae, members), None):
        chosen: Replacement = (
            replacement if arm else Replacement(16, 8, [], [], "embed1", 8, 0)
        )
        logits_of: Any = replaced_logits(bundle, chosen, arm or silent)
        together: list[Likelihood] = score(prompts, logits_of, 5, CPU)
        alone: list[Likelihood] = score(prompts, logits_of, 1, CPU)
        assert np.allclose([s for s, _ in together], [s for s, _ in alone], atol=1e-5)
        assert len({round(s, 4) for s, _ in together}) == len(prompts)


def test_programs_run_on_each_prompt_as_it_is_and_fire_nowhere_past_its_end():
    """Programs see real tokens only and produce no firings on padding positions."""
    vocab: list[str] = ["<bos>", "a", "b", "c"]
    prompts: list[Prompt] = [
        Prompt([0, 1, 2, 3, 2, 1], 1, False),
        Prompt([0, 2], 1, False),
        Prompt([0, 3, 1, 2], 2, False),
    ]
    corpus: Corpus = prompt_corpus(prompts, vocab)
    assert corpus.tokens.shape == (3, 6) and corpus.strings(np.array([1])) == [
        ["b", PAD, PAD, PAD, PAD]
    ]
    programs: list[Program] = [
        Program(latent=0, kind="lists", family="unigram", tokens=["b"]),
        Program(
            latent=1,
            kind="python",
            family="llm",
            source="def feature(prefix):\n    assert 'after' not in prefix[-1]\n"
            "    return len(prefix) % 2 == 1\n",
        ),
        Program(latent=1, kind="lists", family="bigram", pairs=[["<START>", "b"]]),
    ]
    masks: Masks = program_masks(
        programs, corpus, np.arange(3), real_tokens_only(native)
    )
    assert masks.crashed.sum() == 0, "no program was shown the padding"
    dense: np.ndarray = masks.take(np.arange(3))
    assert dense[0, :, 0].tolist() == [0, 0, 1, 0, 1, 0]
    assert dense[1, :, 1].tolist() == [0, 1, 0, 0, 0, 0]
    assert dense[2, :, 1].tolist() == [0, 1, 0, 1, 0, 0]
    assert dense[:, :, 2].tolist() == [[0] * 6, [0, 1, 0, 0, 0, 0], [0] * 6]
    served: Tensor = prompt_firings(masks, 2, CPU)(
        np.array([2, 1]), torch.zeros(2, 4, dtype=torch.long), torch.zeros(2, 4, 1)
    )
    assert served.shape == (2, 4, 2) and served[0, :, 1].tolist() == [0, 1, 0, 1]


def test_question_ids_follow_the_papers_seed_stream():
    """Question sampling uses the task-specific seed and zero requests the full set."""
    config: BenchmarkConfig = BenchmarkConfig(
        tasks={"hellaswag": Task(shots=10, documents=10042)},
        questions=1000,
        seed=1234,
        batch_size=4,
        block=8,
    )
    expected: list[int] = sorted(
        np.random.default_rng([1234, *b"hellaswag"])
        .choice(10042, 1000, replace=False)
        .tolist()
    )
    assert question_ids(config, "hellaswag") == expected
    config.questions = 0
    assert question_ids(config, "hellaswag") == list(range(10042))


def test_the_harness_gets_the_settings_and_its_results_are_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Harness settings, sampled questions and measured results survive the adapter."""
    calls: list[dict[str, Any]] = install_harness(
        monkeypatch, "piqa", [("", "ab"), ("aaaaaaa", "b")]
    )
    config: BenchmarkConfig = BenchmarkConfig(
        tasks={"piqa": Task(shots=0, documents=3)},
        questions=2,
        seed=7,
        batch_size=2,
        block=8,
    )
    tokenizer: Any = TinyTokenizer()
    run_benchmarks(
        lambda prompts: next_token_logits, tokenizer, 6, CPU, config, ["piqa"], tmp_path
    )
    assert calls[0]["samples"] == {"piqa": question_ids(config, "piqa")}
    assert calls[0]["num_fewshot"] == 0 and calls[0]["log_samples"] is True
    assert all(
        calls[0][name] == 7
        for name in (
            "random_seed",
            "numpy_random_seed",
            "torch_random_seed",
            "fewshot_random_seed",
        )
    )
    kept: BenchmarkResult = BenchmarkResult.read(tmp_path / "piqa.json")
    assert kept.metrics == {"acc_norm,none": 0.5} and kept.harness_version == "fixture"
    assert kept.question_ids == question_ids(config, "piqa") and kept.truncated == 1
    assert kept.samples[0]["resps"][0][1] is True


class ByteTokenizer:
    """One token per UTF-8 byte, so that a real benchmark's text can be encoded."""

    bos_token_id: int = 0

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Return each byte's value plus one; zero is kept for BOS."""
        return [byte + 1 for byte in text.encode()]


def byte_logits(rows: Rows, tokens: Tensor) -> Tensor:
    """Logits over the byte vocabulary that favour the byte value after each token's."""
    logits: Tensor = torch.zeros(*tokens.shape, 257)
    logits.scatter_(-1, ((tokens + 1) % 257)[..., None], 2.0)
    return logits


def test_the_installed_harness_asks_real_questions_and_returns_what_is_kept(
    tmp_path: Path,
):
    """The real lm-eval takes the adapter, asks the chosen questions and reports accuracy.

    Skipped without the ``benchmarks`` extra. It fetches PIQA's questions from
    Hugging Face the first time it runs.
    """
    harness: Any = pytest.importorskip("lm_eval")
    config: BenchmarkConfig = BenchmarkConfig(
        tasks={"piqa": Task(shots=0, documents=1838)},
        questions=3,
        seed=1234,
        batch_size=2,
        block=8,
    )
    tokenizer: Any = ByteTokenizer()
    run_benchmarks(
        lambda prompts: byte_logits, tokenizer, 2048, CPU, config, ["piqa"], tmp_path
    )
    kept: BenchmarkResult = BenchmarkResult.read(tmp_path / "piqa.json")
    assert kept.harness_version == harness.__version__ and kept.shots == 0
    assert kept.question_ids == question_ids(config, "piqa")
    assert sorted(sample["doc_id"] for sample in kept.samples) == kept.question_ids
    assert all(len(sample["resps"]) == 2 for sample in kept.samples), "two answers each"
    assert 0.0 <= kept.metrics["acc_norm,none"] <= 1.0
    assert kept.task_config["num_fewshot"] == 0 and kept.truncated == 0
