"""HellaSwag, PIQA and ARC-Easy, answered through a replacement.

The lm-eval harness writes the questions and computes the accuracy. All it
asks of a model is how likely a continuation is after a context; this module
answers that with the model whose early layers are replaced. The harness is an
optional dependency, imported only when the benchmarks run.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from jaxtyping import Float, Int
from muutils.json_serialize import serializable_dataclass
from torch import Tensor
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase

from cyborg_lm.clm.config import BenchmarkConfig, Task
from cyborg_lm.core.data import FOLDS, Corpus, Rows
from cyborg_lm.core.model import Bundle, Logits, Residual, Tokens
from cyborg_lm.core.programs.program import Fires, RunPython
from cyborg_lm.core.progress import bar, log
from cyborg_lm.core.records import Record
from cyborg_lm.core.replacement.masks import Fired, Firings, Masks
from cyborg_lm.core.replacement.model import Replacement

type Likelihood = tuple[float, bool]
"""A continuation's summed log-probability, and whether greedy decoding gives it."""

type LogitsOf = Callable[[Rows, Tokens], Logits]
"""Next-token logits for a batch of prompts; the rows say which prompts they are."""


def question_ids(config: BenchmarkConfig, name: str) -> list[int]:
    """The questions of one task that are asked, drawn as the paper drew them."""
    documents: int = config.tasks[name].documents
    if not config.questions or config.questions >= documents:
        return list(range(documents))
    rng: np.random.Generator = np.random.default_rng([config.seed, *name.encode()])
    return sorted(rng.choice(documents, config.questions, replace=False).tolist())


def encode_pair(
    tokenizer: PreTrainedTokenizerBase, context: str, continuation: str
) -> tuple[list[int], list[int]]:
    """Tokens of a context and of its continuation, split the way the harness does.

    Whitespace ending the context goes to the continuation, and the two are
    tokenised together, so a token spanning the boundary belongs to the answer.
    """
    spaces: int = len(context) - len(context.rstrip())
    if spaces:
        continuation, context = context[-spaces:] + continuation, context[:-spaces]
    whole: list[int] = tokenizer.encode(
        context + continuation, add_special_tokens=False
    )
    prefix: list[int] = tokenizer.encode(context, add_special_tokens=False)
    return prefix, whole[len(prefix) :]


@dataclass
class Prompt:
    """One request as the model sees it: BOS, the context, then the answer.

    ``answer`` counts the answer's tokens, which end the prompt. ``truncated``
    says the context lost tokens from its start to fit the model.
    """

    tokens: list[int]
    answer: int
    truncated: bool


def make_prompt(
    tokenizer: PreTrainedTokenizerBase, context: str, continuation: str, limit: int
) -> Prompt:
    """Build a prompt of at most ``limit`` tokens, keeping the whole answer."""
    prefix: list[int]
    answer: list[int]
    prefix, answer = encode_pair(tokenizer, context, continuation)
    assert answer, "a continuation must have at least one token"
    room: int = limit - 1 - len(answer)
    assert room >= 0, "a continuation is longer than the model's context"
    kept: list[int] = prefix[max(len(prefix) - room, 0) :]
    return Prompt(
        [tokenizer.bos_token_id, *kept, *answer], len(answer), len(kept) < len(prefix)
    )


def score(
    prompts: list[Prompt], logits_of: LogitsOf, batch_size: int, device: torch.device
) -> list[Likelihood]:
    """Score every prompt's answer, longest prompts first.

    Prompts of a batch are padded on the right to the longest. The model looks
    only backwards, so what follows a prompt cannot change its logits.
    """
    order: list[int] = sorted(
        range(len(prompts)), key=lambda i: -len(prompts[i].tokens)
    )
    found: dict[int, Likelihood] = {}
    start: int
    progress: tqdm = bar(total=len(prompts), desc="score", unit="request")
    for start in range(0, len(order), batch_size):
        rows: Rows = np.array(order[start : start + batch_size])
        tokens: Tokens = torch.zeros(
            (len(rows), len(prompts[rows[0]].tokens)), dtype=torch.long, device=device
        )
        place: int
        row: int
        for place, row in enumerate(rows.tolist()):
            tokens[place, : len(prompts[row].tokens)] = torch.tensor(
                prompts[row].tokens
            )
        logits: Logits = logits_of(rows, tokens)
        for place, row in enumerate(rows.tolist()):
            end: int = len(prompts[row].tokens)
            first: int = end - prompts[row].answer
            predicted: Float[Tensor, "answer vocab"] = logits[
                place, first - 1 : end - 1
            ].float()
            target: Int[Tensor, " answer"] = tokens[place, first:end]
            chosen: Float[Tensor, "answer 1"] = predicted.log_softmax(-1).gather(
                -1, target[:, None]
            )
            found[row] = (
                float(chosen.sum()),
                bool((predicted.argmax(-1) == target).all()),
            )
        progress.update(len(rows))
    progress.close()
    return [found[index] for index in range(len(prompts))]


def replaced_logits(
    bundle: Bundle, replacement: Replacement, firings: Firings
) -> LogitsOf:
    """The model's logits with its early layers swapped for the replacement."""

    @torch.no_grad()
    def logits_of(rows: Rows, tokens: Tokens) -> Logits:
        """Run the clean model up to the replaced layer, replace, and finish."""
        residual: Residual = bundle.residual(tokens)
        replaced: Residual = replacement(
            bundle.embeddings(tokens), firings(rows, tokens, residual), residual[:, 0]
        ).to(residual.dtype)
        return bundle.downstream(replaced, tokens)

    return logits_of


@serializable_dataclass
class BenchmarkResult(Record):
    """What the harness reported for one task, with what it was asked.

    ``samples`` holds every question with the scores returned for it, and
    ``truncated`` how many prompts lost context to fit the model.
    """

    task: str
    shots: int
    seed: int
    question_ids: list[int]
    metrics: dict[str, Any]
    samples: list[dict[str, Any]]
    task_config: dict[str, Any]
    task_version: str | int | None
    harness_version: str
    truncated: int


PAD: str = "<after the prompt>"
"""Stands where a prompt has already ended, in the corpus built from prompts."""


def prompt_corpus(prompts: list[Prompt], vocab: list[str]) -> Corpus:
    """The prompts as one corpus, so that the mask builder can run programs on them.

    Each prompt is a window, filled out to the longest with ``PAD``, an extra
    entry at the end of the vocabulary. Folds and documents mean nothing here:
    every window is its own document in one fold.
    """
    grid: Int[np.ndarray, "prompts context"] = np.full(
        (len(prompts), max(len(prompt.tokens) for prompt in prompts)), len(vocab)
    )
    index: int
    prompt: Prompt
    for index, prompt in enumerate(prompts):
        grid[index, : len(prompt.tokens)] = prompt.tokens
    return Corpus(
        tokens=grid,
        folds=np.full(len(prompts), FOLDS.index("test")),
        docs=np.arange(len(prompts)),
        vocab=[*vocab, PAD],
    )


def real_tokens_only(run_python: RunPython) -> RunPython:
    """Run programs on each prompt as it is, without what pads it.

    A program is never shown ``PAD``; where a prompt has ended nothing fires.
    """

    def run(source: str, sequences: list[list[str]]) -> Fires:
        """Cut each window at its first ``PAD``, run, and fill the grid back out."""
        real: list[list[str]] = [
            sequence[: sequence.index(PAD)] if PAD in sequence else sequence
            for sequence in sequences
        ]
        found: Fires = run_python(source, real)
        fires: Fires = np.zeros((len(sequences), len(sequences[0])), dtype=bool)
        fires[:, : found.shape[1]] = found
        return fires

    return run


def prompt_firings(masks: Masks, programs: int, device: torch.device) -> Firings:
    """Serve masks built over ``prompt_corpus`` to batches cut to their longest prompt.

    Only the first ``programs`` columns are served: members, then the extras in use.
    """
    every: Firings = masks.firings(device)

    def firings(rows: Rows, tokens: Tokens, residual: Residual) -> Fired:
        """Look the prompts up; drop positions past the batch's width and unused columns."""
        return every(rows, tokens, residual)[:, : tokens.shape[1], :programs]

    return firings


def run_benchmarks(
    logits_for: Callable[[list[Prompt]], LogitsOf],
    tokenizer: PreTrainedTokenizerBase,
    limit: int,
    device: torch.device,
    config: BenchmarkConfig,
    names: list[str],
    out: Path,
) -> None:
    """Run the named tasks through the harness and keep each result as ``<out>/<task>.json``.

    ``logits_for`` is given a task's prompts before any is scored, which is
    when a replacement that fires on programs has them run. ``limit`` is the
    longest prompt the model takes, BOS included.
    """
    harness: ModuleType = importlib.import_module("lm_eval")
    api: ModuleType = importlib.import_module("lm_eval.api.model")

    class Answers(api.LM):
        """The harness's view of the model: continuation likelihoods only."""

        truncated: int = 0

        def loglikelihood(self, requests: list[Any]) -> list[Likelihood]:
            """Score each request's (context, continuation) pair, in the order given."""
            prompts: list[Prompt] = [
                make_prompt(tokenizer, *request.args, limit) for request in requests
            ]
            self.truncated += sum(prompt.truncated for prompt in prompts)
            return score(prompts, logits_for(prompts), config.batch_size, device)

        def loglikelihood_rolling(self, requests: list[Any]) -> list[float]:
            """Perplexity tasks are not part of the paper's benchmarks."""
            raise NotImplementedError("only multiple-choice tasks are supported")

        def generate_until(self, requests: list[Any]) -> list[str]:
            """Generation tasks are not part of the paper's benchmarks."""
            raise NotImplementedError("only multiple-choice tasks are supported")

    name: str
    for name in names:
        task: Task = config.tasks[name]
        ids: list[int] = question_ids(config, name)
        log(f"task {name}: {len(ids):,} questions, {task.shots} shots", "magenta")
        model: Answers = Answers()
        raw: dict[str, Any] = harness.simple_evaluate(
            model=model,
            tasks=[name],
            num_fewshot=task.shots,
            samples={name: ids},
            random_seed=config.seed,
            numpy_random_seed=config.seed,
            torch_random_seed=config.seed,
            fewshot_random_seed=config.seed,
            log_samples=True,
        )
        BenchmarkResult(
            task=name,
            shots=task.shots,
            seed=config.seed,
            question_ids=ids,
            metrics=raw["results"][name],
            samples=raw["samples"][name],
            task_config=raw["configs"][name],
            task_version=raw["versions"][name],
            harness_version=harness.__version__,
            truncated=model.truncated,
        ).save(out / f"{name}.json")
        log(
            f"task {name}: acc_norm {raw['results'][name]['acc_norm,none']:.4f}, "
            f"{model.truncated:,} prompts truncated; wrote {out / f'{name}.json'}",
            "green",
        )
