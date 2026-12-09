"""Train the replacement for one epoch, and the record of a trained one."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator
from typing import TypeAlias

import numpy as np
import torch
from jaxtyping import Float
from muutils.json_serialize import serializable_dataclass
from torch import Tensor, nn
from tqdm import tqdm
from transformer_lens import HookedTransformer

from cyborg_lm.core.config import TrainConfig
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Bundle, Logits, Residual
from cyborg_lm.core.progress import bar, log, step as timed
from cyborg_lm.core.records import Record
from cyborg_lm.core.replacement.batch import Batch, make_batch
from cyborg_lm.core.replacement.evaluate import Evaluation, evaluate, losses
from cyborg_lm.core.replacement.initialize import initialize
from cyborg_lm.core.replacement.masks import Firings
from cyborg_lm.core.replacement.model import Replacement

Weights: TypeAlias = dict[str, Tensor]
"""A state dict. A plain alias because it types a saved field."""


def learning_rate(step: int, steps: int, peak: float) -> float:
    """Linear warm-up over the first tenth (at most 50 steps), then cosine decay to zero."""
    warmup: int = min(50, max(1, steps // 10))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress: float = (step - warmup) / max(1, steps - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def tuned_copy(bundle: Bundle, config: TrainConfig) -> HookedTransformer | None:
    """A copy of the teacher whose later blocks train alongside the replacement.

    ``tune_layers`` unfreezes every block after the replaced layer and
    ``tune_head`` the final norm and unembedding. With neither, the rest of the
    model stays frozen and there is no copy.
    """
    prefixes: list[str] = []
    if config.tune_layers:
        prefixes += [
            f"blocks.{i}." for i in range(bundle.layer + 1, bundle.model.cfg.n_layers)
        ]
    if config.tune_head:
        prefixes += ["ln_final.", "unembed."]
    if not prefixes:
        return None
    student: HookedTransformer = copy.deepcopy(bundle.model)
    name: str
    parameter: nn.Parameter
    for name, parameter in student.named_parameters():
        parameter.requires_grad_(name.startswith(tuple(prefixes)))
    return student


def rms(tensor: Tensor) -> float:
    """Root mean square of a tensor's entries."""
    return float(tensor.detach().float().square().mean().sqrt())


@serializable_dataclass
class Trained(Record):
    """A trained replacement: its weights, any tuned model weights, and its curves.

    ``losses`` is the training loss at every step. ``dev_steps`` are the steps
    after which the dev fold was measured (zero is the least-squares start,
    before any training), with the mean KL and cross-entropy found there.
    """

    weights: Weights
    tuned: Weights
    losses: list[float]
    dev_steps: list[int]
    dev_kl: list[float]
    dev_ce: list[float]

    def restore(
        self, bundle: Bundle, config: TrainConfig
    ) -> tuple[Replacement, HookedTransformer | None]:
        """Rebuild the replacement, and the tuned copy if there was one."""
        replacement: Replacement = Replacement(
            bundle.model.cfg.d_model,
            bundle.sae.cfg.d_sae,
            self.weights["members"].tolist(),
            self.weights["extra_parents"].tolist(),
            config.readout,
            config.hidden,
            config.seed,
        ).to(bundle.device)
        replacement.load_state_dict(self.weights)
        student: HookedTransformer | None = tuned_copy(bundle, config)
        if student is not None:
            student.load_state_dict(self.tuned, strict=False)
        return replacement, student


def train(
    bundle: Bundle,
    corpus: Corpus,
    replacement: Replacement,
    firings: Firings,
    on_values: Float[np.ndarray, " latents"],
    rates: Float[np.ndarray, " latents"],
    config: TrainConfig,
) -> Trained:
    """Initialise the replacement, then train it for one epoch of the train fold.

    The loss is the KL divergence from the untouched model's next-token
    distribution to the one produced with the replaced residual stream. Each
    tensor's learning rate is ``config.lr`` times its RMS when training starts,
    so one number sets a comparable relative step for tensors of very different
    scale. A tensor of the tuned copy that is exactly zero (a bias the
    architecture does not use) therefore stays zero.

    The dev fold is measured before training and after each of
    ``config.dev_evals`` equal parts of the epoch; with zero, never.
    """
    rows: Rows = corpus.rows("train")
    size: int = config.batch_size
    dev_steps: list[int] = []
    dev_kl: list[float] = []
    dev_ce: list[float] = []

    def measure_dev(step: int) -> None:
        """Record the dev fold's mean KL and cross-entropy after ``step`` steps."""
        found: Evaluation = evaluate(
            bundle, corpus, replacement, student, firings, "dev", size
        )
        dev_steps.append(step)
        dev_kl.append(float(found.kl.mean()))
        dev_ce.append(float(found.ce.mean()))
        log(f"dev after step {step}: KL {dev_kl[-1]:.6f}, CE {dev_ce[-1]:.4f}")

    def initial_batches() -> Iterator[Batch]:
        """The first ``init_windows`` training windows, in corpus order."""
        start: int
        for start in bar(
            range(0, min(config.init_windows, len(rows)), size),
            desc="initialize",
            unit="batch",
            leave=False,
        ):
            stop: int = min(start + size, config.init_windows)
            yield make_batch(bundle, corpus, rows[start:stop], firings)

    with timed(
        f"least-squares start on the first {min(config.init_windows, len(rows)):,} windows"
    ):
        initialize(replacement, bundle.sae, initial_batches, on_values, rates)
    student: HookedTransformer | None = tuned_copy(bundle, config)
    groups: list[dict[str, object]] = []
    name: str
    parameter: nn.Parameter
    for name, parameter in replacement.named_parameters():
        if parameter.requires_grad and parameter.numel():
            scale: float = rms(replacement.reference(name))
            assert scale > 0, f"{name} has no scale to set its learning rate"
            groups.append({"params": [parameter], "scale": scale})
    if student is not None:
        for parameter in student.parameters():
            if parameter.requires_grad and rms(parameter) > 0:
                groups.append({"params": [parameter], "scale": rms(parameter)})
    optimizer: torch.optim.Adam = torch.optim.Adam(groups, lr=config.lr)
    steps: int = len(rows) // size
    order: Rows = np.random.default_rng([config.seed, 1]).permutation(rows)
    marks: set[int] = {
        round(steps * part / config.dev_evals)
        for part in range(1, config.dev_evals + 1)
    }
    if config.dev_evals:
        measure_dev(0)
    history: list[float] = []
    step: int
    progress: tqdm = bar(range(steps), desc="train", unit="step")
    for step in progress:
        group: dict[str, object]
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, steps, config.lr) * group["scale"]
        batch: Batch = make_batch(
            bundle, corpus, order[step * size : (step + 1) * size], firings
        )
        replaced: Residual = replacement(
            batch.embeddings, batch.fired, batch.residual[:, 0]
        ).to(batch.residual.dtype)
        with torch.no_grad():
            teacher: Logits = bundle.downstream(batch.residual, batch.tokens)
        kl: Float[Tensor, " batch"]
        _, kl = losses(
            bundle.downstream(replaced, batch.tokens, student), teacher, batch.tokens
        )
        loss: Tensor = kl.mean()
        assert torch.isfinite(loss), f"loss is {float(loss)} at step {step}"
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        if step % 50 == 0:
            progress.set_postfix(kl=f"{history[-1]:.4f}", refresh=False)
        if step + 1 in marks:
            measure_dev(step + 1)
    if history:
        log(f"trained {steps:,} steps, last KL {history[-1]:.4f}", "green")
    return Trained(
        weights=dict(replacement.state_dict()),
        tuned={}
        if student is None
        else {n: p.detach() for n, p in student.named_parameters() if p.requires_grad},
        losses=history,
        dev_steps=dev_steps,
        dev_kl=dev_kl,
        dev_ce=dev_ce,
    )
