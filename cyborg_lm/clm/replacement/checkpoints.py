"""Load the paper's published checkpoints into the core replacement model.

A published checkpoint is a ``.pt`` file of named tensors beside a run record
(JSON). Its tensors use the original names and a compact layout; this module
moves them into a ``cyborg_lm.core.replacement.model.Replacement`` without
changing a value, so the core's forward pass reproduces the original outputs
exactly in float32.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor

from cyborg_lm.core.replacement.model import Replacement

type FiringSource = Literal["none", "program", "oracle"]
"""What decides the firings: nothing (a readout alone), the published programs,
or the SAE's own latents."""

UNSUPPORTED: dict[str, str] = {
    "tune_layers": "trains blocks of the model, which the .pt file does not hold",
    "tune_head": "trains the unembedding, which the .pt file does not hold",
    "tune_front": "trains the early blocks, which the .pt file does not hold",
    "replace_layers": "replaces a different span of layers",
}
"""Original training options whose checkpoints are not plain replacements."""


@dataclass
class PublishedCheckpoint:
    """A published checkpoint as a core replacement, and what feeds it."""

    replacement: Replacement
    source: FiringSource


def convert(
    state: dict[str, Tensor], run: dict[str, Any], d_sae: int, extra_parents: list[int]
) -> PublishedCheckpoint:
    """Move original tensors into a ``Replacement``.

    The original stores each member's on-value in a compact ``on_value`` aligned
    with ``members``; the core keeps one per latent, so they are scattered to
    full width. ``b`` is the core's ``bias``. Nothing is multiplied together or
    summed: the original computes ``(activations @ W + b) + extras @ V`` and
    ``(x @ A + c) + mlp`` and adds the two, and so does the core, which is what
    makes the outputs bit-identical.

    ``extra_parents`` names the latent each extra program belongs to, in column
    order. ``d_sae`` is needed because a readout-only checkpoint has no decoder
    to read it from.
    """
    args: dict[str, Any] = run["args"]
    option: str
    reason: str
    for option, reason in UNSUPPORTED.items():
        assert not args.get(option), f"{option}: {reason}"
    assert args.get("extra_control") in (None, "none"), (
        "a control run's extras do not fire where its programs say"
    )
    mask: str | None = args["mask"]
    assert mask in (None, "program", "oracle"), f"unsupported firing source {mask}"
    assert mask is None or args["param"] == "vec", "only write-vector training"
    members: list[int] = state["members"].tolist()
    replacement: Replacement = Replacement(
        width=state["c"].numel(),
        d_sae=d_sae,
        members=members,
        extra_parents=extra_parents,
        readout=args["readout"],
        hidden=state["W1"].shape[1] if "W1" in state else 0,
        seed=args["seed"],
    )
    weights: dict[str, Tensor] = replacement.state_dict()
    name: str
    for name in ("A", "c", "W1", "W2", "W", "V"):
        if name in state:
            weights[name] = state[name]
    if mask is not None:
        weights["bias"] = state["b"]
        weights["on_values"] = torch.zeros(d_sae).scatter(
            0, state["members"].long(), state["on_value"]
        )
    replacement.load_state_dict(weights)
    replacement.requires_grad_(False)
    return PublishedCheckpoint(replacement, mask or "none")
