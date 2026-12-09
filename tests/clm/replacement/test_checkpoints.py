"""Published checkpoints reproduce the original arithmetic through the core model."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor

from cyborg_lm.clm.replacement.checkpoints import PublishedCheckpoint, convert

MEMBERS: list[int] = [3, 1]
EXTRA_PARENTS: list[int] = [3, 1, 1]


def original(
    mask: str | None, readout: str
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """A checkpoint laid out as the original training script saved it."""
    generator: torch.Generator = torch.Generator().manual_seed(7)
    inputs: int = 32 if readout == "mlp2" else 16
    state: dict[str, Tensor] = {
        "members": torch.tensor(MEMBERS if mask else [], dtype=torch.int32),
        "on_value": torch.rand(len(MEMBERS) if mask else 0, generator=generator),
        "A": torch.randn(inputs, 16, generator=generator),
        "c": torch.randn(16, generator=generator),
    }
    if mask:
        state |= {
            "W": torch.randn(8, 16, generator=generator),
            "b": torch.randn(16, generator=generator),
        }
    if mask == "program":
        state["V"] = torch.randn(len(EXTRA_PARENTS), 16, generator=generator)
    if readout == "mlp2":
        state |= {
            "W1": torch.randn(32, 5, generator=generator),
            "W2": torch.randn(5, 16, generator=generator),
        }
    args: dict[str, Any] = {
        "mask": mask,
        "readout": readout,
        "param": "vec",
        "mlp_hidden": 5,
        "seed": 2,
    }
    return state, {"args": args}


def original_forward(
    state: dict[str, Tensor],
    mask: str | None,
    readout: str,
    embeddings: Tensor,
    fired: Tensor,
    bos: Tensor,
) -> Tensor:
    """The original script's write, term by term in its order of operations."""
    features: Tensor = embeddings
    if readout == "mlp2":
        previous: Tensor = torch.cat((embeddings[:, :1], embeddings[:, :-1]), dim=1)
        features = torch.cat((embeddings, previous), dim=-1)
    out: Tensor = features @ state["A"] + state["c"]
    if readout == "mlp2":
        out = out + torch.relu(features @ state["W1"]) @ state["W2"]
    if mask:
        activations: Tensor = torch.zeros(*fired.shape[:2], 8)
        column: int
        member: int
        for column, member in enumerate(MEMBERS):
            activations[..., member] = torch.where(
                fired[..., column].bool(), state["on_value"][column], 0.0
            )
        base: Tensor = activations @ state["W"] + state["b"]
        if mask == "program":
            base = base + fired[..., len(MEMBERS) :] @ state["V"]
        out = out + base
    out[:, 0] = bos
    return out


@pytest.mark.parametrize("mask", [None, "oracle", "program"])
@pytest.mark.parametrize("readout", ["embed1", "mlp2"])
def test_converted_checkpoint_matches_original_arithmetic(
    mask: str | None, readout: str
):
    """Converted weights reproduce each original readout and firing combination exactly."""
    state: dict[str, Tensor]
    run: dict[str, Any]
    state, run = original(mask, readout)
    parents: list[int] = EXTRA_PARENTS if mask == "program" else []
    loaded: PublishedCheckpoint = convert(state, run, d_sae=8, extra_parents=parents)
    generator: torch.Generator = torch.Generator().manual_seed(29)
    embeddings: Tensor = torch.randn(2, 5, 16, generator=generator)
    residual: Tensor = torch.randn(2, 5, 16, generator=generator)
    columns: int = {None: 0, "oracle": 2, "program": 5}[mask]
    fired: Tensor = torch.randint(0, 2, (2, 5, columns), generator=generator).float()
    fired[:, 0] = 0
    actual: Tensor = loaded.replacement(embeddings, fired, residual[:, 0])
    expected: Tensor = original_forward(
        state, mask, readout, embeddings, fired, residual[:, 0]
    )
    assert torch.equal(actual, expected)
    assert loaded.source == (mask or "none")
    assert not any(p.requires_grad for p in loaded.replacement.parameters())


def test_recipes_the_file_cannot_represent_are_refused():
    """A checkpoint without tuned layers cannot claim to restore a finetuned model."""
    state: dict[str, Tensor]
    run: dict[str, Any]
    state, run = original("program", "embed1")
    run["args"]["tune_layers"] = True
    with pytest.raises(AssertionError, match="tune_layers"):
        convert(state, run, d_sae=8, extra_parents=EXTRA_PARENTS)
