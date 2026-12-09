"""The replacement module: what the programs write, plus an optional readout."""

from __future__ import annotations

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn

from cyborg_lm.core.config import Readout
from cyborg_lm.core.model import Residual
from cyborg_lm.core.replacement.masks import Fired


class Replacement(nn.Module):
    """Program writes plus an optional readout of token embeddings.

    Each *member* program stands for one SAE latent: when it fires it writes
    that latent's vector ``W[latent]`` scaled by ``on_values[latent]``, the
    latent's mean activation. ``W`` starts as the SAE decoder and keeps all its
    rows, used or not. Each *extra* program is a second program for a latent
    that already has a member; it writes its own free vector in ``V``.

    The readout adds ``x @ A + c`` for ``embed1``, where ``x`` is the current
    token's embedding; ``mlp2`` concatenates the previous token's embedding to
    ``x`` and adds ``relu(x @ W1) @ W2``.

    There is exactly one trainable intercept: ``bias`` when there are programs,
    otherwise ``c``. Training both would leave their split undetermined.
    """

    def __init__(
        self,
        width: int,
        d_sae: int,
        members: list[int],
        extra_parents: list[int],
        readout: Readout,
        hidden: int,
        seed: int,
    ) -> None:
        """Allocate zeros; ``initialize`` fills them from data.

        ``hidden`` and ``seed`` size and seed the ``mlp2`` hidden layer, the only
        randomly initialised tensor.
        """
        super().__init__()
        has_programs: bool = bool(members) or bool(extra_parents)
        self.members: Int[Tensor, " members"]
        self.extra_parents: Int[Tensor, " extras"]
        self.on_values: Float[Tensor, " latents"]
        self.register_buffer("members", torch.tensor(members, dtype=torch.long))
        self.register_buffer(
            "extra_parents", torch.tensor(extra_parents, dtype=torch.long)
        )
        self.register_buffer("on_values", torch.zeros(d_sae))
        self.W: nn.Parameter = nn.Parameter(
            torch.zeros(d_sae, width), requires_grad=has_programs
        )
        self.bias: nn.Parameter = nn.Parameter(
            torch.zeros(width), requires_grad=has_programs
        )
        self.V: nn.Parameter = nn.Parameter(torch.zeros(len(extra_parents), width))
        self.c: nn.Parameter = nn.Parameter(
            torch.zeros(width), requires_grad=not has_programs
        )
        inputs: int = width * (2 if readout == "mlp2" else 1)
        self.A: nn.Parameter | None = None
        self.W1: nn.Parameter | None = None
        self.W2: nn.Parameter | None = None
        if readout != "none":
            self.A = nn.Parameter(torch.zeros(inputs, width))
        if readout == "mlp2":
            generator: torch.Generator = torch.Generator().manual_seed(seed)
            self.W1 = nn.Parameter(
                torch.randn(inputs, hidden, generator=generator) * (2 / inputs) ** 0.5
            )
            self.W2 = nn.Parameter(torch.zeros(hidden, width))

    def inputs(self, embeddings: Residual) -> Float[Tensor, "batch context inputs"]:
        """What the readout sees: the current embedding, and for ``mlp2`` the previous one."""
        embeddings = embeddings.float()
        if self.W1 is None:
            return embeddings
        previous: Residual = torch.cat((embeddings[:, :1], embeddings[:, :-1]), dim=1)
        return torch.cat((embeddings, previous), dim=-1)

    def write(self, fired: Fired) -> Residual:
        """What the programs write: member vectors at their on-values, plus extras."""
        n: int = len(self.members)
        activations: Float[Tensor, "batch context latents"] = fired.new_zeros(
            (*fired.shape[:2], len(self.on_values)), dtype=torch.float32
        )
        activations[..., self.members] = (
            fired[..., :n].float() * self.on_values[self.members]
        )
        return activations @ self.W + self.bias + fired[..., n:].float() @ self.V

    def forward(
        self, embeddings: Residual, fired: Fired, bos: Float[Tensor, "batch width"]
    ) -> Residual:
        """The replaced residual stream; position zero keeps the clean BOS state."""
        out: Residual = self.write(fired)
        if self.A is not None:
            x: Float[Tensor, "batch context inputs"] = self.inputs(embeddings)
            readout: Residual = x @ self.A + self.c
            if self.W1 is not None and self.W2 is not None:
                readout = readout + torch.relu(x @ self.W1) @ self.W2
            out = readout + out
        return torch.cat((bos[:, None], out[:, 1:]), dim=1)

    def reference(self, name: str) -> Tensor:
        """The tensor whose RMS sets the learning rate of parameter ``name``.

        Normally the parameter itself. Two parameters start at zero and borrow a
        scale: ``W2`` from ``A``, whose output it adds to, and ``V`` from the
        scaled decoder rows of the latents its extras belong to.
        """
        if name == "W2":
            assert self.A is not None
            return self.A
        if name == "V":
            parents: Int[Tensor, " extras"] = self.extra_parents
            return self.on_values[parents, None] * self.W.detach()[parents]
        return self.get_parameter(name)
