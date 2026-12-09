"""A frozen transformer, its SAE, and the layer where the two meet."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from jaxtyping import Float, Int
from sae_lens import SAE
from torch import Tensor
from transformer_lens import HookedTransformer
from transformers import PreTrainedTokenizerBase

from cyborg_lm.core.config import ModelConfig
from cyborg_lm.core.progress import step

type Tokens = Int[Tensor, "batch context"]
type Residual = Float[Tensor, "batch context width"]
type Logits = Float[Tensor, "batch context vocab"]


@dataclass
class Bundle:
    """The teacher model split at one residual stream, with the SAE read there.

    ``layer`` is the block whose output the SAE encodes. ``residual`` runs the
    model up to that point and ``downstream`` runs the rest, so a replacement
    can be swapped in between them.
    """

    model: HookedTransformer
    sae: SAE
    layer: int

    def __post_init__(self) -> None:
        """Freeze both networks: only replacements and tuned copies ever train."""
        self.model.eval().requires_grad_(False)
        self.sae.eval().requires_grad_(False)

    @property
    def device(self) -> torch.device:
        """Where the teacher's weights live."""
        return self.model.W_E.device

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        """The teacher's tokenizer; a model loaded by name always has one."""
        assert self.model.tokenizer is not None
        return self.model.tokenizer

    def residual(self, tokens: Tokens) -> Residual:
        """Residual stream after block ``layer``: what the SAE encodes."""
        return self.model(tokens, stop_at_layer=self.layer + 1)

    def embeddings(self, tokens: Tokens) -> Residual:
        """Residual stream entering block zero: the readout's only input."""
        return self.model(tokens, stop_at_layer=0).float()

    def downstream(
        self,
        residual: Residual,
        tokens: Tokens,
        model: HookedTransformer | None = None,
    ) -> Logits:
        """Run the blocks after ``layer`` on a clean or replaced residual stream.

        ``model`` is a tuned copy of the teacher when whole-model finetuning is on.
        """
        return (model or self.model)(
            residual, start_at_layer=self.layer + 1, tokens=tokens, return_type="logits"
        )


def load(config: ModelConfig) -> Bundle:
    """Download the SAE, then the transformer it was trained on."""
    sae: SAE
    model: HookedTransformer
    hook: re.Match[str] | None
    with step(f"loading {config.name} and its SAE on {config.device}", spin=True):
        sae = SAE.from_pretrained(
            release=config.release, sae_id=config.sae_id, device=config.device
        )
        hook = re.fullmatch(
            r"blocks\.(\d+)\.hook_resid_post", sae.cfg.metadata.hook_name
        )
        assert hook is not None, "only residual-stream SAEs are supported"
        model = HookedTransformer.from_pretrained_no_processing(
            config.name,
            device=config.device,
            **(sae.cfg.metadata.model_from_pretrained_kwargs or {}),
        )
    return Bundle(model, sae, int(hook[1]))
