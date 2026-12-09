"""The one TOML file that drives every stage.

Nothing here has a default: every setting a run depends on is written in its
TOML, so two runs differ only where their files differ. ``example.toml`` lists
every field with a comment.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, is_dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias, get_args, get_origin, get_type_hints

# Plain aliases, not ``type`` statements: muutils cannot yet validate those in
# the fields of a saved record.
FoldName: TypeAlias = Literal[
    "census", "fit", "tune", "val", "test", "train", "dev", "lm_test"
]
"""Explanation folds (census to test) and replacement-training folds (train to lm_test)."""

Readout: TypeAlias = Literal["none", "embed1", "mlp2"]
"""How the replacement reads token embeddings: not at all, a linear map of the
current token, or that plus an MLP over the current and previous tokens."""


@dataclass(kw_only=True)
class ModelConfig:
    """The frozen transformer and the SAE whose latents get explained."""

    name: str
    release: str
    sae_id: str
    device: str


@dataclass(kw_only=True)
class DataConfig:
    """Where documents come from and how many windows each fold takes.

    ``source`` is JSON lines (optionally ``.zst``) with a ``text`` field.
    ``context`` counts the BOS token, so programs see ``context - 1`` tokens.
    """

    source: Path
    context: int
    windows_per_document: int
    windows: dict[FoldName, int]


@dataclass(kw_only=True)
class ExplainConfig:
    """Which latents to explain.

    An empty ``latents`` means every latent that fires on at least
    ``min_firing_rate`` of census tokens.
    """

    latents: list[int]
    min_firing_rate: float
    collect_batch_size: int
    select_tolerance: float


@dataclass(kw_only=True)
class SandboxConfig:
    """The WebAssembly interpreter that runs untrusted programs, and its limits.

    ``wasmtime`` is the runtime's executable: a name looked up on the path, or
    a path to the file (``~`` is the home directory).
    """

    wasmtime: str
    timeout: float
    memory_mb: int
    windows_per_process: int


@dataclass(kw_only=True)
class LLMConfig:
    """The language model that writes programs, and what it may spend.

    ``prices`` are US dollars per million input and output tokens.
    """

    model: str
    rounds: int
    max_tokens: int
    max_spend: float
    prices: list[float]
    seed: int
    examples: int
    weak_examples: int
    lexicon_rows: int


@dataclass(kw_only=True)
class SwarmConfig:
    """Where the scoring server for swarm workers listens."""

    host: str
    port: int


@dataclass(kw_only=True)
class TrainConfig:
    """The replacement model and its one-epoch KL training.

    ``extras`` gives every selected extra program a vector of its own, next to
    its latent's. ``lr`` multiplies each tensor's RMS at the start of training.
    ``init_windows`` training windows feed the least-squares initialisation.
    ``dev_evals`` is how many times during the epoch the dev fold is measured,
    at equal intervals and once more before training; zero means never.
    ``tune_layers`` also trains a copy of the blocks after the replaced layer,
    and ``tune_head`` the final norm and unembedding of that copy.
    """

    readout: Readout
    hidden: int
    extras: bool
    seed: int
    batch_size: int
    lr: float
    init_windows: int
    dev_evals: int
    tune_layers: bool
    tune_head: bool


@dataclass(kw_only=True)
class Config:
    """A whole run: every stage reads its settings and its files from here."""

    run: Path
    model: ModelConfig
    data: DataConfig
    explain: ExplainConfig
    sandbox: SandboxConfig
    llm: LLMConfig
    swarm: SwarmConfig
    train: TrainConfig

    @classmethod
    def read(cls, path: str | Path) -> Config:
        """Load a TOML file; paths in it are relative to the file itself."""
        return read(cls, path)


def read[T](cls: type[T], path: str | Path) -> T:
    """Load a config dataclass from a TOML file; paths are relative to the file."""
    source: Path = Path(path).resolve()
    with open(source, "rb") as stream:
        table: dict[str, Any] = tomllib.load(stream)
    return build(cls, table, source.parent)


def build[T](cls: type[T], table: dict[str, Any], base: Path) -> T:
    """Construct a config dataclass from a TOML table.

    A missing or misspelled key is a ``TypeError`` from the dataclass itself,
    because no field has a default to fall back on. A value outside a field's
    ``Literal`` choices is a ``ValueError``. Tables nest: a field typed as a
    dataclass, or as a dictionary of dataclasses, is built from its sub-tables.
    """
    hints: dict[str, Any] = get_type_hints(cls)
    values: dict[str, Any] = {}
    key: str
    value: Any
    for key, value in table.items():
        hint: Any = hints.get(key)
        if is_dataclass(hint):
            values[key] = build(hint, value, base)
        elif get_origin(hint) is dict and is_dataclass(get_args(hint)[1]):
            values[key] = {
                name: build(get_args(hint)[1], table, base)
                for name, table in value.items()
            }
        elif hint is Path:
            values[key] = base / value
        elif get_origin(hint) is Literal:
            if value not in get_args(hint):
                raise ValueError(f"{key} = {value!r}: expected one of {get_args(hint)}")
            values[key] = value
        else:
            values[key] = value
    return cls(**values)
