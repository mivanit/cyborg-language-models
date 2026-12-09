"""The one TOML file of a paper run.

It reuses the core's sections for the model, the sandbox and the explanation
passes, and adds the paper's own: the Pile recipe, where the published files
are, how masks are built, how programs are chosen, and which replacement arms
to train. As in the core,
no field has a default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from cyborg_lm.core.config import (
    ExplainConfig,
    ModelConfig,
    Readout,
    SandboxConfig,
    TrainConfig,
    read,
)

# Plain aliases, not ``type`` statements, so the loader can check their values.
Firing: TypeAlias = Literal[
    "none", "program", "oracle", "random_tokens", "shuffled_extras"
]
"""What decides where an arm's vectors are written: nothing (the readout
alone), the programs' masks, or the SAE's own latents. The two controls:
``random_tokens`` gives each of the oracle's latents a random set of tokens to
fire on; ``shuffled_extras`` is ``program`` with every extra's firings moved to
random tokens."""

MaskSource: TypeAlias = Literal["none", "built", "original"]
"""Which masks a program arm reads: those built here, or the paper's own files."""


@dataclass(kw_only=True)
class Source:
    """Where one role's documents come from: the first ``documents`` of a shard."""

    shard: int
    documents: int | Literal["all"]

    @property
    def limit(self) -> int | None:
        """The document count as a slice bound; ``None`` for the whole shard."""
        return None if self.documents == "all" else self.documents


@dataclass(kw_only=True)
class Shards:
    """One source per role. The paper uses nine distinct shards."""

    census: Source
    fit: Source
    tune: Source
    val: Source
    test: Source
    dev: Source
    lm_test: Source
    val_xl: Source
    train: Source


@dataclass(kw_only=True)
class PileConfig:
    """The data recipe.

    ``raw`` holds downloaded shards as ``train/NN.jsonl.zst`` and ``tokens`` the
    token stores made from them. ``windows`` gives the number of windows per
    fold, plus ``val_xl`` and ``test_xl``. Training windows are taken in blocks
    of ``windows["train"]`` along one fixed order of the training shard;
    ``train_seed`` picks the block. ``workers`` processes tokenise.
    """

    repo: str
    raw: Path
    tokens: Path
    tokenizer: str
    workers: int
    context: int
    windows_per_document: int
    fold_seed: int
    train_seed: int
    min_test_documents: int
    windows: dict[str, int]
    shards: Shards


@dataclass(kw_only=True)
class PublishedConfig:
    """Where the paper's published files are.

    ``kind`` picks one of three places: the Hugging Face dataset ``repo`` at
    ``revision`` (``hub``), a ``url`` serving the dataset's layout (``url``), or
    a ``directory`` holding a copy (``local``). All are given; only the chosen
    one is read. ``program_set`` and ``run`` are paths inside
    the dataset: the program set to use, and the run record whose order of
    extras its columns follow. ``checkpoints`` maps a name to a run's path
    without extension. ``original_masks`` is the dataset's directory of the
    paper's own mask files, whose ``fresh`` split holds the training windows.
    """

    kind: Literal["hub", "url", "local"]
    repo: str
    revision: str
    url: str
    directory: Path
    program_set: str
    run: str
    checkpoints: dict[str, str]
    original_masks: str


@dataclass(kw_only=True)
class MasksConfig:
    """How a mask build is split up.

    ``block`` windows are taken at a time; a program that fails on a block
    fires nowhere on it. ``group`` programs make one task for the ``workers``
    processes: small enough that slow programs do not all land on one worker.
    """

    block: int
    workers: int
    group: int


@dataclass(kw_only=True)
class SelectConfig:
    """The numbers in the rule.

    Programs over ``cap`` bytes are not considered. A latent with fewer than
    ``rare_below`` firings on val-xl is judged on the explanation corpus's val
    fold. A list within ``near_tie`` wF1 of the best program, and at most
    ``size_slack`` bytes larger, replaces it.
    """

    cap: int
    rare_below: int
    near_tie: float
    size_slack: int


@dataclass(kw_only=True)
class AblationConfig:
    """Whose programs are measured, and on which windows.

    ``table`` and ``catalog`` are paths in the published dataset: the paper's
    own ablation record, which names each latent's explainer, and the catalog
    of candidate programs that has their sources. ``windows`` test documents
    give one window each, drawn with ``seed``; ``batch_size`` windows go
    through the model at a time.
    """

    table: str
    catalog: str
    windows: int
    seed: int
    batch_size: int


@dataclass(kw_only=True)
class Task:
    """One benchmark: its number of few-shot examples and of questions in its split."""

    shots: int
    documents: int


@dataclass(kw_only=True)
class BenchmarkConfig:
    """Which benchmarks to run, on how many questions.

    ``questions`` are drawn from each task's split with ``seed``, which also
    seeds the harness; zero means every question. ``batch_size`` prompts are
    scored at a time. A replacement that fires on programs has them run on
    ``block`` prompts per process; a program that fails on a block fires
    nowhere on it.
    """

    tasks: dict[str, Task]
    questions: int
    seed: int
    batch_size: int
    block: int


@dataclass(kw_only=True)
class ArmTarget:
    """What the paper's run of an arm measured: dev KL at the start, and final dev and test KL."""

    start_dev_kl: float
    dev_kl: float
    test_kl: float


@dataclass(kw_only=True)
class CheckpointTarget:
    """What the paper measured for one of its checkpoints: final dev and test KL."""

    dev_kl: float
    test_kl: float


@dataclass(kw_only=True)
class Expected:
    """The paper's own values, for the report to set ours beside.

    ``ablation`` holds the cross-entropy of each decoder-ablation row the
    paper's table can be compared on, by row name. ``benchmarks`` holds each
    published checkpoint's normalized accuracy on every question of each
    task, by checkpoint and then task.
    """

    census_fp: str
    fit_fp: str
    eval_fp: str
    token_hashes: dict[str, str]
    arms: dict[str, ArmTarget]
    checkpoints: dict[str, CheckpointTarget]
    ablation: dict[str, float]
    benchmarks: dict[str, dict[str, float]]


@dataclass(kw_only=True)
class Arm:
    """One replacement to train: what fires, with or without extras, and the readout.

    The controls draw their random choices from each run's seed.
    """

    firing: Firing
    masks: MaskSource
    extras: bool
    readout: Readout


@dataclass(kw_only=True)
class Training:
    """Settings shared by every arm; each learning rate and seed is one run."""

    hidden: int
    batch_size: int
    init_windows: int
    dev_evals: int
    lrs: list[float]
    seeds: list[int]

    def settings(self, arm: Arm, lr: float, seed: int) -> TrainConfig:
        """The core's training settings for one run of one arm."""
        return TrainConfig(
            readout=arm.readout,
            hidden=self.hidden,
            extras=arm.extras,
            seed=seed,
            batch_size=self.batch_size,
            lr=lr,
            init_windows=self.init_windows,
            dev_evals=self.dev_evals,
            tune_layers=False,
            tune_head=False,
        )


@dataclass(kw_only=True)
class VerifyConfig:
    """Which GPUs ``verify.sh`` uses; no command reads this.

    Both are numbers as ``nvidia-smi`` lists them. ``train_gpu`` runs
    ``collect``, four checkpoint evaluations and all training; an arm at batch
    size 32 peaks near 25 GB. ``side_gpu`` runs two checkpoint evaluations and
    the ablation (18 GB) at the same time; when it is the same GPU, they run
    first and the training after them.
    """

    train_gpu: int
    side_gpu: int


@dataclass(kw_only=True)
class Sampling:
    """How one continuation is drawn.

    At most ``new_tokens`` tokens follow the prompt. A ``temperature`` of zero
    takes the likeliest token each time; above zero, tokens are drawn at that
    temperature from the ``top_k`` likeliest (all of them when ``top_k`` is
    zero), and of those from the fewest whose probabilities add up to
    ``top_p`` (all of them when ``top_p`` is 1). ``dry`` is the strength of
    the DRY penalty on a token that would extend a stretch of text already
    seen (zero turns it off). ``seed`` fixes the draws.
    """

    new_tokens: int
    temperature: float
    top_k: int
    top_p: float
    dry: float
    seed: int


@dataclass(kw_only=True)
class ChatConfig:
    """Talking to a published checkpoint beside the untouched model (``chat``, ``chat_serve``).

    ``host`` and ``port`` are where the page is served. ``workers`` sandbox
    processes stay up for the session, each holding a share of the programs;
    together they get ``timeout`` seconds to define them, and again to answer
    each call. ``max_tokens`` is the longest sequence allowed: BOS, the prompt
    and the continuation. The page links the untouched model's name to
    ``model_page``, and with a ``site`` (the paper's website viewer; empty for
    none) the replaced model's name to its model page there (a checkpoint gets the
    link when ``site_runs``, run id by checkpoint name, lists it) and each latent
    to its page. The rest are the fields of
    ``Sampling``: the terminal session uses them as they are, and the page
    starts from them.
    """

    host: str
    port: int
    workers: int
    timeout: float
    max_tokens: int
    model_page: str
    site: str
    site_runs: dict[str, str]
    new_tokens: int
    temperature: float
    top_k: int
    top_p: float
    dry: float
    seed: int

    @property
    def sampling(self) -> Sampling:
        """The configured sampling settings."""
        return Sampling(
            new_tokens=self.new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            dry=self.dry,
            seed=self.seed,
        )


@dataclass(kw_only=True)
class PaperConfig:
    """A whole paper run: every command reads its settings and its files from here."""

    run: Path
    verify: VerifyConfig
    model: ModelConfig
    sandbox: SandboxConfig
    explain: ExplainConfig
    pile: PileConfig
    published: PublishedConfig
    masks: MasksConfig
    select: SelectConfig
    ablation: AblationConfig
    benchmarks: BenchmarkConfig
    chat: ChatConfig
    train: Training
    arms: dict[str, Arm]
    expected: Expected

    @classmethod
    def read(cls, path: str | Path) -> PaperConfig:
        """Load a TOML file; paths in it are relative to the file itself."""
        return read(cls, path)
