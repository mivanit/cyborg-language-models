"""The commands of a paper run, in the order they are run.

Each reads what earlier ones left in the run directory and writes its own.

    fetch       raw Pile shards, into [pile] raw
    tokenize    token stores, into [pile] tokens
    prepare     explain/, val_xl/, test_xl/, train/ corpus.zanj; data.json
    collect     explain/acts.zanj
    import      programs.jsonl               the published set, members then extras
    masks       masks/blocks/<n>.zanj        firings on the train corpus, block by block
    compare     masks/agreement.json         those blocks against the paper's own masks
    train       arms/<arm>/<lr>-<seed>/      trained.zanj, dev.zanj, lm_test.zanj
    evaluate    checkpoints/<name>/          a published checkpoint on dev and lm_test
    benchmark   benchmarks/<name>/           a published checkpoint on the three benchmarks
    ablate      ablation/result.zanj         programs in place of latents, nothing trained
    report      report.md                    everything measured, beside the paper's values

To choose programs afresh instead of importing the published set, write
candidates under ``explain/`` with the core's own stages, then:

    collect_xl    val_xl/, test_xl/ acts.zanj
    select        candidates.jsonl, programs.jsonl   in place of ``import``
    explanations  explanations.md                    the chosen programs scored on test_xl

To read what a published checkpoint writes beside the untouched model
(both write nothing to the run directory):

    chat          a terminal session: each prompt is continued by both
    chat_serve    the same as a web page
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from jaxtyping import Float, Int
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from cyborg_lm.clm.chat import Chat, converse, rollout, serve, typed_prompts
from cyborg_lm.clm.config import (
    Arm,
    ArmTarget,
    CheckpointTarget,
    MaskSource,
    PaperConfig,
    Sampling,
    Source,
)
from cyborg_lm.clm.hub import Hub
from cyborg_lm.clm.pile import (
    PileData,
    fetch,
    prepare,
    raw_path,
    sources,
    store_path,
    tokenize,
)
from cyborg_lm.clm.programs.published import (
    PublishedPrograms,
    read_ablation_programs,
    read_programs,
)
from cyborg_lm.clm.programs.selection import (
    Judged,
    choose,
    normalized_size,
    score_masks,
)
from cyborg_lm.clm.replacement.ablation import (
    ROWS,
    AblationResult,
    ablation_rows,
    evaluate_ablation,
)
from cyborg_lm.clm.replacement.benchmarks import (
    BenchmarkResult,
    Prompt,
    prompt_corpus,
    prompt_firings,
    real_tokens_only,
    replaced_logits,
    run_benchmarks,
)
from cyborg_lm.clm.replacement.checkpoints import PublishedCheckpoint, convert
from cyborg_lm.clm.replacement.experiments import (
    ArmResult,
    Columns,
    columns,
    oracle,
    run_arm,
    silent,
)
from cyborg_lm.clm.replacement.live import LivePrograms, live_programs
from cyborg_lm.clm.replacement.masks import (
    Agreement,
    OriginalMasks,
    build,
    build_blocks,
    compare,
    n_blocks,
    read_original_masks,
    window_slice,
)
from cyborg_lm.clm.results import (
    ExplanationReport,
    LanguageReport,
    choose_lr,
    explanation_report,
    language_report,
)
from cyborg_lm.core.collect import Acts, collect, on_values
from cyborg_lm.core.config import FoldName, TrainConfig
from cyborg_lm.core.data import Corpus, Rows, token_strings
from cyborg_lm.core.model import Bundle, Residual, Tokens, load
from cyborg_lm.core.programs.program import (
    Program,
    read_programs as read_saved_programs,
    save_programs,
)
from cyborg_lm.core.programs.sandbox import Sandbox
from cyborg_lm.core.programs.score import Metrics
from cyborg_lm.core.programs.selection import unique_extras
from cyborg_lm.core.progress import bar, header, kv, log, step, warn
from cyborg_lm.core.replacement.evaluate import Evaluation, evaluate
from cyborg_lm.core.replacement.masks import Fired, Firings, Masks, program_firings
from cyborg_lm.core.replacement.model import Replacement
from cyborg_lm.core.stages import written_programs


def open_hub(config: PaperConfig) -> Hub:
    """The published dataset, wherever the config says it is."""
    opened: dict[str, Callable[[], Hub]] = {
        "hub": lambda: Hub(
            repo=config.published.repo, revision=config.published.revision
        ),
        "url": lambda: Hub.url(config.published.url),
        "local": lambda: Hub.local(config.published.directory),
    }
    return opened[config.published.kind]()


def original_mask_files(config: PaperConfig) -> Callable[[str], bytes]:
    """A reader of the paper's own mask directory in the dataset: file name to bytes."""
    hub: Hub = open_hub(config)
    return lambda name: hub.read(f"{config.published.original_masks}/{name}")


def fetch_command(config: PaperConfig) -> None:
    """Download every shard prefix the recipe reads."""
    role: str
    source: Source
    for role, source in sources(config.pile).items():
        log(f"{role}: {kv(shard=f'{source.shard:02d}', documents=source.limit)}")
        if raw_path(config.pile, source).is_file():
            log(f"already downloaded: {raw_path(config.pile, source)}")
        print(fetch(config.pile, source), flush=True)


def load_tokenizer(config: PaperConfig) -> PreTrainedTokenizerBase:
    """The tokenizer the recipe names."""
    with step(f"loading tokenizer {config.pile.tokenizer}", spin=True):
        return AutoTokenizer.from_pretrained(config.pile.tokenizer)


def tokenize_command(config: PaperConfig) -> None:
    """Write the token store of every source that does not have one yet."""
    tokenizer: PreTrainedTokenizerBase = load_tokenizer(config)
    role: str
    source: Source
    for role, source in sources(config.pile).items():
        if store_path(config.pile, source).exists():
            log(f"{role}: token store already there")
        else:
            log(
                f"{role}: {kv(shard=f'{source.shard:02d}', workers=config.pile.workers)}"
            )
            tokenize(config.pile, source, tokenizer)
        print(f"{role}: {store_path(config.pile, source)}", flush=True)


def prepare_command(config: PaperConfig) -> None:
    """Sample the four corpora and print what identifies them."""
    tokenizer: PreTrainedTokenizerBase = load_tokenizer(config)
    corpora: dict[str, Corpus]
    data: PileData
    with step("sampling windows from the token stores"):
        corpora, data = prepare(config.pile, tokenizer)
    log(kv(**data.windows))
    name: str
    corpus: Corpus
    for name, corpus in corpora.items():
        corpus.save(config.run / name / "corpus.zanj")
        log(
            f"wrote {config.run / name / 'corpus.zanj'}: {len(corpus.tokens):,} windows"
        )
    data.save(config.run / "data.json")
    log(f"wrote {config.run / 'data.json'}")
    expected: dict[str, tuple[str, str]] = {
        "census fingerprint": (data.census_fp, config.expected.census_fp),
        "fit fingerprint": (data.fit_fp, config.expected.fit_fp),
        "eval fingerprint": (data.eval_fp, config.expected.eval_fp),
    } | {
        f"{key} tokens": (data.token_hashes.get(key, "")[:16], value[:16])
        for key, value in config.expected.token_hashes.items()
    }
    differing: list[str] = [
        check for check, (ours, paper) in expected.items() if ours != paper
    ]
    if differing:
        warn(f"not the paper's windows: {', '.join(differing)} differ")
    else:
        log("fingerprints and token hashes match the paper's", "green")
    print(json.dumps(data.serialize(), indent=2))


def collect_command(config: PaperConfig) -> None:
    """Record every latent's activations on the explanation corpus.

    The on-values that follow from them (each latent's mean activation where
    it fires, on fit and tune) are compared with the paper's own, which sit
    beside its masks, and the comparison is kept for the report.
    """
    corpus: Corpus = Corpus.read(config.run / "explain" / "corpus.zanj")
    bundle: Bundle = load(config.model)
    log(
        f"collecting on the explain corpus: "
        f"{kv(windows=len(corpus.tokens), batch=config.explain.collect_batch_size)}"
    )
    acts: Acts = collect(bundle, corpus, config.explain.collect_batch_size)
    acts.save(config.run / "explain" / "acts.zanj")
    log(
        f"wrote {config.run / 'explain' / 'acts.zanj'}: "
        f"{len(acts.values):,} nonzero activations"
    )
    means: Float[np.ndarray, " latents"] = on_values(acts, corpus)[0]
    paper: Float[np.ndarray, " latents"]
    with step("reading the paper's on-values", spin=True):
        paper = np.load(io.BytesIO(original_mask_files(config)("on_value.npy")))
    found: dict[str, float] = {
        "latents": len(means),
        "latents firing on fit and tune, ours": int((means > 0).sum()),
        "latents firing on fit and tune, the paper's": int((paper > 0).sum()),
        "largest absolute difference": float(np.abs(means - paper).max()),
        "largest relative difference": float(
            (np.abs(means - paper) / np.maximum(paper, 1e-12))[paper > 0].max()
        ),
    }
    (config.run / "explain" / "on_values.json").write_text(json.dumps(found, indent=2))
    print(json.dumps(found, indent=2))


def import_command(config: PaperConfig) -> None:
    """Read the published program set in the order of the configured run."""
    log(f"reading program set {config.published.program_set}")
    programs: PublishedPrograms = read_programs(
        open_hub(config), config.published.program_set, config.published.run
    )
    save_programs(programs.columns, config.run / "programs.jsonl")
    log(f"wrote {config.run / 'programs.jsonl'}")
    print(f"{len(programs.members)} members, {len(programs.extras)} extras")


def collect_xl_command(config: PaperConfig) -> None:
    """Record activations on val_xl and test_xl.

    Their strength bins use the scales measured on the explain corpus's census
    fold, so a score on these corpora means what it means on that one.
    """
    bundle: Bundle = load(config.model)
    census: Acts = Acts.read(config.run / "explain" / "acts.zanj")
    name: str
    for name in ("val_xl", "test_xl"):
        corpus: Corpus = Corpus.read(config.run / name / "corpus.zanj")
        log(f"collecting on {name}: {kv(windows=len(corpus.tokens))}")
        collect(bundle, corpus, config.explain.collect_batch_size, census).save(
            config.run / name / "acts.zanj"
        )
        log(f"wrote {config.run / name / 'acts.zanj'}")


def masks_on(
    config: PaperConfig,
    programs: list[Program],
    corpus: Corpus,
    rows: Rows,
    cache: Path,
) -> Masks:
    """Run programs on chosen windows of a corpus, through the mask builder.

    The builder spreads the programs over processes and keeps finished blocks
    in ``cache``. Window ``i`` of the masks is ``rows[i]`` of the corpus.
    """
    windows: Corpus = Corpus(
        tokens=corpus.tokens[rows],
        folds=corpus.folds[rows],
        docs=corpus.docs[rows],
        vocab=corpus.vocab,
    )
    return build(programs, windows, Sandbox(config.sandbox), config.masks, cache)


def scored_on(
    config: PaperConfig,
    candidates: list[Program],
    name: str,
    fold: FoldName,
    cache: Path,
) -> tuple[list[Metrics], Int[np.ndarray, " programs"]]:
    """Score every candidate on one fold of one corpus of the run.

    Returned with the scores: on how many blocks each candidate failed.
    """
    corpus: Corpus = Corpus.read(config.run / name / "corpus.zanj")
    rows: Rows = corpus.rows(fold)
    log(
        f"scoring on {name}, fold {fold}: "
        f"{kv(programs=len(candidates), windows=len(rows))}"
    )
    masks: Masks = masks_on(config, candidates, corpus, rows, cache / name)
    acts: Acts = Acts.read(config.run / name / "acts.zanj")
    return score_masks(candidates, masks, acts, rows), masks.crashed


def program_key(programs: list[Program]) -> str:
    """A name for a list of programs, so that work cached for one is not read for another."""
    listed: str = json.dumps([program.serialize() for program in programs])
    return hashlib.sha256(listed.encode()).hexdigest()


def select_command(config: PaperConfig) -> None:
    """Choose each latent's program, and the extras, from fresh candidates.

    The candidates are what the core's ``lists``, ``llm`` and ``serve`` stages
    wrote under ``explain/`` (run them with a core config whose run directory
    is that folder). Each is scored on the explain corpus's val fold and on
    val_xl; one that fails on any block of either is dropped, as the paper
    dropped programs that faulted. ``candidates.jsonl`` keeps every candidate
    with both scores, and ``programs.jsonl`` the choice: the file ``import``
    writes for a published set.
    """
    candidates: list[Program] = written_programs(config.run / "explain")
    log(f"{len(candidates):,} candidates under {config.run / 'explain'}")
    cache: Path = config.run / "select" / program_key(candidates)
    on_explain: list[Metrics]
    on_xl: list[Metrics]
    failed: Int[np.ndarray, " programs"]
    failed_xl: Int[np.ndarray, " programs"]
    on_explain, failed = scored_on(config, candidates, "explain", "val", cache)
    on_xl, failed_xl = scored_on(config, candidates, "val_xl", "val", cache)
    judged: dict[int, list[Judged]] = {}
    extras: list[Program] = []
    index: int
    program: Program
    for index, program in enumerate(candidates):
        program.f1 |= {"val": on_explain[index].f1, "val_xl": on_xl[index].f1}
        program.wf1 |= {"val": on_explain[index].wf1, "val_xl": on_xl[index].wf1}
        if failed[index] + failed_xl[index]:
            continue
        if program.extra:
            extras.append(program)
            continue
        rare: bool = on_xl[index].positive < config.select.rare_below
        score: float = program.wf1["val" if rare else "val_xl"]
        judged.setdefault(program.latent, []).append(
            Judged(program, score, normalized_size(program))
        )
    save_programs(candidates, config.run / "candidates.jsonl")
    chosen: list[Program | None] = [
        choose(judged[latent], config.select) for latent in sorted(judged)
    ]
    members: list[Program] = [program for program in chosen if program is not None]
    kept: list[Program] = unique_extras(extras, members)
    save_programs(members + kept, config.run / "programs.jsonl")
    dropped: int = int(((failed + failed_xl) > 0).sum())
    if dropped:
        warn(f"{dropped:,} candidates failed on some block and were dropped")
    log(f"wrote {config.run / 'candidates.jsonl'} and {config.run / 'programs.jsonl'}")
    print(
        f"{len(candidates)} candidates, {int(((failed + failed_xl) > 0).sum())} "
        f"dropped for failing; {len(members)} members, {len(kept)} extras"
    )


def explanations_command(config: PaperConfig) -> None:
    """Score each latent's chosen program on test_xl and tabulate the shares above each cut.

    Writes ``explanations.json`` and ``explanations.md``. Latents count if they
    fire on at least ``[explain] min_firing_rate`` of census tokens.
    """
    programs: list[Program] = [
        program
        for program in read_saved_programs(config.run / "programs.jsonl")
        if not program.extra
    ]
    cache: Path = config.run / "explanations" / program_key(programs)
    found: list[Metrics] = scored_on(config, programs, "test_xl", "test", cache)[0]
    program: Program
    metrics: Metrics
    for program, metrics in zip(programs, found):
        program.wf1["test_xl"] = metrics.wf1
    census: Acts = Acts.read(config.run / "explain" / "acts.zanj")
    report: ExplanationReport = explanation_report(
        programs,
        "test_xl",
        census.census_active / census.census_positions,
        config.explain.min_firing_rate,
    )
    report.save(config.run / "explanations.json")
    (config.run / "explanations.md").write_text(report.markdown())
    log(f"wrote {config.run / 'explanations.md'}")
    print(report.markdown())


def ablate_command(config: PaperConfig) -> None:
    """Measure the decoder-ablation rows on test windows of the explain corpus.

    The members are the latents of the paper's ablation, each with the program
    the paper gave it (``[ablation] table`` and ``catalog``); the programs are
    run on the sampled windows only. Writes ``ablation/result.zanj``.
    """
    bundle: Bundle = load(config.model)
    corpus: Corpus = Corpus.read(config.run / "explain" / "corpus.zanj")
    means: Float[np.ndarray, " latents"]
    rates: Float[np.ndarray, " latents"]
    means, rates = on_values(Acts.read(config.run / "explain" / "acts.zanj"), corpus)
    log(f"reading the ablation's programs from {config.ablation.table}")
    programs: list[Program] = read_ablation_programs(
        open_hub(config), config.ablation.table, config.ablation.catalog
    )
    rows: Rows = ablation_rows(corpus, config.ablation)
    log(f"running the programs on the ablation's windows: {kv(windows=len(rows))}")
    cache: Path = config.run / "ablation" / "masks" / program_key(programs)
    every: Firings = masks_on(config, programs, corpus, rows, cache).firings(
        bundle.device
    )

    def firings(asked: Rows, tokens: Tokens, residual: Residual) -> Fired:
        """Find each asked window among the sampled ones, which the masks cover."""
        return every(np.searchsorted(rows, asked), tokens, residual)

    log(f"measuring {len(ROWS)} rows: {', '.join(ROWS)}")
    result: AblationResult = evaluate_ablation(
        bundle,
        corpus,
        [program.latent for program in programs],
        means,
        rates,
        firings,
        config.ablation,
    )
    result.save(config.run / "ablation" / "result.zanj")
    log(f"wrote {config.run / 'ablation' / 'result.zanj'}")
    print({name: round(float(getattr(result, name).mean()), 4) for name in ROWS})


def masks_command(config: PaperConfig, blocks: list[int]) -> None:
    """Run the programs on blocks of the train corpus; no blocks named means all."""
    corpus: Corpus = Corpus.read(config.run / "train" / "corpus.zanj")
    programs: list[Program] = read_saved_programs(config.run / "programs.jsonl")
    chosen: list[int] = blocks or list(range(n_blocks(corpus, config.masks)))
    log(
        f"building blocks {', '.join(map(str, chosen))} of the train corpus: "
        f"{kv(programs=len(programs), workers=config.masks.workers)}"
    )
    build_blocks(
        programs,
        corpus,
        Sandbox(config.sandbox),
        config.masks,
        config.run / "masks" / "blocks",
        chosen,
    )


def built_masks(config: PaperConfig, corpus: Corpus) -> Masks:
    """The masks built here for the whole train corpus."""
    return Masks.join(
        [
            Masks.read(config.run / "masks" / "blocks" / f"{block}.zanj")
            for block in bar(
                range(n_blocks(corpus, config.masks)), desc="read masks", unit="block"
            )
        ]
    )


def original_masks(config: PaperConfig, corpus: Corpus) -> Masks:
    """The paper's own masks, laid out over our train corpus.

    The original keeps training, dev and test windows in three files; our
    corpus holds them in that order. Before they are joined, each file's token
    hash is checked against ours, and its columns against the imported
    programs, so a mask can never be read against the wrong windows or programs.
    """
    data: PileData = PileData.read(config.run / "data.json")
    programs: list[Program] = read_saved_programs(config.run / "programs.jsonl")
    extras: list[Program] = [program for program in programs if program.extra]
    read: Callable[[str], bytes] = original_mask_files(config)
    parts: list[Masks] = []
    split: str
    fold: str
    for split, fold in (("fresh", "train"), ("val", "dev"), ("test", "lm_test")):
        original: OriginalMasks
        with step(f"reading the paper's {split} masks", spin=True):
            original = read_original_masks(read, split)
        assert original.tokens_sha256 == data.token_hashes[fold], (
            f"the original {split} masks were built on different {fold} windows"
        )
        assert original.latents == [p.latent for p in programs if not p.extra]
        assert original.extra_parents == [extra.latent for extra in extras]
        assert original.extra_shas == [
            hashlib.sha256(extra.source.encode()).hexdigest() for extra in extras
        ]
        parts.append(original.masks)
    joined: Masks = Masks.join(parts)
    assert len(joined.ptr) == len(corpus.tokens) * joined.context + 1
    return joined


def compare_command(config: PaperConfig) -> None:
    """Compare every block built so far with the paper's masks on the same windows.

    ``masks/agreement.json`` has the counts per block. ``masks/differences.json``
    names every program that fires differently on a block, or failed on it.
    """
    corpus: Corpus = Corpus.read(config.run / "train" / "corpus.zanj")
    programs: list[Program] = read_saved_programs(config.run / "programs.jsonl")
    theirs: Masks = original_masks(config, corpus)
    found: dict[str, dict[str, int]] = {}
    differences: list[dict[str, Any]] = []
    path: Path
    for path in sorted((config.run / "masks" / "blocks").glob("*.zanj")):
        block: int = int(path.stem)
        ours: Masks = Masks.read(path)
        start: int = block * config.masks.block
        windows: int = (len(ours.ptr) - 1) // ours.context
        agreement: Agreement = compare(
            ours, window_slice(theirs, start, start + windows)
        )
        found[path.stem] = {
            "windows": windows,
            "firings in both": int(agreement.both.sum()),
            "only ours": int(agreement.only_first.sum()),
            "only the paper's": int(agreement.only_second.sum()),
            "columns that differ": len(agreement.differing),
            "program-blocks that failed here": int(ours.crashed.sum()),
        }
        log(
            f"block {block}: "
            f"{kv(windows=windows, differing=len(agreement.differing), failed=int(ours.crashed.sum()))}"
        )
        if len(agreement.differing):
            warn(
                f"block {block}: {len(agreement.differing):,} columns fire differently"
            )
        column: int
        for column in np.flatnonzero(
            agreement.only_first + agreement.only_second + ours.crashed
        ).tolist():
            program: Program = programs[column]
            differences.append(
                {
                    "block": block,
                    "column": column,
                    "latent": program.latent,
                    "extra": program.extra,
                    "family": program.family,
                    "sha256": hashlib.sha256(program.source.encode()).hexdigest(),
                    "firings in both": int(agreement.both[column]),
                    "only ours": int(agreement.only_first[column]),
                    "only the paper's": int(agreement.only_second[column]),
                    "failed here": bool(ours.crashed[column]),
                }
            )
    (config.run / "masks" / "agreement.json").write_text(json.dumps(found, indent=2))
    (config.run / "masks" / "differences.json").write_text(
        json.dumps(differences, indent=1)
    )
    log(f"wrote {config.run / 'masks' / 'agreement.json'} and differences.json")
    print(json.dumps(found, indent=2))


def arm_masks(config: PaperConfig, source: MaskSource, corpus: Corpus) -> Masks | None:
    """The masks an arm asked for, if any."""
    readers: dict[str, Callable[[], Masks | None]] = {
        "none": lambda: None,
        "built": lambda: built_masks(config, corpus),
        "original": lambda: original_masks(config, corpus),
    }
    return readers[source]()


def train_command(config: PaperConfig, name: str) -> None:
    """Train one arm at every configured learning rate and seed not yet done."""
    arm: Arm = config.arms[name]
    bundle: Bundle = load(config.model)
    corpus: Corpus = Corpus.read(config.run / "train" / "corpus.zanj")
    explain: Corpus = Corpus.read(config.run / "explain" / "corpus.zanj")
    means: Float[np.ndarray, " latents"]
    rates: Float[np.ndarray, " latents"]
    means, rates = on_values(Acts.read(config.run / "explain" / "acts.zanj"), explain)
    masks: Masks | None = arm_masks(config, arm.masks, corpus)
    # The masks' columns are the saved programs: an arm that reads masks needs both.
    programs: list[Program] = (
        read_saved_programs(config.run / "programs.jsonl") if masks is not None else []
    )
    lr: float
    seed: int
    for lr in config.train.lrs:
        for seed in config.train.seeds:
            out: Path = config.run / "arms" / name / f"{lr}-{seed}"
            if (out / "lm_test.zanj").exists():
                log(f"arm {name}, lr {lr}, seed {seed}: already trained")
                continue
            chosen: Columns = columns(
                arm, bundle, programs, masks, rates, corpus, config.masks.block, seed
            )
            settings: TrainConfig = config.train.settings(arm, lr, seed)
            windows: int = len(corpus.rows("train"))
            log(
                f"training arm {name}, lr {lr}, seed {seed}: "
                + kv(
                    windows=windows,
                    steps=windows // settings.batch_size,
                    members=len(chosen.members),
                    extras=len(chosen.extra_parents),
                    readout=settings.readout,
                ),
                "magenta",
            )
            result: ArmResult = run_arm(bundle, corpus, chosen, settings, means, rates)
            curve: dict[str, list[int] | list[float]] = {
                "dev_steps": result.trained.dev_steps,
                "dev_kl": result.trained.dev_kl,
                "dev_ce": result.trained.dev_ce,
            }
            result.trained.save(out / "trained.zanj")
            (out / "curve.json").write_text(json.dumps(curve, indent=2))
            result.dev.save(out / "dev.zanj")
            result.lm_test.save(out / "lm_test.zanj")
            log(f"wrote {out}: trained.zanj, curve.json, dev.zanj, lm_test.zanj")
            print(
                f"{name} lr={lr} seed={seed}: dev KL {result.dev.kl.mean():.6f}, "
                f"test KL {result.lm_test.kl.mean():.6f}; dev KL during training "
                f"{[round(kl, 4) for kl in curve['dev_kl']]}",
                flush=True,
            )


def read_checkpoint(
    config: PaperConfig, name: str, bundle: Bundle, programs: list[Program]
) -> PublishedCheckpoint:
    """Load one published checkpoint as a replacement on the model's device.

    A checkpoint trained with extras gets their parents from ``programs``, the
    imported set, whose extras are in the order its vectors are stored in.
    """
    hub: Hub = open_hub(config)
    path: str = config.published.checkpoints[name]
    run: dict[str, Any]
    state: dict[str, torch.Tensor]
    with step(f"reading checkpoint {name}", spin=True):
        run = hub.json(path + ".json")
        state = torch.load(
            io.BytesIO(hub.read(path + ".pt")), map_location="cpu", weights_only=True
        )
    parents: list[int] = (
        [program.latent for program in programs if program.extra]
        if run.get("extra_rules")
        else []
    )
    checkpoint: PublishedCheckpoint = convert(state, run, bundle.sae.cfg.d_sae, parents)
    checkpoint.replacement.to(bundle.device)
    return checkpoint


def benchmark_command(config: PaperConfig, name: str, tasks: list[str]) -> None:
    """Run benchmarks through one published checkpoint; no tasks named means all.

    A checkpoint that fires on programs has every one of them run on every
    prompt of a task before the task is scored. That goes through the mask
    builder, ``[benchmarks] block`` prompts to a process, and finished blocks
    are kept under ``benchmarks/masks/``, so the checkpoints that share the
    programs share the work. Starting every program costs a few minutes per
    block whatever its size, so small blocks are slow; the time limit of
    ``[sandbox] timeout`` is per program per block, so very large ones lose
    programs.
    """
    bundle: Bundle = load(config.model)
    tokenizer: PreTrainedTokenizerBase = load_tokenizer(config)
    programs: list[Program] = read_saved_programs(config.run / "programs.jsonl")
    checkpoint: PublishedCheckpoint = read_checkpoint(config, name, bundle, programs)
    replacement: Replacement = checkpoint.replacement
    members: list[int] = replacement.members.tolist()
    block: int = config.benchmarks.block
    log(f"checkpoint {name} fires on {checkpoint.source}: {kv(members=len(members))}")

    def programs_on(prompts: list[Prompt]) -> Firings:
        """Run the checkpoint's programs (members, then extras) on these prompts."""
        assert members == [p.latent for p in programs if not p.extra]
        log(f"running the programs on {len(prompts):,} prompts")
        corpus: Corpus = prompt_corpus(prompts, token_strings(tokenizer))
        key: str = hashlib.sha256(corpus.tokens.tobytes()).hexdigest()
        masks: Masks = build(
            programs,
            corpus,
            real_tokens_only(
                Sandbox(dataclasses.replace(config.sandbox, windows_per_process=block))
            ),
            dataclasses.replace(config.masks, block=block),
            # the block size is in the name: blocks of another size are not these
            config.run / "benchmarks" / "masks" / f"{key}-{block}",
        )
        print(f"{int(masks.crashed.sum())} program-blocks failed and fire nowhere")
        return prompt_firings(masks, len(members) + len(replacement.V), bundle.device)

    sources: dict[str, Callable[[list[Prompt]], Firings]] = {
        "none": lambda prompts: silent,
        "oracle": lambda prompts: oracle(bundle.sae, members),
        "program": programs_on,
    }
    run_benchmarks(
        lambda prompts: replaced_logits(
            bundle, replacement, sources[checkpoint.source](prompts)
        ),
        tokenizer,
        bundle.model.cfg.n_ctx,
        bundle.device,
        config.benchmarks,
        tasks or list(config.benchmarks.tasks),
        config.run / "benchmarks" / name,
    )


def open_chat(config: PaperConfig, name: str) -> Chat:
    """Load the model and one published checkpoint, and get its programs running.

    A checkpoint that fires on programs has each of them defined in one of
    ``[chat] workers`` sandbox processes, which stay up until the chat is
    closed. Any other checkpoint runs no programs, and starts no process.
    """
    bundle: Bundle = load(config.model)
    tokenizer: PreTrainedTokenizerBase = load_tokenizer(config)
    programs: list[Program] = read_saved_programs(config.run / "programs.jsonl")
    checkpoint: PublishedCheckpoint = read_checkpoint(config, name, bundle, programs)
    replacement: Replacement = checkpoint.replacement
    members: list[int] = replacement.members.tolist()
    used: list[Program] = []
    if checkpoint.source == "program":
        assert members == [p.latent for p in programs if not p.extra]
        used = programs[: len(members) + len(replacement.V)]
    live: LivePrograms
    with step(f"starting {len(used):,} programs", spin=True):
        live = live_programs(used, config.sandbox, config.chat)
    return Chat(
        name=name,
        bundle=bundle,
        tokenizer=tokenizer,
        vocab=token_strings(tokenizer),
        replacement=replacement,
        firing=checkpoint.source,
        fire=live.fire,
        latents=[program.latent for program in used],
        close=live.close,
        config=config.chat,
    )


def chat_command(config: PaperConfig, name: str) -> None:
    """Continue prompts typed at the terminal with the model and one published checkpoint."""
    chat: Chat = open_chat(config, name)
    try:
        converse(chat, typed_prompts(), print)
    finally:
        chat.close()


def chat_serve_command(config: PaperConfig, name: str) -> None:
    """Serve the page that does the same, at ``[chat] host`` and ``port``."""
    chat: Chat = open_chat(config, name)
    try:
        serve(chat)
    finally:
        chat.close()


def rollout_plan(path: Path) -> tuple[list[str], list[tuple[str, Sampling]]]:
    """The prompts of a rollouts TOML file, and every (setting name, sampling) to run each with.

    The file has ``new_tokens``, a list of ``seeds``, a list of ``prompts`` and
    a table ``[settings.<name>]`` of ``temperature``, ``top_k``, ``top_p`` and
    ``dry`` per setting. A setting at temperature zero runs once, with the
    first seed: there the seed changes nothing.
    """
    with open(path, "rb") as stream:
        table: dict[str, Any] = tomllib.load(stream)
    runs: list[tuple[str, Sampling]] = []
    setting: str
    values: dict[str, Any]
    for setting, values in table["settings"].items():
        seeds: list[int] = (
            table["seeds"][:1] if values["temperature"] == 0 else table["seeds"]
        )
        runs += [
            (setting, Sampling(new_tokens=table["new_tokens"], seed=seed, **values))
            for seed in seeds
        ]
    return table["prompts"], runs


def rollouts_command(config: PaperConfig, plan: Path, names: list[str]) -> None:
    """Continue every prompt of ``plan`` with Gemma and each named published checkpoint.

    ``plan`` is read by ``rollout_plan``. Each checkpoint (all of
    ``[published.checkpoints]`` when none is named) writes
    ``rollouts/<checkpoint>.jsonl`` under the run directory: one ``rollout``
    record per prompt and run, prompt by prompt.
    """
    texts: list[str]
    runs: list[tuple[str, Sampling]]
    texts, runs = rollout_plan(plan)
    out: Path = config.run / "rollouts"
    out.mkdir(parents=True, exist_ok=True)
    name: str
    for name in names or list(config.published.checkpoints):
        header(f"rollouts - {name}")
        chat: Chat = open_chat(config, name)
        log(f"{kv(prompts=len(texts), runs=len(runs))} -> {out / f'{name}.jsonl'}")
        try:
            progress: tqdm
            with (
                open(out / f"{name}.jsonl", "w") as stream,
                bar(
                    total=len(texts) * len(runs), desc=name, unit="rollout"
                ) as progress,
            ):
                text: str
                for text in texts:
                    setting: str
                    sampling: Sampling
                    for setting, sampling in runs:
                        record: dict[str, Any] = rollout(chat, text, sampling)
                        stream.write(json.dumps({"setting": setting} | record) + "\n")
                        stream.flush()
                        progress.update()
        finally:
            chat.close()
        print(
            f"{name}: {len(texts)} prompts x {len(runs)} runs -> {out / f'{name}.jsonl'}",
            flush=True,
        )


def evaluate_command(config: PaperConfig, name: str, masks: MaskSource) -> None:
    """Measure one published checkpoint on dev and lm_test.

    ``masks`` chooses whose firings a program checkpoint reads: ours
    (``built``) or the paper's (``original``).
    """
    bundle: Bundle = load(config.model)
    corpus: Corpus = Corpus.read(config.run / "train" / "corpus.zanj")
    programs: list[Program] = read_saved_programs(config.run / "programs.jsonl")
    checkpoint: PublishedCheckpoint = read_checkpoint(config, name, bundle, programs)
    members: list[int] = checkpoint.replacement.members.tolist()
    firings: Firings
    if checkpoint.source == "none":
        firings = silent
    elif checkpoint.source == "oracle":
        firings = oracle(bundle.sae, members)
    else:
        assert members == [p.latent for p in programs if not p.extra]
        chosen: Masks | None = arm_masks(config, masks, corpus)
        assert chosen is not None, "a program checkpoint needs masks"
        columns_used: int = len(members) + len(checkpoint.replacement.V)
        firings = program_firings(chosen, columns_used, bundle.device)
    out: Path = config.run / "checkpoints" / name / masks
    log(f"checkpoint {name} fires on {checkpoint.source}, masks {masks}")
    fold: str
    for fold in ("dev", "lm_test"):
        log(f"evaluating on {fold}: {kv(windows=len(corpus.rows(fold)))}")
        found: Evaluation = evaluate(
            bundle,
            corpus,
            checkpoint.replacement,
            None,
            firings,
            fold,
            config.train.batch_size,
        )
        found.save(out / f"{fold}.zanj")
        print(f"{name} [{masks}] {fold}: KL {found.kl.mean():.6f}", flush=True)


def paired_tables(config: PaperConfig) -> list[str]:
    """Each readout's arms against that readout alone, window for window.

    One table per seed, readout and held-out fold. An arm trained at several
    learning rates is represented by the one its dev fold prefers.
    """
    lines: list[str] = []
    seed: int
    for seed in config.train.seeds:
        readout: str
        for readout in dict.fromkeys(arm.readout for arm in config.arms.values()):
            chosen: dict[str, Path] = {}
            name: str
            arm: Arm
            for name, arm in config.arms.items():
                runs: dict[float, Path] = {
                    lr: config.run / "arms" / name / f"{lr}-{seed}"
                    for lr in config.train.lrs
                }
                finished: dict[float, Evaluation] = {
                    lr: Evaluation.read(path / "dev.zanj")
                    for lr, path in runs.items()
                    if (path / "lm_test.zanj").exists()
                }
                if arm.readout == readout and finished:
                    chosen[name] = runs[choose_lr(finished)]
            alone: list[str] = [n for n in chosen if config.arms[n].firing == "none"]
            if len(chosen) < 2 or not alone:
                continue
            fold: str
            for fold in ("dev", "lm_test"):
                report: LanguageReport = language_report(
                    {
                        name: Evaluation.read(path / f"{fold}.zanj")
                        for name, path in chosen.items()
                    },
                    alone[0],
                )
                lines += ["", f"Seed {seed}, {readout}:", "", report.markdown()]
    return lines


def report_command(config: PaperConfig) -> None:
    """Set everything measured so far beside the paper's values, as markdown."""
    data: PileData = PileData.read(config.run / "data.json")
    lines: list[str] = ["## Data", "", "| check | ours | paper | same |"]
    lines.append("|---|---|---|---|")
    checks: dict[str, tuple[str, str]] = {
        "census fingerprint": (data.census_fp, config.expected.census_fp),
        "fit fingerprint": (data.fit_fp, config.expected.fit_fp),
        "eval fingerprint": (data.eval_fp, config.expected.eval_fp),
    } | {
        f"{key} tokens": (data.token_hashes[key][:16], value[:16])
        for key, value in config.expected.token_hashes.items()
    }
    check: str
    ours: str
    paper: str
    for check, (ours, paper) in checks.items():
        lines.append(f"| {check} | {ours} | {paper} | {ours == paper} |")
    lines += [
        "",
        "## Trained arms (KL to the original model)",
        "",
        "| arm | run | start dev | paper | final dev | paper | test | paper |",
        "|---|---|---|---|---|---|---|---|",
    ]
    out: Path
    for out in sorted((config.run / "arms").glob("*/*/lm_test.zanj")):
        name: str = out.parts[-3]
        dev: Evaluation = Evaluation.read(out.with_name("dev.zanj"))
        test: Evaluation = Evaluation.read(out)
        curve: dict[str, list[float]] = json.loads(
            out.with_name("curve.json").read_text()
        )
        target: ArmTarget | None = config.expected.arms.get(name)
        cells: list[str] = [
            name,
            out.parts[-2],
            f"{curve['dev_kl'][0]:.6f}" if curve["dev_kl"] else "",
            f"{target.start_dev_kl:.6f}" if target else "",
            f"{dev.kl.mean():.4f}",
            f"{target.dev_kl:.4f}" if target else "",
            f"{test.kl.mean():.4f}",
            f"{target.test_kl:.4f}" if target else "",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Published checkpoints (KL to the original model)",
        "",
        "| checkpoint | masks | dev | paper | test | paper |",
        "|---|---|---|---|---|---|",
    ]
    for out in sorted((config.run / "checkpoints").glob("*/*/lm_test.zanj")):
        dev = Evaluation.read(out.with_name("dev.zanj"))
        test = Evaluation.read(out)
        paper: CheckpointTarget = config.expected.checkpoints[out.parts[-3]]
        lines.append(
            f"| {out.parts[-3]} | {out.parts[-2]} | {dev.kl.mean():.4f} "
            f"| {paper.dev_kl:.4f} | {test.kl.mean():.4f} | {paper.test_kl:.4f} |"
        )
    lines += paired_tables(config)
    ablation: Path = config.run / "ablation" / "result.zanj"
    if ablation.exists():
        result: AblationResult = AblationResult.read(ablation)
        lines += [
            "",
            "## Decoder ablation (cross-entropy, nothing trained)",
            "",
            "| row | ours | paper |",
            "|---|---|---|",
        ]
        row: str
        for row in ROWS:
            target_ce: float | None = config.expected.ablation.get(row)
            lines.append(
                f"| {row} | {getattr(result, row).mean():.3f} "
                f"| {'' if target_ce is None else f'{target_ce:.3f}'} |"
            )
    lines += [
        "",
        "## Benchmarks",
        "",
        "Normalized accuracy; the paper's is on every question of the task.",
        "",
        "| checkpoint | task | questions | accuracy | paper |",
        "|---|---|---|---|---|",
    ]
    for out in sorted((config.run / "benchmarks").glob("*/*.json")):
        answered: BenchmarkResult = BenchmarkResult.read(out)
        paper: float | None = config.expected.benchmarks.get(out.parts[-2], {}).get(
            answered.task
        )
        lines.append(
            f"| {out.parts[-2]} | {answered.task} | {len(answered.question_ids)} "
            f"| {answered.metrics['acc_norm,none']:.4f} "
            f"| {'' if paper is None else f'{paper:.4f}'} |"
        )
    title: str
    kept: Path
    for title, kept in (
        ("On-values against the paper's", config.run / "explain" / "on_values.json"),
        (
            "Masks against the paper's, by block",
            config.run / "masks" / "agreement.json",
        ),
    ):
        if kept.exists():
            lines += ["", f"## {title}", "", "```json", kept.read_text(), "```"]
    (config.run / "report.md").write_text("\n".join(lines) + "\n")
    log(f"wrote {config.run / 'report.md'}")
    print("\n".join(lines))
