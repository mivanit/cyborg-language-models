"""The stages of a run, in order.

Each stage reads the files earlier stages left in the run directory and writes
its own. The functions it calls take and return plain objects, so they can be
used without the run directory; this module is only the wiring.

    prepare   corpus.zanj
    collect   acts.zanj
    lists     programs/lists.jsonl
    llm       llm/<latent>.json, programs/llm.jsonl          (path A)
    serve     swarm/ledger.jsonl, swarm/attempts/            (path B)
    select    candidates.jsonl, selected.jsonl
    masks     masks.zanj
    train     replacement.zanj
    eval      results.json, results.md
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from anthropic import Anthropic
from jaxtyping import Float
from tqdm import tqdm
from transformer_lens import HookedTransformer

from cyborg_lm.core.collect import Acts, collect, on_values
from cyborg_lm.core.config import Config, ExplainConfig
from cyborg_lm.core.data import Corpus, prepare
from cyborg_lm.core.explainers.lists import ListData, fit_lists
from cyborg_lm.core.explainers.llm import Transcript, explain
from cyborg_lm.core.explainers.swarm import Swarm, serve, submitted
from cyborg_lm.core.model import Bundle, load
from cyborg_lm.core.programs.program import Program, read_programs, save_programs
from cyborg_lm.core.programs.sandbox import Sandbox
from cyborg_lm.core.programs.score import score
from cyborg_lm.core.programs.selection import select, simplest_near_best, unique_extras
from cyborg_lm.core.progress import bar, kv, log, step, warn
from cyborg_lm.core.replacement.evaluate import Evaluation, evaluate
from cyborg_lm.core.replacement.masks import Masks, program_firings, program_masks
from cyborg_lm.core.replacement.model import Replacement
from cyborg_lm.core.replacement.train import Trained, train
from cyborg_lm.core.results import explanation_table, markdown, replacement_row


def chosen_latents(explain: ExplainConfig, acts: Acts) -> list[int]:
    """The latents a run explains: the configured ones, or all that fire often enough."""
    if explain.latents:
        return explain.latents
    floor: float = explain.min_firing_rate * acts.census_positions
    return np.flatnonzero(acts.census_active >= max(floor, 1)).tolist()


def written_programs(run: Path) -> list[Program]:
    """Every program the lists, LLM and swarm stages have produced so far, extras included."""
    programs: list[Program] = submitted(run / "swarm")
    path: Path
    for path in sorted((run / "programs").glob("*.jsonl")):
        programs += read_programs(path)
    return programs


def used_programs(config: Config) -> list[Program]:
    """The programs the replacement is built from: one per latent, then any extras."""
    programs: list[Program] = read_programs(config.run / "selected.jsonl")
    if config.train.extras:
        programs += read_programs(config.run / "extras.jsonl")
    return programs


def prepare_stage(config: Config) -> None:
    """Cut the source documents into windows for every fold."""
    bundle: Bundle = load(config.model)
    corpus: Corpus
    with step(f"cutting windows from {config.data.source}"):
        corpus = prepare(config.data, bundle.tokenizer)
    corpus.save(config.run / "corpus.zanj")
    log(f"wrote {config.run / 'corpus.zanj'}: {len(corpus.tokens):,} windows")


def collect_stage(config: Config) -> None:
    """Record every latent's activations on every window."""
    corpus: Corpus = Corpus.read(config.run / "corpus.zanj")
    bundle: Bundle = load(config.model)
    log(f"collecting: {kv(windows=len(corpus.tokens))}")
    acts: Acts = collect(bundle, corpus, config.explain.collect_batch_size)
    acts.save(config.run / "acts.zanj")
    log(f"wrote {config.run / 'acts.zanj'}: {len(acts.values):,} nonzero activations")


def lists_stage(config: Config) -> None:
    """Fit the four token-list programs for each latent."""
    corpus: Corpus = Corpus.read(config.run / "corpus.zanj")
    acts: Acts = Acts.read(config.run / "acts.zanj")
    sandbox: Sandbox = Sandbox(config.sandbox)
    data: ListData
    with step("counting tokens and token pairs"):
        data = ListData.build(corpus)
    programs: list[Program] = []
    latent: int
    for latent in bar(
        chosen_latents(config.explain, acts), desc="lists", unit="latent"
    ):
        program: Program
        for program in fit_lists(
            data, (acts.dense(latent, data.rows) > 0).ravel(), latent
        ):
            score(program, corpus, acts, "fit", sandbox)
            score(program, corpus, acts, "tune", sandbox)
            programs.append(program)
    save_programs(programs, config.run / "programs" / "lists.jsonl")
    log(
        f"wrote {len(programs):,} programs to {config.run / 'programs' / 'lists.jsonl'}"
    )


def llm_stage(config: Config) -> None:
    """Have the language model write a program for each latent.

    A latent whose transcript is already on disk is not asked about again, so
    an interrupted run resumes without paying twice.
    """
    corpus: Corpus = Corpus.read(config.run / "corpus.zanj")
    acts: Acts = Acts.read(config.run / "acts.zanj")
    sandbox: Sandbox = Sandbox(config.sandbox)
    client: Anthropic = Anthropic()
    programs: list[Program] = []
    spent: float = 0.0
    latent: int
    progress: tqdm = bar(
        chosen_latents(config.explain, acts), desc="llm", unit="latent"
    )
    for latent in progress:
        path: Path = config.run / "llm" / f"{latent}.json"
        if not path.exists():
            assert spent < config.llm.max_spend, f"spent ${spent:.2f}: at the cap"
            explain(latent, corpus, acts, config.llm, client, sandbox).save(path)
        transcript: Transcript = Transcript.read(path)
        spent += transcript.cost
        progress.set_postfix_str(f"${spent:.2f} spent", refresh=False)
        program: Program | None = transcript.program()
        if program is not None:
            programs.append(program)
    save_programs(programs, config.run / "programs" / "llm.jsonl")
    log(
        f"wrote {len(programs):,} programs to {config.run / 'programs' / 'llm.jsonl'}; "
        f"${spent:.2f} spent"
    )


def serve_stage(config: Config) -> None:
    """Run the scoring server for swarm workers until interrupted."""
    corpus: Corpus = Corpus.read(config.run / "corpus.zanj")
    acts: Acts = Acts.read(config.run / "acts.zanj")
    best: dict[int, Program] = {}
    program: Program
    for program in sorted(written_programs(config.run), key=lambda p: p.wf1["tune"]):
        if not program.extra:
            best[program.latent] = program
    swarm: Swarm = Swarm(
        corpus, acts, config.llm, Sandbox(config.sandbox), config.run / "swarm", best
    )
    serve(swarm, config.swarm)


def select_stage(config: Config) -> None:
    """Score every candidate on val, keep one program per latent, and sift the extras."""
    corpus: Corpus = Corpus.read(config.run / "corpus.zanj")
    acts: Acts = Acts.read(config.run / "acts.zanj")
    sandbox: Sandbox = Sandbox(config.sandbox)
    candidates: list[Program] = written_programs(config.run)
    log(f"{len(candidates):,} candidates")
    program: Program
    for program in bar(candidates, desc="score on val", unit="program"):
        if "val" not in program.wf1:
            score(program, corpus, acts, "val", sandbox)
    save_programs(candidates, config.run / "candidates.jsonl")
    chosen: list[Program] = select(
        [program for program in candidates if not program.extra],
        simplest_near_best("val", config.explain.select_tolerance),
    )
    save_programs(chosen, config.run / "selected.jsonl")
    extras: list[Program] = unique_extras(
        [program for program in candidates if program.extra], chosen
    )
    save_programs(extras, config.run / "extras.jsonl")
    log(f"selected {len(chosen):,} programs and {len(extras):,} extras")


def masks_stage(config: Config) -> None:
    """Run each selected program, then each extra, on every window.

    Windows are taken in blocks of one sandbox process each. A program that
    fails on a block fires nowhere on it; the total is printed.
    """
    corpus: Corpus = Corpus.read(config.run / "corpus.zanj")
    sandbox: Sandbox = Sandbox(config.sandbox)
    programs: list[Program] = read_programs(config.run / "selected.jsonl")
    programs += read_programs(config.run / "extras.jsonl")
    block: int = config.sandbox.windows_per_process
    n: int = len(corpus.tokens)
    log(f"running {kv(programs=len(programs), windows=n, per_block=block)}")
    masks: Masks = Masks.join(
        [
            program_masks(
                programs, corpus, np.arange(start, min(start + block, n)), sandbox
            )
            for start in bar(range(0, n, block), desc="masks", unit="block")
        ]
    )
    masks.save(config.run / "masks.zanj")
    if masks.crashed.sum():
        warn(f"{int(masks.crashed.sum()):,} program-blocks failed and fire nowhere")
    log(f"wrote {config.run / 'masks.zanj'}")
    print(f"{int(masks.crashed.sum())} program-blocks failed and fire nowhere")


def train_stage(config: Config) -> None:
    """Train the replacement on the selected programs' firings."""
    bundle: Bundle = load(config.model)
    corpus: Corpus = Corpus.read(config.run / "corpus.zanj")
    acts: Acts = Acts.read(config.run / "acts.zanj")
    masks: Masks = Masks.read(config.run / "masks.zanj")
    programs: list[Program] = used_programs(config)
    means: Float[np.ndarray, " latents"]
    rates: Float[np.ndarray, " latents"]
    means, rates = on_values(acts, corpus)
    replacement: Replacement = Replacement(
        bundle.model.cfg.d_model,
        bundle.sae.cfg.d_sae,
        [program.latent for program in programs if not program.extra],
        [program.latent for program in programs if program.extra],
        config.train.readout,
        config.train.hidden,
        config.train.seed,
    ).to(bundle.device)
    windows: int = len(corpus.rows("train"))
    log(
        "training: "
        + kv(
            windows=windows,
            steps=windows // config.train.batch_size,
            programs=len(programs),
            lr=config.train.lr,
            readout=config.train.readout,
        )
    )
    trained: Trained = train(
        bundle,
        corpus,
        replacement,
        program_firings(masks, len(programs), bundle.device),
        means,
        rates,
        config.train,
    )
    trained.save(config.run / "replacement.zanj")
    log(f"wrote {config.run / 'replacement.zanj'}")


def eval_stage(config: Config) -> None:
    """Score every method on test, and the trained replacement on lm_test."""
    bundle: Bundle = load(config.model)
    corpus: Corpus = Corpus.read(config.run / "corpus.zanj")
    acts: Acts = Acts.read(config.run / "acts.zanj")
    sandbox: Sandbox = Sandbox(config.sandbox)
    candidates: list[Program] = read_programs(config.run / "candidates.jsonl")
    best_on_val: Callable[[list[Program]], Program] = simplest_near_best("val", 0.0)
    methods: dict[str, list[Program]] = {}
    program: Program
    for program in candidates:
        if program.extra:
            continue
        name: str = program.family
        if program.kind == "lists":
            name = f"{program.family}-{program.variant}"
        methods.setdefault(name, []).append(program)
    # A method may hold several programs for a latent (swarm attempts): val picks one.
    methods = {
        name: select(programs, best_on_val) for name, programs in methods.items()
    }
    methods["selected"] = read_programs(config.run / "selected.jsonl")
    log(f"scoring {len(methods)} methods on test: {', '.join(methods)}")
    for program in bar(
        [program for programs in methods.values() for program in programs],
        desc="score on test",
        unit="program",
    ):
        score(program, corpus, acts, "test", sandbox)
    replacement: Replacement
    student: HookedTransformer | None
    replacement, student = Trained.read(config.run / "replacement.zanj").restore(
        bundle, config.train
    )
    masks: Masks = Masks.read(config.run / "masks.zanj")
    log(
        f"evaluating the replacement on lm_test: {kv(windows=len(corpus.rows('lm_test')))}"
    )
    evaluation: Evaluation = evaluate(
        bundle,
        corpus,
        replacement,
        student,
        program_firings(masks, len(used_programs(config)), bundle.device),
        "lm_test",
        config.train.batch_size,
    )
    explanations: dict[str, dict[str, dict[float, float]]] = explanation_table(
        methods, chosen_latents(config.explain, acts), "test"
    )
    row: dict[str, float] = replacement_row(evaluation)
    (config.run / "results.json").write_text(
        json.dumps({"explanations": explanations, "replacement": row}, indent=2)
    )
    (config.run / "results.md").write_text(markdown(explanations, row))
    log(f"lm_test KL {float(evaluation.kl.mean()):.4f}", "green")
    log(f"wrote {config.run / 'results.json'} and results.md")


STAGES: dict[str, Callable[[Config], None]] = {
    "prepare": prepare_stage,
    "collect": collect_stage,
    "lists": lists_stage,
    "llm": llm_stage,
    "serve": serve_stage,
    "select": select_stage,
    "masks": masks_stage,
    "train": train_stage,
    "eval": eval_stage,
}
