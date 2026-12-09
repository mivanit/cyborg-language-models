"""Firing masks for tens of thousands of programs over a large corpus.

The core's mask stage runs one program after another, which is right for a few
hundred. The paper's set has 23,557 columns over up to a million windows, so
here the windows are taken a block at a time, the programs of a block are
spread over a pool of processes, and each finished block is saved, so that an
interrupted build carries on from the last whole block.

Programs still run in the sandbox. The exception is a token list published as
Python: it is read back into its sets and matched with array lookups.

The paper's own masks (which program fired where, as computed for the paper)
are read here too, into a core ``Masks``, and compared with the ones built here.
"""

from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Any

import numpy as np
from jaxtyping import Int, UInt8
from tqdm import tqdm

from cyborg_lm.clm.config import MasksConfig
from cyborg_lm.clm.programs.published import RenderedList
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.programs.program import (
    Fires,
    Program,
    ProgramError,
    RunPython,
    run_program,
)
from cyborg_lm.core.progress import bar, log, warn, write
from cyborg_lm.core.replacement.masks import Masks

type Packed = UInt8[np.ndarray, " bytes"]
"""A firing grid with eight positions to the byte, as it travels between processes."""


@dataclass
class Job:
    """What every worker process shares: set once, before the pool starts."""

    programs: list[Program]
    lists: list[RenderedList | None]
    corpus: Corpus
    run_python: RunPython
    block: int


JOB: Job | None = None
"""The current build, inherited by the worker processes when they fork."""


def block_rows(job: Job, block: int) -> Rows:
    """The windows of one block."""
    start: int = block * job.block
    return np.arange(start, min(start + job.block, len(job.corpus.tokens)))


def run_group(
    task: tuple[int, int, int],
) -> tuple[int, list[Packed | None], dict[int, str]]:
    """Run programs ``first`` to ``last`` on one block; ``None`` marks a failure.

    The last value holds what each failed program reported, by column.
    """
    job: Job | None = JOB
    assert job is not None
    block: int
    first: int
    last: int
    block, first, last = task
    rows: Rows = block_rows(job, block)
    results: list[Packed | None] = []
    errors: dict[int, str] = {}
    index: int
    for index in range(first, last):
        rendered: RenderedList | None = job.lists[index]
        fires: Fires
        try:
            if rendered is not None:
                fires = rendered.fires(job.corpus, rows)
            else:
                fires = run_program(
                    job.programs[index], job.corpus, rows, job.run_python
                )
        except ProgramError as error:
            results.append(None)
            errors[index] = str(error)
            continue
        results.append(np.packbits(fires))
    return first, results, errors


def build_block(
    job: Job, block: int, config: MasksConfig, pool: Pool
) -> tuple[Masks, dict[int, str]]:
    """One block's masks, the programs spread over the pool, and the failures.

    A bar counts the finished programs: a block of the paper's size takes the
    better part of an hour. The second value holds what each program that
    failed on the block reported, by column.
    """
    n: int = len(job.programs)
    tasks: list[tuple[int, int, int]] = [
        (block, first, min(first + config.group, n))
        for first in range(0, n, config.group)
    ]
    packed: list[Packed | None] = [None] * n
    errors: dict[int, str] = {}
    first: int
    results: list[Packed | None]
    failed: dict[int, str]
    progress: tqdm
    with bar(total=n, desc=f"block {block}", unit="prog") as progress:
        for first, results, failed in pool.imap_unordered(run_group, tasks):
            packed[first : first + len(results)] = results
            errors.update(failed)
            progress.set_postfix(failed=len(errors), refresh=False)
            progress.update(len(results))
    windows: int = len(block_rows(job, block))
    width: int = job.corpus.width

    def grids() -> Iterator[Fires | None]:
        """Unpack each program's grid in column order."""
        bits: Packed | None
        for bits in packed:
            if bits is None:
                yield None
            else:
                yield (
                    np.unpackbits(bits, count=windows * width)
                    .reshape(windows, width)
                    .astype(bool)
                )

    return Masks.build(grids(), windows, width + 1), errors


def n_blocks(corpus: Corpus, config: MasksConfig) -> int:
    """How many blocks the corpus's windows make."""
    return -(-len(corpus.tokens) // config.block)


def build_blocks(
    programs: list[Program],
    corpus: Corpus,
    run_python: RunPython,
    config: MasksConfig,
    cache: Path,
    blocks: list[int],
) -> None:
    """Build the given blocks' masks and keep each in ``cache`` as ``<block>.zanj``.

    A block already there is left alone, so the same call resumes an
    interrupted build. The cache belongs to one program list and one corpus;
    point a different build at a different one.

    Beside each block, ``<block>.failed.json`` lists the programs that failed
    on it and fire nowhere on it, each with its column, its latent and what it
    reported (an exception, or that it ran out of time or memory).
    """
    global JOB
    JOB = Job(
        programs=programs,
        lists=[RenderedList.parse(program.source) for program in programs],
        corpus=corpus,
        run_python=run_python,
        block=config.block,
    )
    cache.mkdir(parents=True, exist_ok=True)
    looked_up: int = sum(rendered is not None for rendered in JOB.lists)
    log(
        f"{len(programs):,} programs: {looked_up:,} token lists by lookup, "
        f"{len(programs) - looked_up:,} in the sandbox; cache {cache}"
    )
    pool: Pool
    with multiprocessing.get_context("fork").Pool(config.workers) as pool:
        block: int
        place: int
        for place, block in enumerate(blocks):
            path: Path = cache / f"{block}.zanj"
            if path.exists():
                log(f"block {block} ({place + 1} of {len(blocks)}): already built")
            else:
                log(
                    f"block {block} ({place + 1} of {len(blocks)}): "
                    f"{len(block_rows(JOB, block)):,} windows, "
                    f"{len(programs):,} programs",
                    "magenta",
                )
                masks: Masks
                errors: dict[int, str]
                masks, errors = build_block(JOB, block, config, pool)
                failures: list[dict[str, Any]] = [
                    {
                        "column": column,
                        "latent": programs[column].latent,
                        "error": errors[column],
                    }
                    for column in sorted(errors)
                ]
                (cache / f"{block}.failed.json").write_text(
                    json.dumps(failures, indent=1)
                )
                masks.save(path)
                if failures:
                    warn(
                        f"block {block}: {len(failures):,} programs failed, "
                        f"listed in {cache / f'{block}.failed.json'}"
                    )
                write(
                    f"block {block} done: {len(failures)} programs failed "
                    "and fire nowhere on it"
                )
    JOB = None


def build(
    programs: list[Program],
    corpus: Corpus,
    run_python: RunPython,
    config: MasksConfig,
    cache: Path,
) -> Masks:
    """Masks of every program on every window of ``corpus``, in column order."""
    every: list[int] = list(range(n_blocks(corpus, config)))
    build_blocks(programs, corpus, run_python, config, cache, every)
    return Masks.join([Masks.read(cache / f"{block}.zanj") for block in every])


def window_slice(masks: Masks, start: int, stop: int) -> Masks:
    """The masks of windows ``start`` up to ``stop``."""
    low: int = start * masks.context
    high: int = stop * masks.context
    return Masks(
        n_columns=masks.n_columns,
        context=masks.context,
        ptr=masks.ptr[low : high + 1] - masks.ptr[low],
        idx=masks.idx[masks.ptr[low] : masks.ptr[high]],
        crashed=masks.crashed,
    )


@dataclass
class Agreement:
    """Two masks over the same windows, compared firing by firing.

    Per column: firings both have, firings only the first has, and firings
    only the second has.
    """

    both: Int[np.ndarray, " programs"]
    only_first: Int[np.ndarray, " programs"]
    only_second: Int[np.ndarray, " programs"]

    @property
    def differing(self) -> Int[np.ndarray, " columns"]:
        """The columns on which the two masks are not identical."""
        return np.flatnonzero(self.only_first + self.only_second)


def firing_keys(masks: Masks) -> Int[np.ndarray, " entries"]:
    """One number per firing, unique to its token and column."""
    token: Int[np.ndarray, " entries"] = np.repeat(
        np.arange(len(masks.ptr) - 1), np.diff(masks.ptr)
    )
    return token * masks.n_columns + masks.idx


def compare(first: Masks, second: Masks) -> Agreement:
    """Count, column by column, where two masks of the same windows agree and differ."""
    assert (first.n_columns, len(first.ptr)) == (second.n_columns, len(second.ptr)), (
        "the masks cover different programs or windows"
    )
    a: Int[np.ndarray, " entries"] = firing_keys(first)
    b: Int[np.ndarray, " entries"] = firing_keys(second)
    n: int = first.n_columns

    def per_column(keys: Int[np.ndarray, " entries"]) -> Int[np.ndarray, " programs"]:
        """How many of these firings fall in each column."""
        return np.bincount(keys % n, minlength=n)

    return Agreement(
        both=per_column(np.intersect1d(a, b)),
        only_first=per_column(np.setdiff1d(a, b)),
        only_second=per_column(np.setdiff1d(b, a)),
    )


@dataclass
class OriginalMasks:
    """The paper's own masks for one set of windows, with what they were built from.

    ``latents`` are the member columns' latents, ``extra_parents`` and
    ``extra_shas`` the extra columns' parents and source hashes, and
    ``tokens_sha256`` the hash of the windows' token ids (int64, BOS included)
    the masks were computed on: the same hash ``pile.prepare`` reports.
    """

    masks: Masks
    latents: list[int]
    extra_parents: list[int]
    extra_shas: list[str]
    tokens_sha256: str


def read_original_masks(read: Callable[[str], bytes], split: str) -> OriginalMasks:
    """Read one split (``fresh``, ``val`` or ``test``) of an original mask directory.

    ``read`` returns one of the directory's files by name. The original names
    its training windows ``fresh`` and its dev set ``val``. Its layout is the
    core's: per token, BOS included, the columns that fire. An array file whose
    bytes do not hash to the manifest's record of it is refused.
    """
    manifest: dict[str, Any] = json.loads(read("manifest.json"))
    shape: dict[str, Any] = manifest["splits"][split]

    def array(name: str) -> np.ndarray:
        """One of the directory's arrays, checked against the manifest's hash of its file."""
        data: bytes = read(name)
        assert hashlib.sha256(data).hexdigest() == manifest["files_sha256"][name], (
            f"{name} is not the file its manifest describes"
        )
        return np.load(io.BytesIO(data))

    ptr: Int[np.ndarray, " tokens_plus_one"] = array(f"{split}.ptr.npy")
    idx: Int[np.ndarray, " entries"] = array(f"{split}.idx.npy")
    assert len(ptr) == shape["n_rows"] * shape["n_ctx"] + 1 and ptr[-1] == len(idx)
    columns: dict[str, list[Any]] = manifest["columns"]
    return OriginalMasks(
        masks=Masks(
            n_columns=shape["n_cols"],
            context=shape["n_ctx"],
            ptr=ptr.astype(np.int64),
            idx=idx.astype(np.int32),
            crashed=np.zeros(shape["n_cols"], dtype=np.int64),
        ),
        latents=columns["latent"],
        extra_parents=columns["rule_parent"],
        extra_shas=columns["rule_sha"],
        tokens_sha256=shape["tokens_sha256"],
    )
