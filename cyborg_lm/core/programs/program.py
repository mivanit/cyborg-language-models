"""Programs that predict where a latent fires: running, saving and reading them."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
from jaxtyping import Bool, Int
from muutils.json_serialize import serializable_dataclass, serializable_field

from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.records import Record

START: str = "<START>"
"""Stands in for the previous token at the first position of a window."""

Kind: TypeAlias = Literal["lists", "python"]
type Fires = Bool[np.ndarray, "windows width"]
"""Whether a latent, or a program for it, fires at each content token."""

type RunPython = Callable[[str, list[list[str]]], Fires]
"""Runs Python source defining ``feature(prefix) -> bool`` on every prefix of every window."""


@serializable_dataclass
class Program(Record):
    """A predictor of one latent, reading only the tokens up to the current one.

    A ``lists`` program fires when the current token is in ``tokens`` or the
    (previous, current) pair is in ``pairs``. A ``python`` program is source
    code defining ``feature(prefix: list[str]) -> bool``, called with the window
    up to and including the current token.

    ``family`` says who wrote it (``unigram``, ``bigram``, ``llm``, ``swarm``)
    and ``variant`` how. ``f1`` and ``wf1`` hold its scores by fold, filled in
    as stages measure them.

    An ``extra`` program states one nameable part of what its latent fires on.
    It is scored against the latent like any other program, but it never
    competes to be the latent's program: the replacement gives it a vector of
    its own, next to the latent's.
    """

    latent: int
    kind: Kind
    family: str
    extra: bool = serializable_field(default=False)
    variant: str = serializable_field(default="")
    tokens: list[str] = serializable_field(default_factory=list)
    pairs: list[list[str]] = serializable_field(default_factory=list)
    source: str = serializable_field(default="")
    f1: dict[str, float] = serializable_field(default_factory=dict)
    wf1: dict[str, float] = serializable_field(default_factory=dict)

    def size(self) -> int:
        """Length of the program as written; shorter means simpler."""
        if self.kind == "python":
            return len(self.source)
        return len(json.dumps([self.tokens, self.pairs]))


class ProgramError(ValueError):
    """A program crashed, ran out of time or memory, or returned a non-boolean."""


def run_program(
    program: Program, corpus: Corpus, rows: Rows, run_python: RunPython
) -> Fires:
    """Where the program fires on the chosen windows.

    Python programs get each window's token strings. List programs are matched
    on string codes with array lookups, which gives the same answer as comparing
    strings and is fast enough to score every latent on every fold.
    """
    if program.kind == "python":
        return run_python(program.source, corpus.strings(rows))
    code: dict[str, int] = corpus.strings_code
    start: int = len(code)
    current: Int[np.ndarray, "windows width"] = corpus.string_codes(rows)
    previous: Int[np.ndarray, "windows width"] = np.full_like(current, start)
    previous[:, 1:] = current[:, :-1]
    listed: list[int] = [code[token] for token in program.tokens if token in code]
    pairs: list[int] = []
    before: str
    token: str
    for before, token in program.pairs:
        if token not in code:
            continue
        if before in code:
            pairs.append(code[before] * (start + 1) + code[token])
        if before == START:
            pairs.append(start * (start + 1) + code[token])
    return np.isin(current, listed) | np.isin(previous * (start + 1) + current, pairs)


def save_programs(programs: list[Program], path: str | Path) -> None:
    """Write programs as JSON lines, one program per line."""
    destination: Path = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(json.dumps(program.serialize()) + "\n" for program in programs)
    )


def read_programs(path: str | Path) -> list[Program]:
    """Read programs written by ``save_programs``."""
    return [
        Program.load(json.loads(line)) for line in Path(path).read_text().splitlines()
    ]
