"""The paper's rule for choosing each latent's program for the replacement.

Candidates are judged by wF1 on val-xl, a validation set far larger than the
one the programs were written against. Among the candidates under a size cap
the best score wins, and a tie goes to the smaller program. A token list that
is nearly as good as a winning Python program, and about as small, is taken
instead: lists are the easiest programs to read. A latent that fires too
rarely on val-xl for its scores to mean much is judged on the explanation
corpus's val fold.

Size is the paper's: bytes after gzip, with docstrings and comments removed.
"""

from __future__ import annotations

import ast
import gzip
from dataclasses import dataclass

import numpy as np
from jaxtyping import Int

from cyborg_lm.clm.config import SelectConfig
from cyborg_lm.core.collect import Acts, Bins, Dense
from cyborg_lm.core.data import Rows
from cyborg_lm.core.programs.program import START, Fires, Program
from cyborg_lm.core.programs.score import Metrics, metrics
from cyborg_lm.core.replacement.masks import Masks

EXACT: float = 1e-12
"""Scores closer than this are a tie."""

LIST_ORDER: tuple[tuple[str, str], ...] = (
    ("unigram", "insample"),
    ("unigram", "heldout"),
    ("bigram", "insample"),
    ("bigram", "heldout"),
)
"""Which of several equally good, equally small lists is kept: the first here."""


def list_source(program: Program) -> str:
    """A token list as the smallest Python program that looks its tokens up."""
    parts: list[str] = []
    conditions: list[str] = []
    if program.tokens:
        tokens: str = ", ".join(repr(token) for token in sorted(set(program.tokens)))
        parts.append(f"TOKENS = {{{tokens}}}")
        conditions.append("prefix[-1] in TOKENS")
    if program.pairs:
        pairs: str = ", ".join(
            repr(pair) for pair in sorted({(a, b) for a, b in program.pairs})
        )
        parts.append(f"PAIRS = {{{pairs}}}")
        conditions.append(
            f"(prefix[-2] if len(prefix) > 1 else {START!r}, prefix[-1]) in PAIRS"
        )
    body: str = " or ".join(conditions) or "False"
    return "\n".join(parts) + f"\n\ndef feature(prefix):\n    return {body}\n"


def normalized_size(program: Program) -> int:
    """Bytes of a program after gzip, measured the paper's way.

    The source is parsed and written back without docstrings, which also drops
    comments and fixes the layout, so explaining a program costs nothing.
    """
    source: str = list_source(program) if program.kind == "lists" else program.source
    tree: ast.Module = ast.parse(source)
    node: ast.AST
    for node in ast.walk(tree):
        if (
            isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:] or [ast.Pass()]
    return len(gzip.compress(ast.unparse(tree).encode(), compresslevel=9, mtime=0))


@dataclass
class Judged:
    """A candidate with the score it is judged by and its normalized size."""

    program: Program
    score: float
    size: int


def tie_order(program: Program) -> tuple[int, str, str]:
    """What settles a tie in score and size: lists first, in ``LIST_ORDER``."""
    label: tuple[str, str] = (program.family, program.variant)
    rank: int = LIST_ORDER.index(label) if program.kind == "lists" else len(LIST_ORDER)
    return rank, *label


def choose(candidates: list[Judged], config: SelectConfig) -> Program | None:
    """Apply the rule to one latent's candidates; ``None`` if all are over the cap."""
    allowed: list[Judged] = [c for c in candidates if c.size <= config.cap]
    if not allowed:
        return None
    top: float = max(c.score for c in allowed)
    best: Judged = min(
        (c for c in allowed if c.score >= top - EXACT),
        key=lambda c: (c.size, tie_order(c.program)),
    )
    lists: list[Judged] = [
        c
        for c in allowed
        if c.program.kind == "lists"
        and c.score >= top - config.near_tie - EXACT
        and c.size <= best.size + config.size_slack
    ]
    if best.program.kind != "lists" and lists:
        best = min(lists, key=lambda c: (-c.score, c.size, tie_order(c.program)))
    return best.program


def by_program(
    masks: Masks,
) -> tuple[Int[np.ndarray, " programs_plus_one"], Int[np.ndarray, " entries"]]:
    """Masks turned round: program ``k`` fires at tokens ``tokens[start[k]:start[k + 1]]``."""
    token: Int[np.ndarray, " entries"] = np.repeat(
        np.arange(len(masks.ptr) - 1), np.diff(masks.ptr)
    )
    counts: Int[np.ndarray, " programs"] = np.bincount(
        masks.idx, minlength=masks.n_columns
    )
    return (
        np.concatenate(([0], np.cumsum(counts))),
        token[np.argsort(masks.idx, kind="stable")],
    )


def score_masks(
    programs: list[Program], masks: Masks, acts: Acts, rows: Rows
) -> list[Metrics]:
    """Each program's agreement with its latent, from masks already built.

    ``masks`` hold one column per program over the windows ``rows`` of the
    corpus ``acts`` were collected on, in that order. This is the core's
    ``measure`` for programs that were all run together.
    """
    start: Int[np.ndarray, " programs_plus_one"]
    tokens: Int[np.ndarray, " entries"]
    start, tokens = by_program(masks)
    columns: dict[int, list[int]] = {}
    index: int
    program: Program
    for index, program in enumerate(programs):
        columns.setdefault(program.latent, []).append(index)
    found: dict[int, Metrics] = {}
    latent: int
    for latent in columns:
        values: Dense = acts.dense(latent, rows)
        bins: Bins = acts.bins(latent, values)
        for index in columns[latent]:
            grid: Fires = np.zeros(len(rows) * masks.context, dtype=bool)
            grid[tokens[start[index] : start[index + 1]]] = True
            fires: Fires = grid.reshape(len(rows), masks.context)[:, 1:]
            found[index] = metrics(values > 0, fires, bins)
    return [found[index] for index in range(len(programs))]
