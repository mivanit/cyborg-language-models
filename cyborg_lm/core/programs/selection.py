"""Which program to keep for each latent, and which extras."""

from __future__ import annotations

from collections.abc import Callable

from cyborg_lm.core.config import FoldName
from cyborg_lm.core.programs.program import Program

type Choose = Callable[[list[Program]], Program]
"""Picks one program among the candidates for a single latent."""


def unique_extras(extras: list[Program], selected: list[Program]) -> list[Program]:
    """The extras worth a vector of their own, in the order given.

    An extra is kept if its latent has a selected program, it is not that same
    program, and no earlier extra has the same source.
    """
    parent: dict[int, str] = {program.latent: program.source for program in selected}
    seen: set[str] = set()
    kept: list[Program] = []
    extra: Program
    for extra in extras:
        if extra.latent not in parent or extra.source in seen:
            continue
        if extra.source == parent[extra.latent]:
            continue
        seen.add(extra.source)
        kept.append(extra)
    return kept


def simplest_near_best(fold: FoldName, tolerance: float) -> Choose:
    """Prefer the shortest program within ``tolerance`` wF1 of the best on ``fold``.

    A long program that wins by a hair has usually memorised the fold.
    """

    def choose(candidates: list[Program]) -> Program:
        """Apply the rule to one latent's candidates."""
        best: float = max(program.wf1[fold] for program in candidates)
        near: list[Program] = [
            program for program in candidates if program.wf1[fold] >= best - tolerance
        ]
        return min(near, key=lambda program: (program.size(), -program.wf1[fold]))

    return choose


def select(candidates: list[Program], choose: Choose) -> list[Program]:
    """Keep one program per latent, in ascending latent order."""
    by_latent: dict[int, list[Program]] = {}
    program: Program
    for program in candidates:
        by_latent.setdefault(program.latent, []).append(program)
    return [choose(by_latent[latent]) for latent in sorted(by_latent)]
