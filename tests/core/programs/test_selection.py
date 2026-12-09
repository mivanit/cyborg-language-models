"""Choosing one program per latent, and sifting the extras."""

from __future__ import annotations

from helpers import native

from cyborg_lm.core.collect import Acts
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.programs.score import measure, share_above
from cyborg_lm.core.programs.selection import select, simplest_near_best, unique_extras


def test_select_prefers_the_simpler_program_near_the_best():
    """A shorter program wins only when its score falls within the allowed margin."""
    long: Program = Program(latent=1, kind="python", family="llm", source="x" * 500)
    short: Program = Program(latent=1, kind="python", family="llm", source="x" * 50)
    other: Program = Program(latent=0, kind="lists", family="unigram", tokens=["a"])
    long.wf1["val"], short.wf1["val"], other.wf1["val"] = 0.805, 0.80, 0.3
    assert select([long, short, other], simplest_near_best("val", 0.01)) == [
        other,
        short,
    ]
    assert select([long, short], simplest_near_best("val", 0.001)) == [long]
    assert share_above([0.05, 0.2, 0.6, 0.95])[0.5] == 0.5


def test_measuring_leaves_the_program_alone_and_extras_are_sifted(
    corpus: Corpus, acts: Acts
):
    """Measurement is read-only and extras exclude duplicates and missing parents."""
    program: Program = Program(latent=0, kind="lists", family="unigram", tokens=["b"])
    assert measure(program, corpus, acts, "fit", native).metrics.wf1 > 0
    assert program.wf1 == {} and program.f1 == {}

    def extra(latent: int, source: str) -> Program:
        """Build a swarm extra whose parent and source can be varied independently."""
        return Program(
            latent=latent, kind="python", family="swarm", extra=True, source=source
        )

    chosen: Program = Program(latent=0, kind="python", family="swarm", source="main")
    extras: list[Program] = [
        extra(0, "part one"),
        extra(0, "main"),  # the latent's own program again
        extra(7, "orphan"),  # its latent has no selected program
        extra(0, "part one"),  # a repeat
        extra(0, "part two"),
    ]
    kept: list[Program] = unique_extras(extras, [chosen])
    assert [e.source for e in kept] == ["part one", "part two"]
