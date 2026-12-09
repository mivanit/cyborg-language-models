"""The paper's rule for choosing a latent's program, and scoring from built masks."""

from __future__ import annotations

import numpy as np
from helpers import native

from cyborg_lm.clm.config import SelectConfig
from cyborg_lm.clm.programs.selection import (
    Judged,
    choose,
    list_source,
    normalized_size,
    score_masks,
)
from cyborg_lm.core.collect import Acts
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.programs.score import Metrics, measure
from cyborg_lm.core.replacement.masks import Masks, program_masks

RULE: SelectConfig = SelectConfig(cap=100, rare_below=30, near_tie=0.001, size_slack=10)


def python(family: str = "llm", variant: str = "") -> Program:
    """Build a Python candidate with the requested tie-breaking labels."""
    return Program(latent=0, kind="python", family=family, variant=variant)


def lists(family: str, variant: str) -> Program:
    """Build a list candidate with the requested family and fitting variant."""
    return Program(latent=0, kind="lists", family=family, variant=variant)


def test_size_ignores_docstrings_and_comments_and_measures_a_list_as_a_program():
    """Size normalization removes prose and measures lists through executable source."""
    plain: str = "def feature(prefix):\n    return prefix[-1] == 'a'\n"
    explained: str = (
        '"""What this fires on."""\n\ndef feature(prefix):\n'
        '    """Fires on a."""\n    return prefix[-1] == "a"  # the letter\n'
    )
    assert normalized_size(
        Program(latent=0, kind="python", family="llm", source=plain)
    ) == normalized_size(
        Program(latent=0, kind="python", family="llm", source=explained)
    )
    both: Program = Program(
        latent=0,
        kind="lists",
        family="bigram",
        tokens=["b", "a", "a"],
        pairs=[["<START>", "c"], ["a", "b"]],
    )
    assert list_source(both) == (
        "TOKENS = {'a', 'b'}\nPAIRS = {('<START>', 'c'), ('a', 'b')}\n\n"
        "def feature(prefix):\n    return prefix[-1] in TOKENS or "
        "(prefix[-2] if len(prefix) > 1 else '<START>', prefix[-1]) in PAIRS\n"
    )
    namespace: dict = {}
    exec(list_source(both), namespace)
    assert [namespace["feature"](["c", "a", "b", "c"][: i + 1]) for i in range(4)] == [
        True,
        True,
        True,
        False,
    ]
    empty: Program = Program(latent=0, kind="lists", family="unigram")
    assert list_source(empty).endswith("return False\n")
    assert normalized_size(empty) < normalized_size(both)


def test_the_best_score_wins_under_the_cap_and_ties_go_to_the_smaller():
    """The size cap filters candidates before score, size and family break ties."""
    big: Program = python("swarm", "big")
    small: Program = python("swarm", "small")
    assert choose([Judged(big, 0.9, 101), Judged(small, 0.5, 100)], RULE) is small
    assert choose([Judged(big, 0.9, 101)], RULE) is None
    assert choose([Judged(big, 0.7, 60), Judged(small, 0.7, 50)], RULE) is small
    assert choose([Judged(big, 0.7 + 1e-9, 60), Judged(small, 0.7, 50)], RULE) is big
    first: Program = python("llm")
    assert choose([Judged(small, 0.7, 50), Judged(first, 0.7, 50)], RULE) is first


def test_a_list_nearly_as_good_and_about_as_small_replaces_a_program():
    """A list displaces a Python winner only within both score and size margins."""
    program: Program = python()
    unigram: Program = lists("unigram", "heldout")
    bigram: Program = lists("bigram", "insample")
    near: list[Judged] = [Judged(program, 0.8, 50), Judged(unigram, 0.7995, 60)]
    assert choose(near, RULE) is unigram
    assert choose([near[0], Judged(unigram, 0.7985, 60)], RULE) is program
    assert choose([near[0], Judged(unigram, 0.7995, 61)], RULE) is program
    # Of several such lists: the better score, then the smaller, then the list order.
    assert choose([*near, Judged(bigram, 0.7999, 60)], RULE) is bigram
    assert choose([*near, Judged(bigram, 0.7995, 59)], RULE) is bigram
    assert choose([*near, Judged(bigram, 0.7995, 60)], RULE) is unigram
    # A list that wins outright is not displaced by another list.
    assert (
        choose([Judged(bigram, 0.8, 50), Judged(unigram, 0.7995, 45)], RULE) is bigram
    )


def test_scores_from_masks_equal_scores_from_running_each_program(
    corpus: Corpus, acts: Acts
):
    """Cached firing masks yield the same per-program metrics as direct execution."""
    programs: list[Program] = [
        Program(latent=0, kind="lists", family="unigram", tokens=["b"]),
        Program(
            latent=0,
            kind="python",
            family="llm",
            source="def feature(prefix):\n    return prefix[-1] != 'x'\n",
        ),
        Program(latent=0, kind="lists", family="bigram", pairs=[["x", "a"]]),
    ]
    rows: Rows = corpus.rows("val")
    windows: Corpus = Corpus(
        tokens=corpus.tokens[rows],
        folds=corpus.folds[rows],
        docs=corpus.docs[rows],
        vocab=corpus.vocab,
    )
    masks: Masks = program_masks(programs, windows, np.arange(len(rows)), native)
    found: list[Metrics] = score_masks(programs, masks, acts, rows)
    expected: list[Metrics] = [
        measure(program, corpus, acts, "val", native).metrics for program in programs
    ]
    assert [m.serialize() for m in found] == [m.serialize() for m in expected]
    assert len({m.wf1 for m in found}) > 1
