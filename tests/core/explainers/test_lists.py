"""Token lists fitted on tiny data."""

from __future__ import annotations

import numpy as np
from helpers import native

from cyborg_lm.core.collect import Acts
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.explainers.lists import ListData, fit_lists
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.programs.score import Scored, score


def test_lists_recover_token_and_pair_rule(corpus: Corpus, acts: Acts):
    """Bigram fitting recovers the exact rule that unigram fitting cannot express."""
    data: ListData = ListData.build(corpus)
    fires: np.ndarray = (acts.dense(0, data.rows) > 0).ravel()
    programs: list[Program] = fit_lists(data, fires, latent=0)
    assert [(p.family, p.variant) for p in programs] == [
        ("unigram", "insample"),
        ("bigram", "insample"),
        ("unigram", "heldout"),
        ("bigram", "heldout"),
    ]
    program: Program
    for program in programs:
        scored: Scored = score(program, corpus, acts, "test", native)
        if program.family == "bigram":
            assert program.tokens == ["b"] and program.pairs == [["x", "a"]]
            assert scored.metrics.f1 == 1.0 and program.wf1["test"] == 1.0
        else:
            assert program.tokens == ["a", "b"] and scored.metrics.f1 < 1.0
