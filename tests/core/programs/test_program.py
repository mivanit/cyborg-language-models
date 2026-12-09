"""Running a list program on windows."""

from __future__ import annotations

import numpy as np
from helpers import native

from cyborg_lm.core.data import Corpus
from cyborg_lm.core.programs.program import Fires, Program, run_program


def test_list_programs_match_strings_not_token_ids(corpus: Corpus):
    """Distinct token IDs with the same spelling produce the same list matches."""
    corpus.vocab.append("a")  # a second token id spelled like an existing one
    corpus.__post_init__()
    corpus.tokens[0, 1] = 4
    program: Program = Program(
        latent=0, kind="lists", family="bigram", tokens=["b"], pairs=[["<START>", "a"]]
    )
    fires: Fires = run_program(program, corpus, np.array([0, 1]), native)
    assert fires.tolist() == [[True, False, True, False], [False, False, True, False]]
