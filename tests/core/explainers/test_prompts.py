"""What a program writer is shown."""

from __future__ import annotations

import numpy as np
from helpers import LLM, ONLY_B, native

from cyborg_lm.core.collect import Acts
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.explainers.prompts import FeaturePrompt


def test_prompts_show_fit_examples_and_mistakes(corpus: Corpus, acts: Acts):
    """Prompts expose fit activations and identify the program's missed positives."""
    prompt: FeaturePrompt = FeaturePrompt.build(corpus, acts, 0, LLM)
    first: str = prompt.initial()
    assert 'Active("b", bin=10)' in first and '"b" = "fires 2 of 2 times"' in first
    assert "tokens_active = 4" in first and first == prompt.initial()
    fires: np.ndarray = native(ONLY_B, corpus.strings(corpus.rows("fit")))
    feedback: str = prompt.feedback(fires, turn=0)
    assert 'FalseNegative("a", bin=10)' in feedback and "recall = 0.500" in feedback
