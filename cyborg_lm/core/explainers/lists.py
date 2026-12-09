"""Token-list programs: fire on listed tokens, or listed (previous, current) pairs.

For each latent four lists are fitted: unigram or bigram, with the precision
cutoff chosen in-sample (on fit and tune together) or held out (on tune, after
counting on fit). Either way the final list is rebuilt from fit and tune counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float, Int

from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.programs.program import START, Program

type Keys = Int[np.ndarray, " keys"]
"""Codes of tokens, or of (previous, current) pairs."""

MIN_POSITIVES: int = 2
"""A key needs this many firings to be listed; one firing is an anecdote."""


@dataclass
class Counts:
    """How often each key occurs, and how often the latent fires on it."""

    occurrences: Int[np.ndarray, " keys"]
    positives: Float[np.ndarray, " keys"]


@dataclass
class SplitCounts:
    """Token and pair counts over one set of positions, with its total firings."""

    tokens: Counts
    pairs: Counts
    positives: int


@dataclass(frozen=True)
class Cutoff:
    """A chosen precision threshold, and whether pairs beat tokens alone."""

    score: float
    threshold: float
    uses_pairs: bool = False


@dataclass
class ListData:
    """Token and pair codes at every fit and tune position, shared by all latents.

    Positions run over fit windows then tune windows; the first ``n_fit`` belong
    to fit. ``pair_current`` and ``pair_previous`` give the token codes of each
    distinct pair, with the last code standing for the start of a window.
    """

    rows: Rows
    strings: list[str]
    current: Int[np.ndarray, " positions"]
    pair: Int[np.ndarray, " positions"]
    pair_current: Keys
    pair_previous: Keys
    n_fit: int

    @classmethod
    def build(cls, corpus: Corpus) -> ListData:
        """Encode the fit and tune windows once."""
        rows: Rows = np.concatenate((corpus.rows("fit"), corpus.rows("tune")))
        current: Int[np.ndarray, "windows width"] = corpus.string_codes(rows)
        strings: list[str] = list(corpus.strings_code)
        base: int = len(strings) + 1
        previous: Int[np.ndarray, "windows width"] = np.full_like(current, len(strings))
        previous[:, 1:] = current[:, :-1]
        keys: Keys
        pair: Int[np.ndarray, " positions"]
        keys, pair = np.unique(previous * base + current, return_inverse=True)
        return cls(
            rows=rows,
            strings=[*strings, START],
            current=current.ravel(),
            pair=pair.ravel(),
            pair_current=keys % base,
            pair_previous=keys // base,
            n_fit=len(corpus.rows("fit")) * corpus.width,
        )

    def counts(self, fires: Bool[np.ndarray, " positions"], part: slice) -> SplitCounts:
        """Count keys and firings over a slice of the positions."""
        labels: Bool[np.ndarray, " part"] = fires[part]
        return SplitCounts(
            tokens=Counts(
                np.bincount(self.current[part], minlength=len(self.strings)),
                np.bincount(
                    self.current[part], weights=labels, minlength=len(self.strings)
                ),
            ),
            pairs=Counts(
                np.bincount(self.pair[part], minlength=len(self.pair_current)),
                np.bincount(
                    self.pair[part], weights=labels, minlength=len(self.pair_current)
                ),
            ),
            positives=int(labels.sum()),
        )


def unigram_at(counts: Counts, cutoff: float) -> Keys:
    """Tokens with enough firings whose precision reaches the cutoff."""
    precision: Float[np.ndarray, " keys"] = counts.positives / np.maximum(
        counts.occurrences, 1
    )
    return np.flatnonzero((counts.positives >= MIN_POSITIVES) & (precision >= cutoff))


def unigram_best(counts: Counts, evaluation: Counts, total: int) -> Cutoff:
    """Find the precision cutoff whose token list has the best F1 on ``evaluation``.

    Tokens are ranked by precision in ``counts``; each prefix of the ranking is
    a candidate list. A cutoff admits every token tied at it, so a prefix that
    splits a tie is not a list any cutoff can produce and is skipped.
    """
    keys: Keys = np.flatnonzero(counts.positives >= MIN_POSITIVES)
    if not len(keys) or not total:
        return Cutoff(0.0, float("inf"))
    precision: Float[np.ndarray, " keys"] = (
        counts.positives[keys] / counts.occurrences[keys]
    )
    order: Keys = np.lexsort((keys, -precision))
    keys, precision = keys[order], precision[order]
    scores: Float[np.ndarray, " keys"] = (
        2
        * np.cumsum(evaluation.positives[keys])
        / (np.cumsum(evaluation.occurrences[keys]) + total)
    )
    scores[np.r_[precision[1:] == precision[:-1], False]] = -1
    best: int = int(scores.argmax())
    below: float = float(precision[best + 1]) if best + 1 < len(keys) else 0.0
    return Cutoff(float(scores[best]), (float(precision[best]) + below) / 2)


def pairs_at(
    tokens: Counts, pairs: Counts, pair_current: Keys, cutoff: float
) -> tuple[Keys, Keys]:
    """Choose, token by token, between listing the token and listing its pairs.

    A key's gain at a cutoff is ``positives - cutoff * occurrences``: positive
    when its precision beats the cutoff. A token is listed whole when its gain
    is at least what its profitable pairs would earn, after discounting the
    pairs by the share of its occurrences in pairs seen only once (pairs that
    will mostly be new on fresh text) and charging one unit per extra pair
    stored. Otherwise its profitable pairs are listed.
    """
    seen_tokens: Keys = np.flatnonzero(tokens.positives >= MIN_POSITIVES)
    seen_pairs: Keys = np.flatnonzero(pairs.positives >= MIN_POSITIVES)
    n_tokens: int = len(tokens.occurrences)
    gain: Float[np.ndarray, " pairs"] = (
        pairs.positives[seen_pairs] - cutoff * pairs.occurrences[seen_pairs]
    )
    current: Keys = pair_current[seen_pairs]
    pair_value: Float[np.ndarray, " tokens"] = np.bincount(
        current, weights=np.maximum(gain, 0), minlength=n_tokens
    )
    pair_count: Float[np.ndarray, " tokens"] = np.bincount(
        current, weights=gain > 0, minlength=n_tokens
    )
    unseen: Float[np.ndarray, " tokens"] = np.bincount(
        pair_current, weights=pairs.occurrences == 1, minlength=n_tokens
    ) / np.maximum(tokens.occurrences, 1)
    token_gain: Float[np.ndarray, " seen"] = (
        tokens.positives[seen_tokens] - cutoff * tokens.occurrences[seen_tokens]
    )
    pairs_worth: Float[np.ndarray, " seen"] = (1 - unseen[seen_tokens]) * pair_value[
        seen_tokens
    ] - np.maximum(pair_count[seen_tokens] - 1, 0)
    whole: Keys = seen_tokens[(token_gain > 0) & (token_gain >= pairs_worth)]
    return whole, seen_pairs[(gain > 0) & ~np.isin(current, whole)]


PAIR_SWEEP: tuple[float, ...] = (0.5, 0.7, 0.85, 1.2, 1.4, 2.0)
"""Multiples of half the unigram F1 tried as cutoffs after the fixed-point steps."""


def choose_cutoff(
    fit: SplitCounts, evaluation: SplitCounts, pair_current: Keys, allow_pairs: bool
) -> Cutoff:
    """Pick a cutoff by F1 on ``evaluation``, counting keys on ``fit``.

    The best list has every key whose precision exceeds half the list's own F1,
    so the pair search iterates ``cutoff = F1 / 2`` four times from the unigram
    answer, then tries a fixed sweep around it. Pairs are used only if some
    cutoff beats the unigram list.
    """
    chosen: Cutoff = unigram_best(fit.tokens, evaluation.tokens, evaluation.positives)
    if not allow_pairs or chosen.score <= 0:
        return chosen
    baseline: float = chosen.score
    cutoff: float = baseline / 2
    step: int
    for step in range(4 + len(PAIR_SWEEP)):
        if step >= 4:
            cutoff = baseline / 2 * PAIR_SWEEP[step - 4]
        tokens: Keys
        pairs: Keys
        tokens, pairs = pairs_at(fit.tokens, fit.pairs, pair_current, cutoff)
        caught: float = float(
            evaluation.tokens.positives[tokens].sum()
            + evaluation.pairs.positives[pairs].sum()
        )
        marked: int = int(
            evaluation.tokens.occurrences[tokens].sum()
            + evaluation.pairs.occurrences[pairs].sum()
        )
        denominator: int = marked + evaluation.positives
        score: float = 2 * caught / denominator if denominator else 0.0
        if score > chosen.score:
            chosen = Cutoff(score, cutoff, uses_pairs=True)
        cutoff = score / 2
    return chosen


def fit_lists(
    data: ListData, fires: Bool[np.ndarray, " positions"], latent: int
) -> list[Program]:
    """Fit the four list programs for one latent.

    ``fires`` says whether the latent fires at each position of ``data``. The
    held-out variants choose their cutoff on tune from fit counts; the in-sample
    variants choose it on everything. No other fold is touched.
    """
    everything: SplitCounts = data.counts(fires, slice(None))
    programs: list[Program] = []
    variant: str
    for variant in ("insample", "heldout"):
        heldout: bool = variant == "heldout"
        counted: SplitCounts = (
            data.counts(fires, slice(0, data.n_fit)) if heldout else everything
        )
        judged: SplitCounts = (
            data.counts(fires, slice(data.n_fit, None)) if heldout else everything
        )
        family: str
        for family in ("unigram", "bigram"):
            choice: Cutoff = choose_cutoff(
                counted, judged, data.pair_current, allow_pairs=family == "bigram"
            )
            tokens: Keys = np.array([], dtype=np.int64)
            pairs: Keys = np.array([], dtype=np.int64)
            if choice.score > 0 and choice.uses_pairs:
                tokens, pairs = pairs_at(
                    everything.tokens,
                    everything.pairs,
                    data.pair_current,
                    choice.threshold,
                )
            elif choice.score > 0:
                tokens = unigram_at(everything.tokens, choice.threshold)
            programs.append(
                Program(
                    latent=latent,
                    kind="lists",
                    family=family,
                    variant=variant,
                    tokens=sorted(data.strings[key] for key in tokens),
                    pairs=sorted(
                        [
                            data.strings[data.pair_previous[key]],
                            data.strings[data.pair_current[key]],
                        ]
                        for key in pairs
                    ),
                )
            )
    return programs
