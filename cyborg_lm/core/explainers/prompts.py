"""What a program writer is shown: firing examples first, then its own mistakes.

The templates in ``prompts/`` are the paper's, unchanged. Everything shown comes
from the fit fold and the census counts; tune, val and test never enter a prompt.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from jaxtyping import Bool, Int
from jinja2 import Environment, PackageLoader, StrictUndefined

from cyborg_lm.core.collect import N_BINS, Acts, Dense
from cyborg_lm.core.config import LLMConfig
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.programs.program import Fires
from cyborg_lm.core.programs.score import Metrics, metrics

LEVELS: tuple[int, ...] = (0, 3, 6)
"""Feedback reports scores for all firings, and for those above bins 3 and 6."""

TEMPLATE_SETTINGS: dict[str, Any] = {
    "show_fulltext": False,
    "format_mode": "full",
    "activation_format": "bin",
    "prompt_target": "levels",
    "n_bins": N_BINS,
    "eval_label_levels": list(LEVELS),
}
"""The one prompt variant the paper used, of the several the templates can render."""

type Mistake = Literal["fp", "fn"]
type Outcome = Literal["fp", "fn", "tp", "tn"]


@dataclass
class PromptToken:
    """A token of an example window with the latent's activation on it."""

    token: str
    active_bool: bool
    active_float: float
    active_bin: int


@dataclass
class ErrorToken:
    """A token of a feedback window: what the program said, and what was true."""

    token: str
    predicted: bool
    actual: bool
    activation: float


@dataclass
class TokenFrequency:
    """How often the latent fires on a token, out of the token's occurrences."""

    token: str
    fires: int
    occurs: int


@dataclass
class FiringStats:
    """Census firing counts, shown so the examples do not suggest a higher rate."""

    tokens_total: int
    tokens_active: int
    bins: list[int]
    windows_shown: int
    firings_shown: int

    @property
    def firing_rate(self) -> float:
        """Share of census tokens on which the latent fires."""
        return self.tokens_active / self.tokens_total

    @property
    def one_in(self) -> int | None:
        """The firing rate as "one token in N"."""
        return (
            round(self.tokens_total / self.tokens_active)
            if self.tokens_active
            else None
        )


@dataclass
class LevelFeedback:
    """One row of the score table, under the names the template uses."""

    precision: float
    recall: float
    f1: float
    recall_w: float
    wf1: float
    n_positive: int
    n_predicted: int
    n_tp: int


@dataclass
class BinCounts:
    """Firings caught, and firings in total, in each strength bin from 1 to 10."""

    caught: list[int]
    total: list[int]


@dataclass
class ProgramFeedback:
    """Scores at each level and coverage by strength bin for one fit pass."""

    levels: dict[int, LevelFeedback]
    by_bin: BinCounts
    key: str = "wf1"

    @property
    def score(self) -> float:
        """The number a turn is judged by: wF1 over all firings."""
        return self.levels[0].wf1


@dataclass
class ErrorCoverage:
    """How much of one kind of mistake the displayed windows account for."""

    shown: int
    total: int
    windows: int


def activation_bin(value: float, scale: float, n_bins: int = N_BINS) -> int:
    """Strength bin of one activation, as the templates compute it."""
    if scale <= 0 or value <= 0:
        return 0
    return min(n_bins, max(0, math.ceil(value * n_bins / scale)))


def render(template: str, context: dict[str, Any]) -> str:
    """Render one of the bundled templates."""
    environment: Environment = Environment(
        loader=PackageLoader("cyborg_lm.core.explainers", ""),
        keep_trailing_newline=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return environment.get_template(f"prompts/{template}.md.jinja2").render(
        activation_bin=activation_bin, **context
    )


def display(token: str) -> str:
    """Show a token with real spaces in place of the tokenizer's marker."""
    return token.replace("▁", " ")


@dataclass
class FeaturePrompt:
    """One latent's fit windows and census counts, and the prompts built from them."""

    latent: int
    tokens: list[list[str]]
    values: Dense
    scale: float
    census_active: int
    census_bins: list[int]
    census_positions: int
    config: LLMConfig

    @classmethod
    def build(
        cls, corpus: Corpus, acts: Acts, latent: int, config: LLMConfig
    ) -> FeaturePrompt:
        """Gather what the prompts for one latent may show."""
        rows: Int[np.ndarray, " rows"] = corpus.rows("fit")
        return cls(
            latent=latent,
            tokens=corpus.strings(rows),
            values=acts.dense(latent, rows),
            scale=float(acts.scales[latent]),
            census_active=int(acts.census_active[latent]),
            census_bins=acts.census_bins[latent].tolist(),
            census_positions=acts.census_positions,
            config=config,
        )

    @property
    def varied(self) -> Bool[np.ndarray, " windows"]:
        """Windows that are not one token repeated: boilerplate teaches little."""
        return np.array([len(set(row)) >= 0.25 * len(row) for row in self.tokens])

    def example_rows(self, attempt: int) -> tuple[list[int], list[int]]:
        """Choose strong and weak example windows.

        Half the strong examples are drawn from the windows with the highest
        peaks and the rest from all other firing windows, so the prompt shows
        both the latent's clearest cases and its ordinary ones. Weak examples
        peak in the bottom three bins. ``attempt`` redraws after a refusal.
        """
        seed: list[int] = [
            self.config.seed,
            self.latent,
            0,
            *([attempt] if attempt else []),
        ]
        rng: np.random.Generator = np.random.default_rng(seed)
        peak: np.ndarray = self.values.max(axis=1)
        firing: Int[np.ndarray, " firing"] = np.flatnonzero((peak > 0) & self.varied)
        by_peak: Int[np.ndarray, " firing"] = firing[
            np.argsort(-peak[firing], kind="stable")
        ]
        k: int = self.config.examples
        top: Int[np.ndarray, " top"] = by_peak[: 2 * k]
        rest: Int[np.ndarray, " rest"] = by_peak[2 * k :]
        n_top: int = min(math.ceil(k / 2), len(top))
        chosen: list[int] = rng.choice(top, n_top, replace=False).tolist()
        chosen += rng.choice(rest, min(k - n_top, len(rest)), replace=False).tolist()
        if len(chosen) < k:
            # Too few varied windows: top up from the leftovers, then repetitive ones.
            dull: Int[np.ndarray, " dull"] = np.flatnonzero((peak > 0) & ~self.varied)
            dull = dull[np.argsort(-peak[dull], kind="stable")]
            spare: list[int] = [int(i) for i in top if i not in chosen] + dull.tolist()
            chosen += spare[: k - len(chosen)]
        weak: Bool[np.ndarray, " windows"] = (
            (peak > 0) & (peak <= self.scale * 3 / N_BINS) & self.varied
        )
        weak[chosen] = False
        pool: Int[np.ndarray, " weak"] = np.flatnonzero(weak)
        rng = np.random.default_rng([*seed, 11])
        n_weak: int = min(self.config.weak_examples, len(pool))
        return sorted(chosen), sorted(rng.choice(pool, n_weak, replace=False).tolist())

    def examples(self, rows: list[int]) -> list[list[PromptToken]]:
        """Example windows with each token's activation and bin."""
        return [
            [
                PromptToken(
                    token=display(token),
                    active_bool=bool(value > 0),
                    active_float=float(value),
                    active_bin=activation_bin(float(value), self.scale),
                )
                for token, value in zip(self.tokens[row], self.values[row], strict=True)
            ]
            for row in rows
        ]

    def lexicon(self) -> list[TokenFrequency]:
        """The tokens the latent fires on most, with how often each occurs."""
        occurs: Counter[str] = Counter(display(t) for row in self.tokens for t in row)
        fires: Counter[str] = Counter(
            display(token)
            for row, values in zip(self.tokens, self.values, strict=True)
            for token, value in zip(row, values, strict=True)
            if value > 0
        )
        return [
            TokenFrequency(token=token, fires=count, occurs=occurs[token])
            for token, count in fires.most_common(self.config.lexicon_rows)
        ]

    def initial(self, attempt: int = 0) -> str:
        """The first message: the task, firing statistics, lexicon and examples."""
        chosen: list[int]
        weak: list[int]
        chosen, weak = self.example_rows(attempt)
        stats: FiringStats = FiringStats(
            tokens_total=self.census_positions,
            tokens_active=self.census_active,
            bins=self.census_bins,
            windows_shown=len(chosen),
            firings_shown=int((self.values[chosen] > 0).sum()),
        )
        return render(
            "explain_feature_lexicon",
            {
                "cfg": TEMPLATE_SETTINGS,
                "examples": self.examples(chosen),
                "weak_examples": self.examples(weak),
                "token_table": self.lexicon(),
                "firing_stats": stats,
            },
        )

    def error_rows(
        self, fires: Fires, turn: int, attempt: int
    ) -> tuple[dict[Outcome, list[int]], dict[Mistake, ErrorCoverage]]:
        """Choose the windows that show a program its mistakes.

        For false positives and false negatives: the three windows with the
        most, plus one more drawn with probability proportional to its count, so
        feedback is not only about the worst cases. For true positives, one
        window drawn the same way. Repetitive windows are used only when no
        varied window has the mistake.
        """
        rng: np.random.Generator = np.random.default_rng(
            [self.latent, 0, turn, *([attempt] if attempt else [])]
        )
        actual: Fires = self.values > 0
        counts: dict[Outcome, Int[np.ndarray, " windows"]] = {
            "fp": (fires & ~actual).sum(1),
            "fn": (~fires & actual).sum(1),
            "tp": (fires & actual).sum(1),
        }
        rows: dict[Outcome, list[int]] = {"tn": []}
        outcome: Outcome
        total: Int[np.ndarray, " windows"]
        for outcome, total in counts.items():
            kept: Int[np.ndarray, " windows"] = total * self.varied
            if not kept.any():
                kept = total
            n_worst: int = 0 if outcome == "tp" else 3
            chosen: list[int] = [
                int(i)
                for i in np.argsort(-kept, kind="stable")[:n_worst]
                if kept[i] > 0
            ]
            rest: Int[np.ndarray, " rest"] = np.setdiff1d(np.flatnonzero(kept), chosen)
            if len(rest):
                chosen += rng.choice(
                    rest, 1, replace=False, p=kept[rest] / kept[rest].sum()
                ).tolist()
            rows[outcome] = chosen
        coverage: dict[Mistake, ErrorCoverage] = {
            mistake: ErrorCoverage(
                shown=int(counts[mistake][rows[mistake]].sum()),
                total=int(counts[mistake].sum()),
                windows=int((counts[mistake] > 0).sum()),
            )
            for mistake in ("fp", "fn")
        }
        return rows, coverage

    def program_feedback(self, fires: Fires) -> ProgramFeedback:
        """Score the program's fit predictions at each level and by strength bin."""
        actual: Fires = self.values > 0
        bins: np.ndarray = np.where(
            actual, np.clip(np.ceil(self.values * N_BINS / self.scale), 1, N_BINS), 0
        ).astype(np.int64)
        levels: dict[int, LevelFeedback] = {}
        level: int
        for level in LEVELS:
            measured: Metrics = metrics(bins > level, fires, bins)
            levels[level] = LevelFeedback(
                precision=measured.precision,
                recall=measured.recall,
                f1=measured.f1,
                recall_w=measured.weighted_recall,
                wf1=measured.wf1,
                n_positive=measured.positive,
                n_predicted=measured.predicted,
                n_tp=measured.tp,
            )
        by_bin: BinCounts = BinCounts(
            caught=np.bincount(bins[actual & fires], minlength=N_BINS + 1)[1:].tolist(),
            total=np.bincount(bins[actual], minlength=N_BINS + 1)[1:].tolist(),
        )
        return ProgramFeedback(levels=levels, by_bin=by_bin)

    def feedback(self, fires: Fires, turn: int, attempt: int = 0) -> str:
        """A later message: the program's fit scores and windows showing its mistakes."""
        rows: dict[Outcome, list[int]]
        coverage: dict[Mistake, ErrorCoverage]
        rows, coverage = self.error_rows(fires, turn, attempt)
        errors: dict[Outcome, list[list[ErrorToken]]] = {
            outcome: [
                [
                    ErrorToken(
                        token=display(token),
                        predicted=bool(predicted),
                        actual=bool(value > 0),
                        activation=float(value),
                    )
                    for token, predicted, value in zip(
                        self.tokens[row], fires[row], self.values[row], strict=True
                    )
                ]
                for row in chosen
            ]
            for outcome, chosen in rows.items()
        }
        return render(
            "refine_feature_turn",
            {
                "target": "levels",
                "n_bins": N_BINS,
                "activation_format": "bin",
                "scale": self.scale,
                "levels": list(LEVELS),
                "feedback": self.program_feedback(fires),
                "coverage": coverage,
                "errors": errors,
            },
        )
