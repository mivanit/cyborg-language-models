"""Paired replacement statistics, the learning-rate choice and the explanation table."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from jaxtyping import Float

from cyborg_lm.clm.results import (
    ExplanationReport,
    Interval,
    LanguageReport,
    LanguageSummary,
    choose_lr,
    explanation_report,
    interval,
    language_report,
)
from cyborg_lm.core.config import FoldName
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.replacement.evaluate import Evaluation

KL: list[float] = [0.5, 0.25, 0.75, 1.5, 0.125, 0.375, 1.0, 0.625, 2.0, 0.875, 0.0625]
OTHER: list[float] = [0.25, 0.375, 0.5, 1.0, 0.25, 0.125, 0.75, 0.5, 1.5, 1.0, 0.0625]
DOCS: list[int] = [0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 4, 4]
"""Twelve windows over five documents; every loss is exact in float32."""


def evaluation(
    kl: list[float], docs: list[int], fold: FoldName = "lm_test"
) -> Evaluation:
    """A run as the core saves it: float32 losses, cross-entropy three above KL."""
    losses: Float[np.ndarray, " windows"] = np.array(kl, dtype=np.float32)
    return Evaluation(
        fold=fold,
        docs=np.array(docs),
        ce=losses + 3,
        kl=losses,
        clean_ce=np.full(len(kl), 3, dtype=np.float32),
    )


def program(latent: int, family: str, wf1: float) -> Program:
    """A selected program with a test score."""
    return Program(latent=latent, kind="lists", family=family, wf1={"test": wf1})


def test_interval_on_a_sample_worked_by_hand():
    """Mean 3; document sums about it are -3, 0 and 3, so se = sqrt(3/2 * 18) / 4."""
    found: Interval = interval(np.array([1.0, 2.0, 3.0, 6.0]), np.array([0, 0, 1, 2]))
    assert (found.mean, found.documents, found.windows) == (3.0, 3, 4)
    assert found.se == pytest.approx(27**0.5 / 4, rel=1e-15)


def test_one_window_per_document_gives_the_usual_standard_error():
    """With singleton clusters the estimator is the sample deviation over root n."""
    values: Float[np.ndarray, " windows"] = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    found: Interval = interval(values, np.arange(5))
    assert found.se == pytest.approx(values.std(ddof=1) / 5**0.5, rel=1e-15)
    assert interval(np.array([1.0, 2.0]), np.array([0, 1])).se == 0.5


def test_a_single_document_has_no_standard_error():
    """One cluster cannot show spread between clusters."""
    found: Interval = interval(np.array([1.0, 2.0]), np.array([7, 7]))
    assert (found.mean, found.se, found.documents) == (1.5, None, 1)
    assert found.text() == "1.5000"


def test_intervals_equal_the_old_implementation():
    """The expected numbers were printed by the implementation this one replaced."""
    # Computed there on KL + [1.25] and OTHER + [0.75] with DOCS. The port
    # equalled the old module bit for bit; the tolerance only allows for
    # another platform's summation.
    runs: dict[str, Evaluation] = {
        "base": evaluation(KL + [1.25], DOCS),
        "other": evaluation(OTHER + [0.75], DOCS),
    }
    report: LanguageReport = language_report(runs, "base")
    base: Interval = report.arms["base"].kl
    gain: Interval = report.arms["other"].kl_gain
    assert (base.documents, base.windows) == (5, 12)
    assert base.mean == pytest.approx(0.7760416666666666, rel=1e-12)
    assert base.se == pytest.approx(0.1575003621678241, rel=1e-12)
    assert gain.mean == pytest.approx(0.1875, rel=1e-12)
    assert gain.se == pytest.approx(0.021788021524324883, rel=1e-12)
    assert report.arms["other"].fractional_gain == pytest.approx(
        0.1875 / 0.7760416666666666, rel=1e-12
    )
    assert report.arms["base"].ce.se == pytest.approx(base.se, rel=1e-12)


def test_a_constant_paired_difference_has_zero_width():
    """Every window improves by a quarter, so the gain is known exactly."""
    docs: list[int] = [0, 0, 1]
    runs: dict[str, Evaluation] = {
        "base": evaluation([0.5, 0.75, 1.0], docs),
        "new": evaluation([0.25, 0.5, 0.75], docs),
    }
    report: LanguageReport = language_report(runs, "base")
    new: LanguageSummary = report.arms["new"]
    assert (new.kl_gain.mean, new.kl_gain.se) == (0.25, 0.0)
    assert new.fractional_gain == pytest.approx(1 / 3)
    assert new.kl.mean == 0.5 and new.ce.mean == 3.5
    assert new.kl.se is not None and new.kl.se > 0
    base: LanguageSummary = report.arms["base"]
    assert (base.kl_gain.mean, base.kl_gain.se, base.fractional_gain) == (0.0, 0.0, 0.0)
    assert (report.baseline, report.fold) == ("base", "lm_test")


def test_the_gain_is_differenced_in_float64():
    """Float32 losses are widened before subtracting, as the old lists were."""
    docs: list[int] = [0, 1]
    runs: dict[str, Evaluation] = {
        "base": evaluation([0.1, 1e-9], docs),
        "new": evaluation([0.1, 3e-9], docs),
    }
    gain: Interval = language_report(runs, "base").arms["new"].kl_gain
    expected: float = (float(np.float32(1e-9)) - float(np.float32(3e-9))) / 2
    assert gain.mean == expected


def test_runs_on_other_windows_are_refused():
    """A paired difference needs the same fold and the same documents in order."""
    base: Evaluation = evaluation([0.5, 0.75, 1.0], [0, 0, 1])
    with pytest.raises(AssertionError, match="same windows"):
        language_report(
            {"base": base, "new": evaluation([0.5, 0.75, 1.0], [0, 1, 0])}, "base"
        )
    with pytest.raises(AssertionError, match="same windows"):
        language_report(
            {"base": base, "new": evaluation([0.5, 0.75, 1.0], [0, 0, 1], "dev")},
            "base",
        )


@pytest.mark.parametrize("suffix", [".json", ".zanj"])
def test_a_language_report_reads_back_with_its_intervals(tmp_path: Path, suffix: str):
    """Saved reports restore nested summaries and intervals as records."""
    runs: dict[str, Evaluation] = {
        "base": evaluation([0.5, 0.75, 1.0], [0, 0, 1]),
        "new": evaluation([0.25, 0.5, 0.75], [0, 0, 1]),
    }
    report: LanguageReport = language_report(runs, "base")
    report.save(tmp_path / f"language{suffix}")
    loaded: LanguageReport = LanguageReport.read(tmp_path / f"language{suffix}")
    assert isinstance(loaded.arms["new"].kl_gain, Interval)
    assert loaded.arms["new"].kl_gain.mean == 0.25
    assert loaded.markdown() == report.markdown()


def test_the_language_table_has_a_row_per_run():
    """Each cell is a mean with its standard error; the baseline gains nothing."""
    runs: dict[str, Evaluation] = {
        "base": evaluation([0.5, 0.75, 1.0], [0, 0, 1]),
        "new": evaluation([0.25, 0.5, 0.75], [0, 0, 1]),
    }
    lines: list[str] = language_report(runs, "base").markdown().splitlines()
    assert lines[0] == "## Replacement on lm_test, paired with base"
    assert lines[2] == "| run | KL | CE | KL gain | share of baseline KL |"
    assert lines[4].startswith("| base | 0.7500 ± ")
    assert lines[4].endswith("| 0.0000 ± 0.0000 | 0.000 |")
    assert lines[5].endswith("| 0.2500 ± 0.0000 | 0.333 |")
    assert len(lines) == 6


def test_the_learning_rate_with_the_lowest_dev_kl_wins():
    """Mean KL over the dev windows decides, not any single window."""
    docs: list[int] = [0, 1]
    runs: dict[float, Evaluation] = {
        0.003: evaluation([0.125, 1.0], docs, "dev"),
        0.001: evaluation([0.5, 0.5], docs, "dev"),
        0.0003: evaluation([0.75, 0.5], docs, "dev"),
    }
    assert choose_lr(runs) == 0.001


def test_a_tie_on_dev_goes_to_the_smaller_rate_in_either_order():
    """The order the runs are given in must not settle a tie."""
    docs: list[int] = [0, 1]
    high: Evaluation = evaluation([0.25, 0.75], docs, "dev")
    low: Evaluation = evaluation([0.75, 0.25], docs, "dev")
    worse: Evaluation = evaluation([1.0, 1.0], docs, "dev")
    assert choose_lr({0.003: high, 0.0003: low, 0.001: worse}) == 0.0003
    assert choose_lr({0.0003: low, 0.001: worse, 0.003: high}) == 0.0003


def test_a_learning_rate_is_not_chosen_on_test_or_on_unpaired_runs():
    """Only dev evaluations of the same windows can select a run."""
    docs: list[int] = [0, 1]
    with pytest.raises(AssertionError, match="dev only"):
        choose_lr(
            {0.003: evaluation([0.5, 0.5], docs), 0.001: evaluation(KL[:2], docs)}
        )
    with pytest.raises(AssertionError, match="same windows"):
        choose_lr(
            {
                0.003: evaluation([0.5, 0.5], docs, "dev"),
                0.001: evaluation([0.5, 0.5], [0, 0], "dev"),
            }
        )


def explanations() -> ExplanationReport:
    """Four programs in two families over six latents, two of them too rare."""
    programs: list[Program] = [
        program(0, "unigram", 0.95),
        program(1, "unigram", 0.5),
        program(2, "llm", 0.6),
        program(3, "llm", 0.99),
    ]
    rates: Float[np.ndarray, " latents"] = np.array([0.5, 0.2, 1e-4, 1e-5, 0.3, 0.0])
    return explanation_report(programs, "test", rates, 1e-4)


def test_explanation_shares_are_of_every_latent_that_fires_enough():
    """Latent 3 is too rare to count; latent 4 has no program and scores zero."""
    report: ExplanationReport = explanations()
    assert (report.latents, report.fold, report.min_rate) == (4, "test", 1e-4)
    assert report.overall.selected == 3
    # A score equal to a cut is not above it: latent 1 scores exactly 0.5.
    assert report.overall.shares == {
        "0.1": 0.75,
        "0.3": 0.75,
        "0.5": 0.5,
        "0.7": 0.25,
        "0.9": 0.25,
    }
    assert list(report.families) == ["llm", "unigram"]
    assert report.families["unigram"].selected == 2
    assert report.families["unigram"].shares == {
        "0.1": 0.5,
        "0.3": 0.5,
        "0.5": 0.25,
        "0.7": 0.25,
        "0.9": 0.25,
    }
    assert report.families["llm"].selected == 1
    assert report.families["llm"].shares == {
        "0.1": 0.25,
        "0.3": 0.25,
        "0.5": 0.25,
        "0.7": 0.0,
        "0.9": 0.0,
    }


def test_two_programs_for_one_latent_are_refused():
    """The table is about selected programs: one per latent."""
    programs: list[Program] = [program(0, "unigram", 0.9), program(0, "llm", 0.8)]
    with pytest.raises(AssertionError, match="more than one program"):
        explanation_report(programs, "test", np.array([0.5]), 1e-4)


@pytest.mark.parametrize("suffix", [".json", ".zanj"])
def test_an_explanation_report_reads_back_and_renders(tmp_path: Path, suffix: str):
    """Saved tables restore their rows, and the markdown lists all, then families."""
    report: ExplanationReport = explanations()
    report.save(tmp_path / f"explanations{suffix}")
    loaded: ExplanationReport = ExplanationReport.read(
        tmp_path / f"explanations{suffix}"
    )
    assert loaded.serialize() == report.serialize()
    lines: list[str] = loaded.markdown().splitlines()
    assert lines[0] == "## Share of latents with wF1 above each cut on test"
    assert lines[2].startswith("Of 4 latents firing on at least 0.0001 of census")
    assert lines[4] == "| family | programs | > 0.1 | > 0.3 | > 0.5 | > 0.7 | > 0.9 |"
    assert lines[6:] == [
        "| all | 3 | 0.750 | 0.750 | 0.500 | 0.250 | 0.250 |",
        "| llm | 1 | 0.250 | 0.250 | 0.250 | 0.000 | 0.000 |",
        "| unigram | 2 | 0.500 | 0.500 | 0.250 | 0.250 | 0.250 |",
    ]
