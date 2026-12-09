"""The paper's result statistics: paired replacement losses and explanation shares.

Replacement runs are compared window for window. Every run is measured on the
same windows, so the difference between two runs is known far more precisely
than either run's own loss. Windows cut from one document are not independent,
so every standard error is clustered by document.

Explanations are summarised as the share of latents whose program scores above
each wF1 cut, over the latents that fire often enough to be worth counting.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float, Int
from muutils.json_serialize import serializable_dataclass, serializable_field

from cyborg_lm.core.config import FoldName
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.programs.score import F1_CUTS, share_above
from cyborg_lm.core.records import Record
from cyborg_lm.core.replacement.evaluate import Evaluation


@serializable_dataclass
class Interval(Record):
    """A mean over windows and its standard error clustered by document.

    ``se`` is ``None`` when every window comes from one document: a single
    cluster says nothing about the spread between clusters.
    """

    mean: float
    se: float | None
    documents: int
    windows: int

    def text(self) -> str:
        """The mean, followed by the standard error when there is one."""
        if self.se is None:
            return f"{self.mean:.4f}"
        return f"{self.mean:.4f} ± {self.se:.4f}"


def interval(
    values: Float[np.ndarray, " windows"], docs: Int[np.ndarray, " windows"]
) -> Interval:
    """Mean of per-window values, with a cluster-robust standard error.

    The variance of the mean is ``G / (G - 1) * sum_g S_g ** 2 / n ** 2``, where
    ``S_g`` sums document ``g``'s values less the overall mean, ``G`` counts
    documents and ``n`` windows. With one window per document this is the usual
    standard error of a mean. It measures spread across documents, not across
    training seeds. Everything is computed in float64, in this order: the
    paper's numbers were made this way.
    """
    observations: Float[np.ndarray, " windows"] = np.asarray(values, dtype=np.float64)
    document_ids: Int[np.ndarray, " windows"] = np.asarray(docs, dtype=np.int64)
    groups: list[Float[np.ndarray, " document_windows"]] = [
        observations[document_ids == d] for d in np.unique(document_ids)
    ]
    mean: float = float(observations.mean())
    se: float | None = None
    if len(groups) > 1:
        spread: float = sum((g - mean).sum() ** 2 for g in groups)
        se = float(
            np.sqrt(len(groups) / (len(groups) - 1) * spread) / len(observations)
        )
    return Interval(mean=mean, se=se, documents=len(groups), windows=len(observations))


@serializable_dataclass
class LanguageSummary(Record):
    """One run's losses, and how much KL it saves over the baseline run.

    ``kl_gain`` is the baseline's KL minus this run's, window by window, so a
    positive gain is an improvement. ``fractional_gain`` is its mean as a share
    of the baseline's mean KL.
    """

    kl: Interval = serializable_field(deserialize_fn=Interval.load)
    ce: Interval = serializable_field(deserialize_fn=Interval.load)
    kl_gain: Interval = serializable_field(deserialize_fn=Interval.load)
    fractional_gain: float


@serializable_dataclass
class LanguageReport(Record):
    """Every run on one fold, each paired with the run named as baseline."""

    baseline: str
    fold: FoldName
    arms: dict[str, LanguageSummary] = serializable_field(
        deserialize_fn=lambda arms: {
            name: LanguageSummary.load(arm) for name, arm in arms.items()
        }
    )

    def markdown(self) -> str:
        """The runs as a table: one row per run, mean ± standard error."""
        lines: list[str] = [
            f"## Replacement on {self.fold}, paired with {self.baseline}",
            "",
            "| run | KL | CE | KL gain | share of baseline KL |",
            "|---|---|---|---|---|",
        ]
        name: str
        arm: LanguageSummary
        for name, arm in self.arms.items():
            lines.append(
                f"| {name} | {arm.kl.text()} | {arm.ce.text()} "
                f"| {arm.kl_gain.text()} | {arm.fractional_gain:.3f} |"
            )
        return "\n".join(lines) + "\n"


def check_paired(runs: list[Evaluation]) -> None:
    """Fail unless every run measured the same fold on the same windows.

    An ``Evaluation`` records each window's document, not the window itself,
    so equal documents in equal order is what can be checked.
    """
    first: Evaluation = runs[0]
    run: Evaluation
    for run in runs:
        assert run.fold == first.fold and np.array_equal(run.docs, first.docs), (
            "runs were not measured on the same windows"
        )


def language_report(runs: dict[str, Evaluation], baseline: str) -> LanguageReport:
    """Summarise each run and its paired difference from ``runs[baseline]``."""
    check_paired(list(runs.values()))
    base: Evaluation = runs[baseline]
    base_kl: Float[np.ndarray, " windows"] = base.kl.astype(np.float64)
    arms: dict[str, LanguageSummary] = {}
    name: str
    run: Evaluation
    for name, run in runs.items():
        gain: Interval = interval(base_kl - run.kl, run.docs)
        arms[name] = LanguageSummary(
            kl=interval(run.kl, run.docs),
            ce=interval(run.ce, run.docs),
            kl_gain=gain,
            fractional_gain=gain.mean / float(base_kl.mean()),
        )
    return LanguageReport(baseline=baseline, fold=base.fold, arms=arms)


def choose_lr(runs: dict[float, Evaluation]) -> float:
    """The learning rate whose run has the lowest mean KL on the dev fold.

    An exact tie goes to the smaller rate, whatever order the runs come in.
    """
    check_paired(list(runs.values()))
    assert all(run.fold == "dev" for run in runs.values()), "choose on dev only"
    return min(runs, key=lambda lr: (sum(runs[lr].kl.tolist()) / len(runs[lr].kl), lr))


@serializable_dataclass
class ExplanationRow(Record):
    """How many counted latents have a program here, and the share above each cut.

    ``shares`` is keyed by the cut as text, so that it survives JSON.
    """

    selected: int
    shares: dict[str, float]


@serializable_dataclass
class ExplanationReport(Record):
    """Share of latents with wF1 above each cut on one fold, whole and by family.

    ``latents`` is the denominator of every share: the latents firing on at
    least ``min_rate`` of census tokens. A family's shares are of all those
    latents, not of its own programs, so the families add up to ``overall``.
    """

    fold: str
    min_rate: float
    latents: int
    overall: ExplanationRow = serializable_field(deserialize_fn=ExplanationRow.load)
    families: dict[str, ExplanationRow] = serializable_field(
        deserialize_fn=lambda rows: {
            family: ExplanationRow.load(row) for family, row in rows.items()
        }
    )

    def markdown(self) -> str:
        """The shares as a table: all programs first, then one row per family."""
        lines: list[str] = [
            f"## Share of latents with wF1 above each cut on {self.fold}",
            "",
            f"Of {self.latents} latents firing on at least {self.min_rate:g} of"
            " census tokens; a latent without a program counts as zero.",
            "",
            "| family | programs | " + " | ".join(f"> {cut}" for cut in F1_CUTS) + " |",
            "|---|---|" + "---|" * len(F1_CUTS),
        ]
        family: str
        row: ExplanationRow
        for family, row in {"all": self.overall, **self.families}.items():
            cells: str = " | ".join(f"{row.shares[str(cut)]:.3f}" for cut in F1_CUTS)
            lines.append(f"| {family} | {row.selected} | {cells} |")
        return "\n".join(lines) + "\n"


def explanation_report(
    programs: list[Program],
    fold: str,
    rates: Float[np.ndarray, " latents"],
    min_rate: float,
) -> ExplanationReport:
    """Share of latents whose selected program scores above each wF1 cut on ``fold``.

    ``fold`` is the name the scores are kept under in each program's ``wf1``:
    a fold of the explanation corpus, or ``val_xl`` or ``test_xl``.
    ``programs`` holds at most one program per latent and ``rates`` every
    latent's share of census tokens on which it fires. Latents firing on fewer
    than ``min_rate`` are left out altogether, with any program they have. A
    latent that is counted but has no program stays in the denominator and
    scores zero, so explaining fewer latents cannot raise a share.
    """
    by_latent: dict[int, Program] = {program.latent: program for program in programs}
    assert len(by_latent) == len(programs), "more than one program for a latent"
    counted: list[int] = np.flatnonzero(rates >= min_rate).tolist()
    kept: list[Program] = [by_latent[i] for i in counted if i in by_latent]

    def row(members: list[Program]) -> ExplanationRow:
        """Shares over every counted latent, for the programs in ``members``."""
        scores: list[float] = [program.wf1[fold] for program in members]
        shares: dict[float, float] = share_above(
            scores + [0.0] * (len(counted) - len(members))
        )
        return ExplanationRow(
            selected=len(members),
            shares={str(cut): share for cut, share in shares.items()},
        )

    return ExplanationReport(
        fold=fold,
        min_rate=min_rate,
        latents=len(counted),
        overall=row(kept),
        families={
            family: row([program for program in kept if program.family == family])
            for family in sorted({program.family for program in kept})
        },
    )
