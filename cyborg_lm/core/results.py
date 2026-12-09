"""The two questions a run answers, as tables.

How well do programs predict latents: for each method, the share of latents
whose program scores above each F1 cut on a held-out fold. And what does
running the model on the replacement cost: cross-entropy against the clean
model's, and KL from the clean model's predictions.
"""

from __future__ import annotations

from cyborg_lm.core.config import FoldName
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.programs.score import F1_CUTS, share_above
from cyborg_lm.core.replacement.evaluate import Evaluation


def explanation_table(
    methods: dict[str, list[Program]], latents: list[int], fold: FoldName
) -> dict[str, dict[str, dict[float, float]]]:
    """Share of latents above each cut, per method, for F1 and wF1.

    Every method is judged over the same ``latents``; a latent a method has no
    program for counts as zero, so methods that attempt fewer latents cannot
    look better for it.
    """
    table: dict[str, dict[str, dict[float, float]]] = {}
    name: str
    programs: list[Program]
    for name, programs in methods.items():
        f1: dict[int, float] = {p.latent: p.f1[fold] for p in programs}
        wf1: dict[int, float] = {p.latent: p.wf1[fold] for p in programs}
        table[name] = {
            "f1": share_above([f1.get(latent, 0.0) for latent in latents]),
            "wf1": share_above([wf1.get(latent, 0.0) for latent in latents]),
        }
    return table


def replacement_row(evaluation: Evaluation) -> dict[str, float]:
    """Mean losses over a fold's windows, and the cross-entropy the swap adds."""
    ce: float = float(evaluation.ce.mean())
    clean: float = float(evaluation.clean_ce.mean())
    return {
        "ce": ce,
        "clean_ce": clean,
        "added_ce": ce - clean,
        "kl": float(evaluation.kl.mean()),
    }


def markdown(
    explanations: dict[str, dict[str, dict[float, float]]],
    replacement: dict[str, float],
) -> str:
    """Both tables as markdown, for reading without opening the JSON."""
    lines: list[str] = [
        "## Share of latents with wF1 above each cut",
        "",
        "| method | " + " | ".join(f"> {cut}" for cut in F1_CUTS) + " |",
        "|---|" + "---|" * len(F1_CUTS),
    ]
    name: str
    shares: dict[str, dict[float, float]]
    for name, shares in explanations.items():
        cells: str = " | ".join(f"{shares['wf1'][cut]:.3f}" for cut in F1_CUTS)
        lines.append(f"| {name} | {cells} |")
    lines += ["", "## Replacement on the language-model test fold", ""]
    lines += ["| " + " | ".join(replacement) + " |", "|" + "---|" * len(replacement)]
    lines.append(
        "| " + " | ".join(f"{value:.4f}" for value in replacement.values()) + " |"
    )
    return "\n".join(lines) + "\n"
