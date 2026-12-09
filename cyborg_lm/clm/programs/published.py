"""Read the program set the paper published.

The published dataset holds original files only, so this module is the one
place that knows the layout of its program sets. A *program set* (the program
chosen for each latent, plus the extras) becomes core ``Program`` objects, in
the column order one published run used.

Token lists were published as Python too. ``RenderedList`` reads such a source
back into its sets, so that ten thousand of them need not go through the
sandbox one prefix at a time.
"""

from __future__ import annotations

import ast
import hashlib
import posixpath
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from jaxtyping import Float, Int

from cyborg_lm.clm.hub import Hub
from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.programs.program import START, Fires, Program
from cyborg_lm.core.progress import bar

RENDERED_LIST: str = "# renderer: list-membership-v1\n"
"""First line of a token list published as Python."""


@dataclass
class PublishedPrograms:
    """A published program set, in the column order of one run.

    ``members`` holds one program per latent, ascending. ``extras`` follow in
    the order the run's record lists them; a source filed for two latents
    appears twice, once per parent.
    """

    members: list[Program]
    extras: list[Program]

    @property
    def columns(self) -> list[Program]:
        """Every program in mask column order: members, then extras."""
        return self.members + self.extras


def read_program(hub: Hub, row: dict[str, Any], latent: int, extra: bool) -> Program:
    """Fetch the source of one row of a program set and check it is the text the set names."""
    source: dict[str, Any] = row["source"]
    assert source["verified"] is True, f"unverified source: {row['candidate_id']}"
    text: str = hub.json(source["url"])["source"]
    found: str = hashlib.sha256(text.encode()).hexdigest()
    assert found == source["sha256"], f"source {source['sha256']} hashes to {found}"
    return Program(
        latent=latent,
        kind="python",
        family=row["family"],
        extra=extra,
        variant=row["candidate_id"],
        source=text,
    )


def read_members(hub: Hub, program_set: str) -> list[Program]:
    """The program a set chose for each latent, without its extras."""
    return [
        read_program(hub, row, row["latent"], extra=False)
        for row in bar(
            hub.json(program_set)["predictors"], desc="members", unit="program"
        )
    ]


def read_ablation_programs(hub: Hub, table: str, catalog: str) -> list[Program]:
    """The program the paper's decoder ablation gave each of its latents, in the table's order.

    ``table`` is the ablation's own record, which names the explainer chosen
    for each latent. ``catalog`` lists every candidate program of the main
    latents; the one the ablation ran is the latent's ``original`` candidate of
    that explainer. Its source is the Python as written or, for a token list or
    a decision tree, the published rendering of it as Python. The catalog's
    links are relative to its own folder, and every source is checked against
    the hash it is filed under.
    """
    candidates: dict[str, dict[str, Any]] = {
        candidate["candidate_id"]: candidate
        for candidate in hub.json(catalog)["candidates"]
    }
    programs: list[Program] = []
    row: dict[str, Any]
    for row in bar(
        hub.json(table)["programs"]["features"], desc="programs", unit="program"
    ):
        name: str = f"main:{row['feature']}:original:{row['type']}"
        candidate: dict[str, Any] = candidates[name]
        link: str = candidate.get("rendered_source_url") or candidate["source_url"]
        text: str = hub.json(posixpath.join(posixpath.dirname(catalog), link))["source"]
        found: str = hashlib.sha256(text.encode()).hexdigest()
        assert link == f"sources/{found}.json", f"{name}: {link} hashes to {found}"
        programs.append(
            Program(
                latent=row["feature"],
                kind="python",
                family=candidate["family"],
                extra=False,
                variant=name,
                source=text,
            )
        )
    return programs


def read_programs(hub: Hub, program_set: str, run: str) -> PublishedPrograms:
    """Read a program set and order its extras as the run at ``run`` did.

    Every source is checked against the hash the set records for it, and the
    extras' parents against the run's own list.
    """
    payload: dict[str, Any] = hub.json(program_set)
    order: dict[str, Any] = hub.json(run)["extra_rules"]
    members: list[Program] = read_members(hub, program_set)
    by_sha: dict[str, dict[str, Any]] = {
        row["source"]["sha256"]: row for row in payload["extras"]
    }
    assert Counter(order["sha256"]) == {
        sha: row["occurrences"] for sha, row in by_sha.items()
    }, "the run and the program set disagree on which extras were used"
    used: Counter[str] = Counter()
    extras: list[Program] = []
    sha: str
    for sha in bar(order["sha256"], desc="extras", unit="program"):
        row: dict[str, Any] = by_sha[sha]
        parent: int = row["parent_latents"][used[sha]]
        extras.append(read_program(hub, row, parent, extra=True))
        used[sha] += 1
    assert order["parents"] == [extra.latent for extra in extras], (
        "the run and the program set disagree on the extras' parents"
    )
    return PublishedPrograms(members, extras)


@dataclass
class RenderedList:
    """A token list published as Python, read back into its sets.

    It fires when the current token is in ``tokens``, the previous token is in
    ``previous``, or the pair is in ``pairs``; ``always`` holds the answer of a
    list rendered as a constant.
    """

    tokens: list[str]
    previous: list[str]
    pairs: list[tuple[str, str]]
    threshold: float
    always: bool | None

    @classmethod
    def parse(cls, source: str) -> RenderedList | None:
        """Read a rendered list's source; ``None`` for any other program."""
        if not source.startswith(RENDERED_LIST):
            return None
        lines: list[str] = source.splitlines()
        if len(lines) == 3:  # def feature(...): return True / False
            return cls([], [], [], 0.0, ast.literal_eval(lines[2].split("return ")[1]))
        sets: dict[str, Any] = {
            line.split(" = set(")[0]: ast.literal_eval(line.split(" = set(", 1)[1][:-1])
            for line in lines[1:4]
        }
        return cls(
            tokens=list(sets["TOKENS"]),
            previous=list(sets["PREVIOUS"]),
            pairs=list(sets["PAIRS"]),
            threshold=float(lines[-1].split("score >= ")[1]),
            always=None,
        )

    def fires(self, corpus: Corpus, rows: Rows) -> Fires:
        """Where the list fires on the chosen windows, by array lookups on string codes."""
        code: dict[str, int] = corpus.strings_code
        start: int = len(code)
        current: Int[np.ndarray, "windows width"] = corpus.string_codes(rows)
        if self.always is not None:
            return np.full(current.shape, self.always)
        previous: Int[np.ndarray, "windows width"] = np.full_like(current, start)
        previous[:, 1:] = current[:, :-1]
        known: dict[str, int] = code | {START: start}
        pairs: list[int] = [
            known[before] * (start + 1) + code[token]
            for before, token in self.pairs
            if before in known and token in code
        ]
        hit: Fires = (
            np.isin(current, [code[t] for t in self.tokens if t in code])
            | np.isin(previous, [known[t] for t in self.previous if t in known])
            | np.isin(previous * (start + 1) + current, pairs)
        )
        score: Float[np.ndarray, "windows width"] = hit.astype(np.float64)
        return score >= self.threshold
