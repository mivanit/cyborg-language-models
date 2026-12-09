"""Where programs fire: the firings a replacement reads, and the masks that store them."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import numpy as np
import torch
from jaxtyping import Float, Int
from muutils.json_serialize import serializable_dataclass
from torch import Tensor

from cyborg_lm.core.data import Corpus, Rows
from cyborg_lm.core.model import Residual, Tokens
from cyborg_lm.core.programs.program import (
    Fires,
    Program,
    ProgramError,
    RunPython,
    run_program,
)
from cyborg_lm.core.records import Record

type Fired = Float[Tensor, "batch context programs"]
"""One column per program (members, then extras); BOS never fires."""

type Firings = Callable[[Rows, Tokens, Residual], Fired]
"""Says which programs fire on a batch of windows.

Masks computed from programs are one source; anything that can produce the
columns from the window indices, tokens or clean residual stream is another.
"""


@serializable_dataclass
class Masks(Record):
    """Which programs fire at each token of each window, stored sparsely.

    Tokens are numbered ``window * context + column`` with BOS at column zero,
    where nothing fires. The programs firing at token ``p`` are
    ``idx[ptr[p]:ptr[p + 1]]``.

    ``crashed[k]`` counts the blocks of windows on which program ``k`` failed.
    It fires nowhere on those, the same as when it is scored.
    """

    n_columns: int
    context: int
    ptr: Int[np.ndarray, " tokens_plus_one"]
    idx: Int[np.ndarray, " entries"]
    crashed: Int[np.ndarray, " programs"]

    @classmethod
    def build(
        cls, fires: Iterable[Fires | None], n_windows: int, context: int
    ) -> Masks:
        """Stack one firing grid per program, in column order.

        ``None`` stands for a program that failed on these windows.
        """
        tokens: list[Int[np.ndarray, " entries"]] = [np.empty(0, dtype=np.int64)]
        columns: list[Int[np.ndarray, " entries"]] = [np.empty(0, dtype=np.int32)]
        crashed: list[int] = []
        fired: Fires | None
        for fired in fires:
            crashed.append(int(fired is None))
            if fired is None:
                continue
            window: Int[np.ndarray, " entries"]
            content: Int[np.ndarray, " entries"]
            window, content = np.nonzero(fired)
            tokens.append(window * context + content + 1)
            columns.append(np.full(len(window), len(crashed) - 1, dtype=np.int32))
        token: Int[np.ndarray, " entries"] = np.concatenate(tokens)
        counts: Int[np.ndarray, " tokens"] = np.bincount(
            token, minlength=n_windows * context
        )
        return cls(
            n_columns=len(crashed),
            context=context,
            ptr=np.concatenate(([0], np.cumsum(counts))),
            idx=np.concatenate(columns)[np.argsort(token, kind="stable")],
            crashed=np.array(crashed, dtype=np.int64),
        )

    @classmethod
    def join(cls, parts: list[Masks]) -> Masks:
        """Masks of consecutive blocks of windows, as one.

        Building in blocks keeps the work in memory small: the sort inside
        ``build`` needs several times the size of what it sorts.
        """
        first: Masks = parts[0]
        assert all(
            (part.n_columns, part.context) == (first.n_columns, first.context)
            for part in parts
        ), "blocks disagree on programs or context"
        offsets: Int[np.ndarray, " parts"] = np.cumsum(
            [0] + [int(part.ptr[-1]) for part in parts[:-1]]
        )
        return cls(
            n_columns=first.n_columns,
            context=first.context,
            ptr=np.concatenate(
                [first.ptr[:1]]
                + [part.ptr[1:] + offset for part, offset in zip(parts, offsets)]
            ),
            idx=np.concatenate([part.idx for part in parts]),
            crashed=np.sum([part.crashed for part in parts], axis=0),
        )

    def entries(
        self, rows: Rows
    ) -> tuple[
        Int[np.ndarray, " entries"],
        Int[np.ndarray, " entries"],
        Int[np.ndarray, " entries"],
    ]:
        """Every firing in the chosen windows: its place in ``rows``, column and program."""
        places: list[Int[np.ndarray, " entries"]] = []
        positions: list[Int[np.ndarray, " entries"]] = []
        programs: list[Int[np.ndarray, " entries"]] = []
        place: int
        row: int
        for place, row in enumerate(rows):
            bounds: Int[np.ndarray, " context_plus_one"] = self.ptr[
                row * self.context : (row + 1) * self.context + 1
            ]
            position: Int[np.ndarray, " entries"] = np.repeat(
                np.arange(self.context), np.diff(bounds)
            )
            places.append(np.full(len(position), place))
            positions.append(position)
            programs.append(self.idx[bounds[0] : bounds[-1]])
        return (
            np.concatenate(places),
            np.concatenate(positions),
            np.concatenate(programs).astype(np.int64),
        )

    def take(self, rows: Rows) -> Float[np.ndarray, "rows context programs"]:
        """Dense firings for the chosen windows, in the order asked."""
        out: Float[np.ndarray, "rows context programs"] = np.zeros(
            (len(rows), self.context, self.n_columns), dtype=np.float32
        )
        out[self.entries(rows)] = 1
        return out

    def firings(self, device: torch.device) -> Firings:
        """Serve these masks as a source of firings.

        The dense grid is filled on the device: with thousands of programs it
        is far larger than the list of firings it is made from.
        """

        def look_up(rows: Rows, tokens: Tokens, residual: Residual) -> Fired:
            """Masks depend only on which windows are asked for."""
            out: Fired = torch.zeros(
                (len(rows), self.context, self.n_columns), device=device
            )
            place: Tensor
            position: Tensor
            program: Tensor
            place, position, program = (
                torch.from_numpy(index).to(device) for index in self.entries(rows)
            )
            out[place, position, program] = 1
            return out

        return look_up


def program_masks(
    programs: list[Program], corpus: Corpus, rows: Rows, run_python: RunPython
) -> Masks:
    """Run every program on one block of windows.

    A program that fails on the block fires nowhere on it and is counted in
    ``crashed``, so one bad program cannot stop a long build.
    """

    def fires() -> Iterator[Fires | None]:
        """Each program's firings on the block, or ``None`` if it failed."""
        program: Program
        for program in programs:
            try:
                yield run_program(program, corpus, rows, run_python)
            except ProgramError:
                yield None

    return Masks.build(fires(), len(rows), corpus.tokens.shape[1])


def program_firings(masks: Masks, programs: int, device: torch.device) -> Firings:
    """Serve the first ``programs`` columns of the masks.

    The masks hold a column for every selected program and every extra; a
    replacement trained without extras reads only the leading ones.
    """
    every: Firings = masks.firings(device)

    def leading(rows: Rows, tokens: Tokens, residual: Residual) -> Fired:
        """Look the windows up and drop the columns not in use."""
        return every(rows, tokens, residual)[..., :programs]

    return leading
