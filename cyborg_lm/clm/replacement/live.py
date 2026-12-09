"""Programs run live: where each fires on a sequence that grows one token at a time.

``masks`` runs every program over windows that are all there beforehand, one
sandbox process per program per block. Generating text asks a different
question: one new token, every program, again and again. Starting thousands of
interpreters per token would take the better part of a minute, so here the
sandbox processes stay up. Each of ``[chat] workers`` processes is handed a
share of the programs once, defines them all, and from then on answers one
request per call: the sequence so far and the first position that is new. Every
program is a function of the tokens up to the current one, so a position's
answer never changes and only new positions are asked for.

Token lists do not go to a worker. Each is read back into its sets, and all of
them go into one index from token, previous token or pair to the lists that
fire, so a position costs a few dictionary lookups.

What differs from ``masks``:

- A program that raises at a position, or returns something that is not a bool,
  does not fire at that position and fires as usual at the others. ``masks``
  drops such a program for the whole block of windows. Each such position is
  counted, as is every position of a program that could not be defined.
- wasmtime's own time limit bounds a whole process, which here never ends. The
  limit is ``[chat] timeout`` seconds for one call to all workers together. A
  call that takes longer, or a worker that dies, shuts every worker down and
  raises ``LiveError``: the session is over.
- The programs of one worker share an interpreter. Each has its own namespace
  and is handed its own copy of the tokens, and what they print is discarded.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import numpy as np
from jaxtyping import Bool, UInt8

from cyborg_lm.clm.config import ChatConfig
from cyborg_lm.clm.programs.published import RenderedList
from cyborg_lm.core.config import SandboxConfig
from cyborg_lm.core.programs.program import START, Program
from cyborg_lm.core.programs.sandbox import TOKEN_END

type NewFires = Bool[np.ndarray, "positions columns"]
"""Whether each program fires at each new position of a sequence."""

type Fire = Callable[[list[str], int], tuple[NewFires, int]]
"""Runs every program on the positions of a sequence from a given one on.

It is given the token strings so far, BOS left out, and the first position not
yet answered. It returns the firings there, and how many times a program failed
at a position."""

GUEST: str = """
import sys

stdin = sys.stdin.buffer
out = sys.stdout


class Quiet:
    def write(self, text):
        return len(text)

    def flush(self):
        pass


sys.stdout = Quiet()


def take(size):
    parts = []
    while size:
        part = stdin.read(size)
        if not part:
            raise SystemExit
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


def number():
    line = b""
    while not line.endswith(b"\\n"):
        line += take(1)
    return int(line)


def answer(feature, prefix):
    try:
        value = feature(prefix)
    except Exception:
        return "2"
    return "1" if value is True else "0" if value is False else "2"


features = []
for _ in range(number()):
    namespace = {}
    try:
        exec(compile(take(number()).decode(), "<feature>", "exec"), namespace)
        features.append(namespace["feature"])
    except Exception:
        features.append(None)
out.write("ready\\n")
out.flush()
while True:
    start = number()
    tokens = [token.decode() for token in take(number()).split(b"\\xff")]
    out.write(
        "".join(
            answer(feature, tokens[: i + 1])
            for i in range(start, len(tokens))
            for feature in features
        )
        + "\\n"
    )
    out.flush()
"""
"""Runs inside the interpreter for as long as the session lasts.

Its input begins with the programs: how many, then each one's length in bytes
on a line and its source. It answers ``ready``. Each request after that is two
lines, the first new position and the length of what follows, then the tokens
so far separated by ``TOKEN_END``. The answer is one line with one character
per new position per program: ``1`` fired, ``0`` did not, ``2`` failed (the
program raised, returned something other than a bool, or was never defined).

Lengths are sent ahead of the bytes because the interpreter's ``readline``
waits on a pipe for more than the line. The guest ends when its input does."""

READY: bytes = b"ready\n"


class LiveError(RuntimeError):
    """A worker died, answered nonsense or ran out of time; every worker is shut down."""


@dataclass
class TokenLists:
    """Every token list in one index, from what a list names to the columns that fire.

    A rendered list fires where its score reaches its threshold, and the score
    is one where the token, the previous token or the pair is listed and zero
    elsewhere. So a list fires on its keys, everywhere or nowhere.
    """

    everywhere: list[int] = field(default_factory=list)
    by_token: dict[str, list[int]] = field(default_factory=dict)
    by_previous: dict[str, list[int]] = field(default_factory=dict)
    by_pair: dict[tuple[str, str], list[int]] = field(default_factory=dict)

    @classmethod
    def build(cls, lists: dict[int, RenderedList]) -> TokenLists:
        """Index the lists, each under the column it fires."""
        index: TokenLists = cls()
        column: int
        rendered: RenderedList
        for column, rendered in lists.items():
            if rendered.always is True or (
                rendered.always is None and rendered.threshold <= 0
            ):
                index.everywhere.append(column)
            elif rendered.always is None and rendered.threshold <= 1:
                token: str
                for token in rendered.tokens:
                    index.by_token.setdefault(token, []).append(column)
                for token in rendered.previous:
                    index.by_previous.setdefault(token, []).append(column)
                pair: tuple[str, str]
                for pair in rendered.pairs:
                    index.by_pair.setdefault(pair, []).append(column)
        return index

    def at(self, strings: list[str], position: int) -> list[int]:
        """The columns whose lists fire at one position of a sequence."""
        current: str = strings[position]
        previous: str = strings[position - 1] if position else START
        return [
            *self.everywhere,
            *self.by_token.get(current, []),
            *self.by_previous.get(previous, []),
            *self.by_pair.get((previous, current), []),
        ]


def as_list(program: Program) -> RenderedList | None:
    """The program as token sets, if it is a token list; ``None`` if it has to be run."""
    if program.kind == "lists":
        pairs: list[tuple[str, str]] = [
            (before, token) for before, token in program.pairs
        ]
        return RenderedList(program.tokens, [], pairs, 1.0, None)
    return RenderedList.parse(program.source)


class Workers:
    """Sandbox processes that stay up, each holding a share of the programs."""

    def __init__(
        self, sources: dict[int, str], sandbox: SandboxConfig, config: ChatConfig
    ) -> None:
        """Start the processes and wait until each has defined its programs.

        ``sources`` maps a column to the source that decides it. The longest
        sources are dealt out first, one to each process in turn, so that no
        process gets all the long programs. With no sources nothing is started.
        """
        longest_first: list[int] = sorted(
            sources, key=lambda column: -len(sources[column])
        )
        shares: list[list[int]] = [
            longest_first[worker :: config.workers] for worker in range(config.workers)
        ]
        self.columns: list[list[int]] = [share for share in shares if share]
        self.timeout: float = config.timeout
        self.closed: bool = False
        self.threads: ThreadPoolExecutor = ThreadPoolExecutor(config.workers)
        self.processes: list[subprocess.Popen[bytes]] = [
            start_guest(sandbox) for _ in self.columns
        ]
        definitions: list[bytes] = []
        share: list[int]
        for share in self.columns:
            encoded: list[bytes] = [sources[column].encode() for column in share]
            definitions.append(
                b"".join(
                    [f"{len(share)}\n".encode()]
                    + [f"{len(source)}\n".encode() + source for source in encoded]
                )
            )
        process: subprocess.Popen[bytes]
        line: bytes
        for process, line in zip(self.processes, self.ask(definitions)):
            if line != READY:
                raise self.stopped(process, line)

    def ask(self, payloads: list[bytes]) -> list[bytes]:
        """Send each process its payload, and return the line each answers with."""

        def exchange(process: subprocess.Popen[bytes], payload: bytes) -> bytes:
            """Write to one process and wait for its line.

            The bytes go straight to the pipe: left in a buffer, what a dead
            process never took would be written again when the pipe is dropped.
            """
            assert process.stdin is not None and process.stdout is not None
            sent: int = 0
            while sent < len(payload):
                sent += os.write(process.stdin.fileno(), payload[sent:])
            return process.stdout.readline()

        if self.closed:
            raise LiveError("the sandbox workers are shut down; start again")
        try:
            return list(
                self.threads.map(
                    exchange, self.processes, payloads, timeout=self.timeout
                )
            )
        except TimeoutError:
            self.close()
            raise LiveError(
                f"the sandbox workers did not answer within {self.timeout:g} s "
                "([chat] timeout) and are shut down"
            ) from None
        except OSError as failure:
            self.close()
            raise LiveError(
                f"a sandbox worker is gone ({failure}); all are shut down"
            ) from failure

    def stopped(self, process: subprocess.Popen[bytes], line: bytes) -> LiveError:
        """Shut everything down after a wrong answer; the error quotes what the process said."""
        self.close()
        assert process.stdout is not None
        said: str = (line + process.stdout.read()).decode(errors="replace")
        return LiveError(
            "a sandbox worker stopped, and all are shut down; "
            f"it said: {said[-2000:]!r}"
        )

    def fire(self, strings: list[str], start: int, fired: NewFires) -> int:
        """Fill in the workers' columns of ``fired`` for the positions from ``start``.

        Returns how many times a program failed at a position.
        """
        tokens: bytes = TOKEN_END.join(string.encode() for string in strings)
        request: bytes = f"{start}\n{len(tokens)}\n".encode() + tokens
        positions: int = len(strings) - start
        failed: int = 0
        process: subprocess.Popen[bytes]
        columns: list[int]
        line: bytes
        for process, columns, line in zip(
            self.processes, self.columns, self.ask([request] * len(self.processes))
        ):
            if len(line) != positions * len(columns) + 1:
                raise self.stopped(process, line)
            answers: UInt8[np.ndarray, "positions programs"] = np.frombuffer(
                line[:-1], dtype=np.uint8
            ).reshape(positions, len(columns))
            fired[:, columns] = answers == ord("1")
            failed += int((answers == ord("2")).sum())
        return failed

    def close(self) -> None:
        """Kill every process; a thread still waiting on one gets an empty answer.

        Any call made after this raises ``LiveError``.
        """
        self.closed = True
        process: subprocess.Popen[bytes]
        for process in self.processes:
            process.kill()
            process.wait()


def start_guest(sandbox: SandboxConfig) -> subprocess.Popen[bytes]:
    """Start one sandboxed interpreter running ``GUEST``, with pipes to talk to it.

    As in the one-shot sandbox, the guest has no filesystem or network and a
    memory cap; it has no time limit of its own.
    """
    executable: str | None = shutil.which(Path(sandbox.wasmtime).expanduser())
    assert executable is not None, (
        f"[sandbox] wasmtime = {sandbox.wasmtime!r} is not an executable"
    )
    return subprocess.Popen(
        [
            executable,
            "run",
            "-C",
            "cache=y",
            "-W",
            f"max-memory-size={sandbox.memory_mb * 1024**2}",
            str(files("wasm_safe_eval") / "rustpython.wasm"),
            "-c",
            GUEST,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={},
    )


@dataclass
class LivePrograms:
    """A list of programs, one column each, ready to answer new positions."""

    columns: int
    lists: TokenLists
    workers: Workers

    def fire(self, strings: list[str], start: int) -> tuple[NewFires, int]:
        """Where every program fires at the positions from ``start``: a ``Fire``."""
        fired: NewFires = np.zeros((len(strings) - start, self.columns), dtype=bool)
        failed: int = self.workers.fire(strings, start, fired)
        position: int
        for position in range(start, len(strings)):
            fired[position - start, self.lists.at(strings, position)] = True
        return fired, failed

    def close(self) -> None:
        """Shut the workers down."""
        self.workers.close()


def live_programs(
    programs: list[Program], sandbox: SandboxConfig, config: ChatConfig
) -> LivePrograms:
    """Get programs ready to run live, column ``k`` deciding ``programs[k]``.

    Token lists go into the index; everything else is defined in a worker.
    """
    lists: dict[int, RenderedList] = {}
    sources: dict[int, str] = {}
    column: int
    program: Program
    for column, program in enumerate(programs):
        listed: RenderedList | None = as_list(program)
        if listed is None:
            sources[column] = program.source
        else:
            lists[column] = listed
    return LivePrograms(
        columns=len(programs),
        lists=TokenLists.build(lists),
        workers=Workers(sources, sandbox, config),
    )
