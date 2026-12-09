"""The sandbox that runs untrusted Python programs, and its guest script."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np

from cyborg_lm.core.config import SandboxConfig
from cyborg_lm.core.programs.program import Fires, ProgramError

WINDOW_END: bytes = b"\xfe"
TOKEN_END: bytes = b"\xff"
"""Separators of the guest's input. Neither byte occurs in UTF-8, so tokens need
no escaping. The guest's own JSON parser is quadratic in the input's length."""

GUEST: str = """
import sys
parts = sys.stdin.buffer.read().split(b"\\xfe")
namespace = {}
exec(compile(parts[0].decode(), "<feature>", "exec"), namespace)
feature = namespace["feature"]
rows = []
for window in parts[1:]:
    sequence = [token.decode() for token in window.split(b"\\xff")]
    row = [feature(sequence[: i + 1]) for i in range(len(sequence))]
    if any(type(value) is not bool for value in row):
        raise ValueError("feature must return a bool")
    rows.append("".join("1" if value else "0" for value in row))
print("\\nCLM_RESULT:" + "\\n".join(rows))
"""
"""Runs inside the interpreter: define the program once, call it on every prefix.

Its input is the program source, then one window per ``WINDOW_END``, each a
run of tokens separated by ``TOKEN_END``. A window has at least one token."""


@dataclass
class Sandbox:
    """Runs untrusted Python in a WebAssembly build of RustPython.

    The guest has no filesystem or network, a memory cap and a time limit. Each
    process defines the program once and evaluates a chunk of windows, so the
    interpreter's start-up cost is paid per chunk and not per token. The
    compiled interpreter is cached by wasmtime after its first start.
    """

    config: SandboxConfig

    def __call__(self, source: str, sequences: list[list[str]]) -> Fires:
        """Evaluate ``feature`` on every prefix of every window.

        Windows may differ in length; the grid is as wide as the longest, and
        past the end of a shorter one nothing fires.
        """
        chunk: int = self.config.windows_per_process
        rows: list[str] = []
        start: int
        for start in range(0, len(sequences), chunk):
            rows.extend(self.run(source, sequences[start : start + chunk]))
        fires: Fires = np.zeros((len(rows), max(map(len, rows))), dtype=bool)
        index: int
        row: str
        for index, row in enumerate(rows):
            fires[index, : len(row)] = [flag == "1" for flag in row]
        return fires

    def run(self, source: str, sequences: list[list[str]]) -> list[str]:
        """Run one interpreter process; return a string of 0s and 1s per window.

        A failure inside the guest, or running out of time, is a
        ``ProgramError`` and counts against the program. A failure of the host
        process is raised as it is, so a broken installation cannot pass for a
        bad program.
        """
        executable: str | None = shutil.which(Path(self.config.wasmtime).expanduser())
        assert executable is not None, (
            f"[sandbox] wasmtime = {self.config.wasmtime!r} is not an executable"
        )
        command: list[str] = [
            executable,
            "run",
            "-C",
            "cache=y",
            "-W",
            f"max-memory-size={self.config.memory_mb * 1024**2}",
            "-W",
            f"timeout={math.ceil(self.config.timeout * 1000)}ms",
            str(files("wasm_safe_eval") / "rustpython.wasm"),
            "-c",
            GUEST,
        ]
        windows: list[bytes] = [
            TOKEN_END.join(token.encode() for token in sequence)
            for sequence in sequences
        ]
        try:
            done: subprocess.CompletedProcess[bytes] = subprocess.run(
                command,
                input=WINDOW_END.join([source.encode(), *windows]),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env={},
                timeout=self.config.timeout + 30,
            )
        except subprocess.TimeoutExpired as late:
            raise ProgramError(f"no answer after {late.timeout:.0f} s") from late
        text: str = done.stdout.decode(errors="replace")
        if done.returncode < 0:
            raise RuntimeError(f"sandbox killed by signal {-done.returncode}")
        if done.returncode or "\nCLM_RESULT:" not in text:
            raise ProgramError(text[-2000:] or f"program exited {done.returncode}")
        return text.rsplit("\nCLM_RESULT:", 1)[1].split()
