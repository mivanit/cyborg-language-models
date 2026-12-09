"""The sandbox against a trusted runner, and what it refuses."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from helpers import native

from cyborg_lm.core.config import SandboxConfig
from cyborg_lm.core.programs.program import ProgramError
from cyborg_lm.core.programs.sandbox import Sandbox

WASMTIME: str = shutil.which("wasmtime") or "~/.wasmtime/bin/wasmtime"
"""On the path, or where wasmtime's own installer puts it."""

SANDBOX: Sandbox = Sandbox(
    SandboxConfig(wasmtime=WASMTIME, timeout=15.0, memory_mb=256, windows_per_process=4)
)


def test_sandbox_runs_programs_on_prefixes_and_reports_failures():
    """Sandbox results match trusted execution while invalid programs are rejected."""
    source: str = (
        "def feature(prefix):\n    return prefix[-1] == 'b' and len(prefix) > 1\n"
    )
    sequences: list[list[str]] = [["b", "a", "b"], ["a", "b", "b"]] * 3
    assert np.array_equal(SANDBOX(source, sequences), native(source, sequences))
    with pytest.raises(ProgramError, match="ZeroDivisionError"):
        SANDBOX("def feature(prefix):\n    return 1 / 0\n", sequences)
    with pytest.raises(ProgramError, match="bool"):
        SANDBOX("def feature(prefix):\n    return 1\n", sequences)
    with pytest.raises(ProgramError):
        SANDBOX(
            "def feature(prefix):\n    open('/etc/passwd')\n    return True\n",
            sequences,
        )


def test_sandbox_passes_any_token_text_and_stops_a_program_that_hangs():
    """Unusual token text survives transport and an infinite loop times out."""
    odd: list[list[str]] = [["\n", "é", '"', "\\"], [" a b", "", "\x1f", "日本"]] * 3
    source: str = (
        "def feature(prefix):\n"
        "    return prefix[-1] in ('\\n', 'é', '', '日本', '\\\\') or len(prefix) == 3\n"
    )
    assert np.array_equal(SANDBOX(source, odd), native(source, odd))
    assert SANDBOX(source, odd).sum() == 3 * 7  # every token but " a b"
    impatient: Sandbox = Sandbox(
        SandboxConfig(
            wasmtime=WASMTIME, timeout=1.0, memory_mb=256, windows_per_process=4
        )
    )
    with pytest.raises(ProgramError):
        impatient("def feature(prefix):\n    while True:\n        pass\n", odd[:1])
    missing: Sandbox = Sandbox(
        SandboxConfig(
            wasmtime="no-such-wasmtime",
            timeout=1.0,
            memory_mb=256,
            windows_per_process=4,
        )
    )
    with pytest.raises(AssertionError, match="is not an executable"):
        missing(source, odd[:1])
