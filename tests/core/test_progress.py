"""Bars, steps and log lines stay on stderr, plain in a log file, colored only when asked."""

from __future__ import annotations

import re

import pytest
from tqdm import tqdm

from cyborg_lm.core.progress import FILE_INTERVAL, bar, header, log, paint, step

STAMP: str = r"\d\d:\d\d:\d\d"


def test_a_bar_into_a_file_redraws_once_a_minute(capsys: pytest.CaptureFixture[str]):
    """With stderr captured (not a terminal), the bar waits a minute between redraws."""
    progress: tqdm = bar(range(1000), desc="dummy")
    assert progress.mininterval == FILE_INTERVAL
    assert sum(progress) == sum(range(1000))
    captured = capsys.readouterr()
    assert captured.out == "" and "dummy" in captured.err


def test_lines_into_a_file_are_plain_and_timestamped(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """No color off a terminal; a step says it starts and how long it took; a header is a rule."""
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    header("collect - smoke.toml")
    with step("loading", spin=True):
        pass
    log("wrote x", "green")
    captured = capsys.readouterr()
    assert captured.out == "" and "\033" not in captured.err
    lines: list[str] = captured.err.splitlines()
    assert lines[0] == ""
    assert re.fullmatch(rf"{STAMP} === collect - smoke\.toml =+", lines[1])
    assert re.fullmatch(rf"{STAMP} loading", lines[2])
    assert re.fullmatch(rf"{STAMP} loading: done in 0s", lines[3])
    assert re.fullmatch(rf"{STAMP} wrote x", lines[4])


def test_force_color_and_no_color(monkeypatch: pytest.MonkeyPatch):
    """FORCE_COLOR turns color on off a terminal; NO_COLOR wins over it."""
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert paint("ok", "green") == "\033[32mok\033[0m"
    monkeypatch.setenv("NO_COLOR", "1")
    assert paint("ok", "green") == "ok"
