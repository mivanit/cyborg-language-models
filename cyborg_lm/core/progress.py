"""What a command is doing, on stderr: timestamped lines, dividers, bars.

Bars count loops; ``step`` times one piece of work and says how long it took;
``log`` and ``warn`` say what happened; ``section`` frames a whole command.
Everything goes to stderr, so what a command prints to stdout stays as it was.

Color marks meaning only (blue work starting, green work done, yellow
warnings, cyan dividers). It is on when stderr is a terminal, off when
``NO_COLOR`` is set, and forced on by ``FORCE_COLOR``. When stderr is a file a
bar redraws once a minute and a step's spinner is a plain line, so logs do not
fill with redraws.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from collections.abc import Generator, Iterable
from typing import TextIO

from muutils.spinner import SpinnerContext
from tqdm import tqdm

FILE_INTERVAL: float = 60.0
"""Seconds between a bar's redraws when stderr is not a terminal."""

WIDTH: int = 88
"""Width of a divider, timestamp included."""

STYLES: dict[str, str] = {
    "bold": "\033[1m",
    "dim": "\033[2m",
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "blue": "\033[34m",
    "magenta": "\033[35m",
    "cyan": "\033[36m",
}


def use_color() -> bool:
    """Color when stderr is a terminal, unless ``NO_COLOR``; always with ``FORCE_COLOR``."""
    if os.environ.get("NO_COLOR"):
        return False
    return bool(os.environ.get("FORCE_COLOR")) or sys.stderr.isatty()


def paint(text: str, *styles: str) -> str:
    """Wrap ``text`` in the named styles, or leave it plain when color is off."""
    if not styles or not use_color():
        return text
    return "".join(STYLES[style] for style in styles) + text + "\033[0m"


def write(text: str, file: TextIO | None = None) -> None:
    """Print a line (to stdout unless ``file`` says otherwise) without tearing a live bar."""
    stream: TextIO = sys.stdout if file is None else file
    tqdm.write(text, file=stream)
    stream.flush()


def stamp() -> str:
    """The time now, ``HH:MM:SS``, dimmed."""
    return paint(time.strftime("%H:%M:%S"), "dim")


def log(message: str, *styles: str) -> None:
    """One timestamped line on stderr."""
    write(f"{stamp()} {paint(message, *styles)}", sys.stderr)


def warn(message: str) -> None:
    """A timestamped warning on stderr, in yellow."""
    log(f"WARNING {message}", "bold", "yellow")


def dur(seconds: float) -> str:
    """A duration as ``4s``, ``2m04s`` or ``1h52m``."""
    whole: int = round(seconds)
    if whole < 60:
        return f"{whole}s"
    if whole < 3600:
        return f"{whole // 60}m{whole % 60:02d}s"
    return f"{whole // 3600}h{whole % 3600 // 60:02d}m"


def kv(**pairs: object) -> str:
    """``key=value`` pairs, plain so a colored line stays one color; integers get commas."""
    return " ".join(
        f"{key}={f'{value:,}' if type(value) is int else value}"
        for key, value in pairs.items()
    )


def header(title: str) -> None:
    """A blank line, then a divider carrying ``title``."""
    write("", sys.stderr)
    rule: str = "=" * max(3, WIDTH - 14 - len(title))
    log(f"=== {title} {rule}", "bold", "cyan")


@contextlib.contextmanager
def step(message: str, *, spin: bool = False) -> Generator[None]:
    """Say that ``message`` starts, then that it is done and how long it took.

    ``spin`` shows a spinner on a terminal instead, for one long call with
    nothing to count; its last frame keeps the time taken. Never spin while a
    bar is live: both redraw the same line. An exception prints no done line.
    """
    started: float = time.monotonic()
    if spin and sys.stderr.isatty():
        with SpinnerContext(
            message=paint(message, "blue"),
            output_stream=sys.stderr,
            format_string=f"\r{stamp()} {{message}} {{spinner}} {{elapsed_time:.0f}}s",
        ):
            yield
        return
    log(message, "blue")
    yield
    log(f"{message}: done in {dur(time.monotonic() - started)}", "green")


@contextlib.contextmanager
def section(title: str) -> Generator[None]:
    """A divider before a whole command, and its total time after it."""
    started: float = time.monotonic()
    header(title)
    yield
    log(f"{title}: finished in {dur(time.monotonic() - started)}", "bold", "green")


def bar(iterable: Iterable | None = None, *, desc: str, **kwargs: object) -> tqdm:
    """A ``tqdm`` bar on stderr, redrawn once a minute when stderr is a file."""
    if not sys.stderr.isatty():
        kwargs.setdefault("mininterval", FILE_INTERVAL)
    return tqdm(iterable, desc=desc, file=sys.stderr, ascii=True, **kwargs)
