"""The LLM refinement loop against canned replies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from helpers import EXACT, LLM, ONLY_B, native

from cyborg_lm.core.collect import Acts
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.explainers.llm import (
    Attempt,
    Transcript,
    choose,
    explain,
    extract_python,
)
from cyborg_lm.core.programs.program import Program


class FakeClient:
    """Stands in for the Anthropic client: replays canned replies and records requests."""

    def __init__(self, replies: list[tuple[str, str]]) -> None:
        """Queue canned replies and start an empty request history."""
        self.replies: list[tuple[str, str]] = list(replies)
        self.requests: list[list[dict[str, Any]]] = []
        self.messages: FakeClient = self

    def create(self, **request: Any) -> FakeClient:
        """Snapshot the submitted messages and consume the next canned reply."""
        self.requests.append([dict(message) for message in request["messages"]])
        self.reply: tuple[str, str] = self.replies.pop(0)
        return self

    def model_dump(self, mode: str) -> dict[str, Any]:
        """Expose the current reply with fixed usage for cost accounting."""
        return {
            "stop_reason": self.reply[0],
            "content": [{"type": "text", "text": self.reply[1]}],
            "usage": {"input_tokens": 1_000_000, "output_tokens": 500_000},
        }


def fenced(source: str) -> str:
    """Wrap program text in the Markdown form used by canned LLM replies."""
    return f"Here is my program.\n```python\n{source}```\n"


def test_extract_python_prefers_the_block_defining_feature():
    """Program extraction skips unrelated fenced blocks and accepts unfenced text."""
    reply: str = "```python\nx = 1\n```\ntext\n```python\ndef feature(p):\n    return True\n```\n```\nnotes\n```"
    assert extract_python(reply) == "def feature(p):\n    return True"
    assert extract_python("no fences here") == "no fences here"


def test_choose_takes_the_latest_round_near_the_best():
    """Selection favors recent near-best attempts while excluding failed rounds."""

    def attempt(tune: float | None) -> Attempt:
        """Build an attempt with only its tune score varied."""
        return Attempt(turn=0, source="", fit=0.0, tune=tune)

    assert choose([attempt(0.5), attempt(0.8), attempt(0.795), attempt(0.6)]) == 2
    assert choose([attempt(0.0), attempt(None), attempt(0.0)]) == 2
    assert choose([attempt(0.3), attempt(0.0)]) == 0
    assert choose([attempt(None)]) is None


def test_explain_refines_on_fit_feedback_and_chooses_on_tune(
    tmp_path: Path, corpus: Corpus, acts: Acts
):
    """Fit mistakes guide later replies while tune scores determine the saved winner."""
    # A partial SDK stand-in that replays responses without making requests.
    client: Any = FakeClient(
        [
            ("end_turn", fenced(ONLY_B)),
            ("end_turn", fenced("def feature(prefix):\n    return 1 / 0\n")),
            ("end_turn", fenced(EXACT)),
        ]
    )
    transcript: Transcript = explain(0, corpus, acts, LLM, client, native)
    assert [a.tune for a in transcript.attempts] == [2 / 3, None, 1.0]
    assert transcript.chosen == 2 and transcript.cost == 3 * (1.0 + 1.0)
    assert "FalseNegative" in client.requests[1][2]["content"]
    assert "ZeroDivisionError" in client.requests[2][4]["content"]
    transcript.save(tmp_path / "0.json")
    program: Program | None = Transcript.read(tmp_path / "0.json").program()
    assert program is not None and program.source == EXACT.strip()
    assert program.wf1 == {"fit": 1.0, "tune": 1.0}


def test_explain_redraws_after_a_refusal_then_gives_up(corpus: Corpus, acts: Acts):
    """Repeated refusals exhaust the retry budget without selecting a program."""
    client: Any = FakeClient([("refusal", "")] * 3)
    transcript: Transcript = explain(0, corpus, acts, LLM, client, native)
    assert transcript.stops == ["refusal"] and transcript.program() is None
    assert len(client.requests) == 3
