"""Path A: a language model writes a program for a latent and refines it.

Each round the model sees how its last program scored on the fit fold and where
it went wrong, and writes another. The round to keep is chosen on the tune
fold, which the model never sees.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, cast

from anthropic import Anthropic
from anthropic.types import MessageParam
from muutils.json_serialize import serializable_dataclass, serializable_field

from cyborg_lm.core.collect import Acts
from cyborg_lm.core.config import LLMConfig
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.explainers.prompts import FeaturePrompt, render
from cyborg_lm.core.programs.program import Program, RunPython
from cyborg_lm.core.programs.score import Scored, score
from cyborg_lm.core.records import Record

TURN_TOLERANCE: float = 0.01
"""A later round within this much tune wF1 of the best round is preferred to it."""


@serializable_dataclass
class Attempt(Record):
    """One round's program with its fit and tune wF1.

    ``tune`` is ``None`` when the program failed to run there; ``error`` is what
    it raised on fit, which the next round is told.
    """

    turn: int
    source: str
    fit: float
    tune: float | None
    error: str | None = serializable_field(default=None)


@serializable_dataclass
class Transcript(Record):
    """Everything said about one latent, what it cost, and which round won."""

    latent: int
    messages: list[dict[str, Any]] = serializable_field(default_factory=list)
    attempts: list[Attempt] = serializable_field(
        default_factory=list,
        deserialize_fn=lambda items: [Attempt.load(item) for item in items],
    )
    stops: list[str] = serializable_field(default_factory=list)
    cost: float = serializable_field(default=0.0)
    chosen: int | None = serializable_field(default=None)

    def program(self) -> Program | None:
        """The winning round as a program, or ``None`` if no round produced one."""
        if self.chosen is None:
            return None
        attempt: Attempt = self.attempts[self.chosen]
        assert attempt.tune is not None
        return Program(
            latent=self.latent,
            kind="python",
            family="llm",
            variant=f"turn{attempt.turn}",
            source=attempt.source,
            wf1={"fit": attempt.fit, "tune": attempt.tune},
        )


def extract_python(text: str) -> str:
    """Pull the program out of a reply.

    Takes the last fenced block that defines ``feature``, else the last fenced
    block, else the whole reply.
    """
    blocks: list[str] = [
        match[1].strip()
        for match in re.finditer(
            r"```[a-zA-Z0-9_+-]*[^\S\n]*\n?(.*?)```", text, re.DOTALL
        )
    ]
    defining: list[str] = [b for b in blocks if re.search(r"\bdef\s+feature\s*\(", b)]
    return (defining or blocks or [text.strip()])[-1]


def choose(attempts: list[Attempt]) -> int | None:
    """Index of the round to keep: the latest one near the best tune score.

    Later rounds have seen more feedback, so among rounds within
    ``TURN_TOLERANCE`` of the best the latest wins. A round scoring zero is kept
    only if every round scored zero.
    """
    scores: dict[int, float] = {
        i: attempt.tune
        for i, attempt in enumerate(attempts)
        if attempt.tune is not None
    }
    if not scores:
        return None
    best: float = max(scores.values())
    return next(
        i
        for i in reversed(scores)
        if scores[i] >= best - TURN_TOLERANCE and (best == 0 or scores[i] > 0)
    )


def explain(
    latent: int,
    corpus: Corpus,
    acts: Acts,
    config: LLMConfig,
    client: Anthropic,
    run_python: RunPython,
) -> Transcript:
    """Run the refinement rounds for one latent."""
    prompt: FeaturePrompt = FeaturePrompt.build(corpus, acts, latent, config)
    transcript: Transcript = Transcript(latent=latent)
    messages: list[dict[str, Any]] = transcript.messages

    def ask() -> dict[str, Any]:
        """Send the conversation so far and add the reply's cost to the bill."""
        response: dict[str, Any] = client.messages.create(
            model=config.model,
            max_tokens=config.max_tokens,
            messages=cast("list[MessageParam]", messages),
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": "low"},
        ).model_dump(mode="json")
        usage: dict[str, int] = response["usage"]
        transcript.cost += (
            usage["input_tokens"] * config.prices[0]
            + usage["output_tokens"] * config.prices[1]
        ) / 1e6
        return response

    # A refusal is usually about the examples shown, so the last message can be
    # redrawn with other examples. Messages that carry no examples cannot.
    redraw: Callable[[int], str] | None = prompt.initial
    messages.append({"role": "user", "content": prompt.initial()})
    turn: int
    for turn in range(config.rounds):
        response: dict[str, Any] = ask()
        draw: int
        for draw in (1, 2):
            if response["stop_reason"] != "refusal" or redraw is None:
                break
            messages[-1] = {"role": "user", "content": redraw(draw)}
            response = ask()
        stop: str = response["stop_reason"]
        transcript.stops.append(stop)
        if stop == "refusal":
            break
        blocks: list[dict[str, Any]] = response["content"]
        text: str = "\n".join(b["text"] for b in blocks if b["type"] == "text")
        if stop == "max_tokens":
            thinking: str = "\n".join(
                b["thinking"] for b in blocks if b["type"] == "thinking"
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": text if text.strip() else "(cut off before any answer)",
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": render(
                        "refine_feature_cutoff_turn", {"thinking": thinking}
                    ),
                }
            )
            redraw = None
            continue
        program: Program = Program(
            latent=latent,
            kind="python",
            family="llm",
            source=extract_python(text) or "(no answer)",
        )
        fit: Scored = score(program, corpus, acts, "fit", run_python)
        tune: Scored = score(program, corpus, acts, "tune", run_python)
        transcript.attempts.append(
            Attempt(
                turn=turn,
                source=program.source,
                fit=fit.metrics.wf1,
                tune=None if tune.error is not None else tune.metrics.wf1,
                error=fit.error,
            )
        )
        if turn + 1 == config.rounds:
            break
        # Reply blocks go back whole, signed thinking included.
        messages.append(
            {
                "role": "assistant",
                "content": blocks
                if text.strip()
                else [*blocks, {"type": "text", "text": "(no answer)"}],
            }
        )
        if fit.error is not None:
            redraw = None
            messages.append(
                {
                    "role": "user",
                    "content": render(
                        "refine_feature_error_turn", {"execution_error": fit.error}
                    ),
                }
            )
        else:

            def redraw(draw: int, fit: Scored = fit, turn: int = turn) -> str:
                """Render this round's feedback, with other windows on a redraw."""
                return prompt.feedback(fit.fires, turn, draw)

            messages.append({"role": "user", "content": redraw(0)})
    transcript.chosen = choose(transcript.attempts)
    return transcript
