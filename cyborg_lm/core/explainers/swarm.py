"""Path B: a scoring server that outside agents write programs against.

Workers are ordinary coding agents (see ``swarm/WORKER.md``). Each claims a
latent, reads what it fires on, and submits programs; the server answers with
fit and tune scores and the program's fit mistakes. Every submission is also
scored on val, but that number goes only to the ledger: it decides which
program is kept, so workers must not be able to optimise against it.

A worker may also submit an *extra*: a short program for one nameable part of
what the latent fires on. It is scored the same way but never becomes the
latent's program to beat.

The ledger is an append-only JSON-lines file and the only state. Restarting the
server replays it.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from cyborg_lm.core.collect import Acts
from cyborg_lm.core.config import LLMConfig, SwarmConfig
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.explainers.prompts import FeaturePrompt
from cyborg_lm.core.programs.program import Program, RunPython
from cyborg_lm.core.programs.score import Scored, score


def read_ledger(directory: Path) -> list[dict[str, Any]]:
    """Every event recorded so far, oldest first."""
    ledger: Path = directory / "ledger.jsonl"
    if not ledger.exists():
        return []
    return [json.loads(line) for line in ledger.read_text().splitlines()]


FIELDS: dict[str, set[str]] = {
    "/score": {"agent", "latent", "source", "extra"},
    "/release": {"agent", "latent", "status", "note"},
}
"""The JSON fields each POST route takes."""


class Refused(ValueError):
    """A worker asked for something it may not do; the reply says what."""


def submitted(directory: Path) -> list[Program]:
    """Every program workers submitted, with its fit, tune and val scores."""
    return [
        Program(
            latent=event["latent"],
            kind="python",
            family="swarm",
            extra=event["extra"],
            variant=event["agent"],
            source=(directory / event["file"]).read_text(),
            f1=event["f1"],
            wf1=event["wf1"],
        )
        for event in read_ledger(directory)
        if event["event"] == "score"
    ]


@dataclass
class Swarm:
    """The server's state: who holds which latent, and the best program for each.

    ``best`` starts from the programs earlier stages produced and is what a
    worker is asked to beat. It is ranked on tune, the score workers can see.
    """

    corpus: Corpus
    acts: Acts
    config: LLMConfig
    run_python: RunPython
    directory: Path
    best: dict[int, Program]
    claims: dict[int, str] = field(default_factory=dict)
    released: set[int] = field(default_factory=set)
    attempts: dict[int, int] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        """Replay the ledger so a restarted server carries on where it stopped."""
        event: dict[str, Any]
        for event in read_ledger(self.directory):
            latent: int = event["latent"]
            if event["event"] == "claim":
                self.claims[latent] = event["agent"]
            elif event["event"] == "release":
                del self.claims[latent]
                self.released.add(latent)
            else:
                self.attempts[latent] = self.attempts.get(latent, 0) + 1
        program: Program
        for program in submitted(self.directory):
            self.offer(program)

    def offer(self, program: Program) -> None:
        """Make a submission its latent's best if it beats the current one on tune."""
        current: Program = self.best[program.latent]
        if not program.extra and program.wf1["tune"] > current.wf1["tune"]:
            self.best[program.latent] = program

    def holder(self, agent: str, latent: int) -> None:
        """Refuse an agent acting on a latent it has not claimed."""
        if self.claims.get(latent) != agent:
            raise Refused(f"{agent} has not claimed latent {latent}")

    def record(self, event: dict[str, Any]) -> None:
        """Append one event to the ledger."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with open(self.directory / "ledger.jsonl", "a") as ledger:
            ledger.write(json.dumps(event) + "\n")

    def next(self, agent: str) -> dict[str, Any]:
        """Hand the agent the free latent with the weakest best program.

        Weak latents have the most to gain. An agent that already holds a latent
        gets the same one again.
        """
        with self.lock:
            held: list[int] = [f for f, owner in self.claims.items() if owner == agent]
            if held:
                return {"latent": held[0]}
            free: list[int] = [
                f for f in self.best if f not in self.claims and f not in self.released
            ]
            if not free:
                return {"latent": None}
            latent: int = min(free, key=lambda f: self.best[f].wf1["tune"])
            self.claims[latent] = agent
            self.record({"event": "claim", "agent": agent, "latent": latent})
            return {"latent": latent}

    def feature(self, latent: int) -> dict[str, Any]:
        """What a worker reads before writing: the examples and the program to beat."""
        prompt: FeaturePrompt = FeaturePrompt.build(
            self.corpus, self.acts, latent, self.config
        )
        return {
            "latent": latent,
            "prompt": prompt.initial(),
            "best": self.best[latent].serialize(),
        }

    def score(
        self, agent: str, latent: int, source: str, extra: bool
    ) -> dict[str, Any]:
        """Save a submission, score it, and return what the worker may see."""
        with self.lock:
            self.holder(agent, latent)
            attempt: int = self.attempts.get(latent, 0)
            self.attempts[latent] = attempt + 1
        file: str = f"attempts/{latent}/{attempt}.py"
        (self.directory / file).parent.mkdir(parents=True, exist_ok=True)
        (self.directory / file).write_text(source)
        program: Program = Program(
            latent=latent,
            kind="python",
            family="swarm",
            extra=extra,
            variant=agent,
            source=source,
        )
        fit: Scored = score(program, self.corpus, self.acts, "fit", self.run_python)
        tune: Scored = score(program, self.corpus, self.acts, "tune", self.run_python)
        score(program, self.corpus, self.acts, "val", self.run_python)
        prompt: FeaturePrompt = FeaturePrompt.build(
            self.corpus, self.acts, latent, self.config
        )
        with self.lock:
            self.record(
                {
                    "event": "score",
                    "agent": agent,
                    "latent": latent,
                    "extra": extra,
                    "file": file,
                    "f1": program.f1,
                    "wf1": program.wf1,
                }
            )
            self.offer(program)
            best_tune: float = self.best[latent].wf1["tune"]
        return {
            "file": file,
            "fit": fit.metrics.serialize(),
            "tune": tune.metrics.serialize(),
            "error": fit.error,
            "feedback": prompt.feedback(fit.fires, attempt),
            "best_tune": best_tune,
        }

    def release(
        self, agent: str, latent: int, status: str, note: str
    ) -> dict[str, Any]:
        """End a claim; the latent is not handed out again."""
        with self.lock:
            self.holder(agent, latent)
            del self.claims[latent]
            self.released.add(latent)
            self.record(
                {
                    "event": "release",
                    "agent": agent,
                    "latent": latent,
                    "status": status,
                    "note": note,
                }
            )
            return {"released": latent}


def make_server(swarm: Swarm, config: SwarmConfig) -> ThreadingHTTPServer:
    """Bind the HTTP server that workers talk to.

    ``GET /next?agent=NAME``, ``GET /feature/LATENT``, ``POST /score`` with
    ``{agent, latent, source, extra}`` and ``POST /release`` with
    ``{agent, latent, status, note}``. All bodies and replies are JSON.
    Submissions are scored in parallel, one thread per request. A request the
    swarm refuses is answered with status 409 and ``{"error": why}``.
    """

    class Handler(BaseHTTPRequestHandler):
        """Map the four routes onto the swarm's methods."""

        def reply(self, body: dict[str, Any], status: int = 200) -> None:
            """Send a JSON reply."""
            payload: bytes = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            """Hand out a latent, or describe one."""
            url: Any = urlparse(self.path)
            if url.path == "/next":
                self.reply(swarm.next(parse_qs(url.query)["agent"][0]))
            else:
                self.reply(swarm.feature(int(url.path.removeprefix("/feature/"))))

        def do_POST(self) -> None:
            """Score a submission, or release a claim."""
            size: int = int(self.headers["Content-Length"])
            body: dict[str, Any] = json.loads(self.rfile.read(size))
            try:
                if set(body) != FIELDS[self.path]:
                    raise Refused(f"send exactly {sorted(FIELDS[self.path])}")
                if self.path == "/score":
                    self.reply(swarm.score(**body))
                else:
                    self.reply(swarm.release(**body))
            except Refused as refusal:
                self.reply({"error": str(refusal)}, status=409)

    return ThreadingHTTPServer((config.host, config.port), Handler)


def serve(swarm: Swarm, config: SwarmConfig) -> None:
    """Answer workers until interrupted."""
    server: ThreadingHTTPServer
    with make_server(swarm, config) as server:
        print(
            f"scoring server listening at http://{config.host}:{config.port}",
            flush=True,
        )
        server.serve_forever()
