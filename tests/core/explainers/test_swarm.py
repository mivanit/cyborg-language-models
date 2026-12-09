"""The swarm scoring server over HTTP, and its ledger."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from helpers import EXACT, LLM, ONLY_B, native

from cyborg_lm.core.collect import Acts
from cyborg_lm.core.config import SwarmConfig
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.explainers.swarm import Swarm, make_server, read_ledger, submitted
from cyborg_lm.core.programs.program import Program
from cyborg_lm.core.programs.score import score


def test_swarm_hands_out_scores_and_remembers(
    tmp_path: Path, corpus: Corpus, acts: Acts
):
    """HTTP claims enforce ownership and scored programs survive a ledger reload."""
    start: Program = Program(latent=0, kind="lists", family="unigram", tokens=["b"])
    score(start, corpus, acts, "tune", native)

    def swarm() -> Swarm:
        """Open the same ledger with the same initial candidate."""
        return Swarm(corpus, acts, LLM, native, tmp_path, {0: start})

    server: ThreadingHTTPServer = make_server(
        swarm(), SwarmConfig(host="127.0.0.1", port=0)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address: str = f"http://127.0.0.1:{server.server_port}"

    def call(path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send a local HTTP request and decode its JSON response."""
        data: bytes | None = None if body is None else json.dumps(body).encode()
        with urllib.request.urlopen(
            urllib.request.Request(address + path, data)
        ) as reply:
            return json.loads(reply.read())

    def submit(agent: str, source: str, extra: bool) -> dict[str, Any]:
        """Submit a program or extra for the fixture's single latent."""
        return call(
            "/score", {"agent": agent, "latent": 0, "source": source, "extra": extra}
        )

    assert call("/next?agent=w1") == {"latent": 0} == call("/next?agent=w1")
    assert call("/next?agent=w2") == {"latent": None}
    seen: dict[str, Any] = call("/feature/0")
    assert "Active(" in seen["prompt"] and seen["best"]["tokens"] == ["b"]
    partial: dict[str, Any] = submit("w1", ONLY_B, extra=True)
    assert 0 < partial["tune"]["wf1"] < 1.0
    assert call("/feature/0")["best"]["tokens"] == ["b"]  # an extra is never the best
    reply: dict[str, Any] = submit("w1", EXACT, extra=False)
    assert reply["tune"]["wf1"] == 1.0 and reply["best_tune"] == 1.0
    assert "val" not in json.dumps(reply)
    for refused in (
        lambda: submit("w2", EXACT, extra=False),  # w2 holds nothing
        lambda: call("/score", {"agent": "w1", "latent": 0, "source": EXACT}),
    ):
        with pytest.raises(urllib.error.HTTPError) as failure:
            refused()
        assert failure.value.code == 409 and "error" in json.loads(failure.value.read())
    call(
        "/release",
        {"agent": "w1", "latent": 0, "status": "done", "note": "b, or a after x"},
    )
    server.shutdown()

    assert [event["event"] for event in read_ledger(tmp_path)] == [
        "claim",
        "score",
        "score",
        "release",
    ]
    extra: Program
    program: Program
    extra, program = submitted(tmp_path)
    assert extra.extra and not program.extra
    assert program.wf1["val"] == 1.0 and program.variant == "w1"
    restarted: Swarm = swarm()
    assert restarted.released == {0} and restarted.best[0].source == EXACT
    assert restarted.next("w3") == {"latent": None}
