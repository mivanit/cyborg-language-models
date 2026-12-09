"""Both models continuing a prompt: sampling, the records, the terminal session, the page's handler."""

from __future__ import annotations

import io
import json
import sys
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from helpers import native
from test_commands import FakeHub, character_bundle, paper_config
from test_pile import CharacterTokenizer
from transformers import PreTrainedTokenizerBase

from cyborg_lm.clm import __main__ as cli, commands
from cyborg_lm.clm.chat import (
    Chat,
    Refused,
    converse,
    dry_penalty,
    generate,
    make_handler,
    no_programs,
    noise,
    sample,
    suffix_matches,
    typed_prompts,
)
from cyborg_lm.clm.config import ChatConfig, PaperConfig, Sampling
from cyborg_lm.clm.replacement.benchmarks import replaced_logits
from cyborg_lm.clm.replacement.checkpoints import FiringSource
from cyborg_lm.clm.replacement.experiments import oracle
from cyborg_lm.clm.replacement.live import Fire, LiveError, NewFires
from cyborg_lm.core.config import Readout, SandboxConfig
from cyborg_lm.core.data import token_strings
from cyborg_lm.core.model import Bundle
from cyborg_lm.core.programs.program import Program, save_programs
from cyborg_lm.core.replacement.masks import Firings
from cyborg_lm.core.replacement.model import Replacement

PAPER: Path = Path(__file__).parents[2] / "paper.toml"
GREEDY: Sampling = Sampling(
    new_tokens=4, temperature=0.0, top_k=0, top_p=1.0, dry=0.0, seed=0
)


def warm(seed: int, top_k: int = 0, temperature: float = 1.0) -> Sampling:
    """Sampling at a temperature, without top-p or DRY."""
    return Sampling(
        new_tokens=4,
        temperature=temperature,
        top_k=top_k,
        top_p=1.0,
        dry=0.0,
        seed=seed,
    )


LATENTS: list[int] = [2, 5, 2]
"""The stand-in's columns: programs for latents 2 and 5, and an extra for latent 2."""


def stand_in(strings: list[str], start: int) -> tuple[NewFires, int]:
    """Programs without a sandbox: on ``a``, after a space, on vowels; ``x`` makes one fail."""
    fired: NewFires = np.array(
        [
            [
                strings[position] == "a",
                position > 0 and strings[position - 1] == " ",
                strings[position] in "aeiou",
            ]
            for position in range(start, len(strings))
        ],
        dtype=bool,
    ).reshape(-1, 3)
    return fired, strings[start:].count("x")


def random_replacement(
    members: list[int], extras: list[int], readout: Readout
) -> Replacement:
    """A replacement with every weight drawn at random: it need only differ from the model."""
    replacement: Replacement = Replacement(16, 8, members, extras, readout, 8, 0)
    generator: torch.Generator = torch.Generator().manual_seed(7)
    for parameter in replacement.parameters():
        parameter.data.normal_(generator=generator)
    replacement.on_values.fill_(1.0)
    return replacement.requires_grad_(False)


def talkative_bundle() -> Bundle:
    """The random character model, kept from producing the fixture's BOS and end tokens.

    Left alone it ends every text at once; a test that wants an ending arranges one.
    """
    bundle: Bundle = character_bundle()
    bundle.model.unembed.b_U[:2] = -100.0
    return bundle


def chat_with(
    firing: FiringSource = "program",
    fire: Fire = stand_in,
    tokenizer: Any = None,
    max_tokens: int = 12,
) -> Chat:
    """A session on the random character model, its programs replaced by ``fire``."""
    latents: list[int] = LATENTS if firing == "program" else []
    members: list[int] = {"program": [2, 5], "oracle": [0, 3, 6], "none": []}[firing]
    # This lightweight test double implements only the tokenizer methods used here.
    selected_tokenizer = cast(
        PreTrainedTokenizerBase, tokenizer or CharacterTokenizer()
    )
    return Chat(
        name="published",
        bundle=talkative_bundle(),
        tokenizer=selected_tokenizer,
        vocab=token_strings(selected_tokenizer),
        replacement=random_replacement(members, latents[2:], "mlp2"),
        firing=firing,
        fire=fire,
        latents=latents,
        close=lambda: None,
        config=ChatConfig(
            host="127.0.0.1",
            port=0,
            workers=2,
            timeout=60.0,
            max_tokens=max_tokens,
            model_page="https://models/plain",
            site="https://site/",
            site_runs={"published": "run1", "other": "run2"},
            new_tokens=4,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            dry=0.0,
            seed=0,
        ),
    )


def steps(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Records without their timing, which no two runs share."""
    return [{k: v for k, v in record.items() if k != "seconds"} for record in records]


def continued(
    chat: Chat, prompt: str, firings: Firings | None, sampling: Sampling
) -> list[str]:
    """A continuation worked out from scratch at every step; ``None`` means the plain model."""
    ids: list[int] = [0, *chat.tokenizer.encode(prompt, add_special_tokens=False)]
    for step in range(sampling.new_tokens):
        tokens: torch.Tensor = torch.tensor([ids])
        logits: torch.Tensor = (
            chat.bundle.model(tokens)
            if firings is None
            else replaced_logits(chat.bundle, chat.replacement, firings)(
                np.zeros(1, dtype=int), tokens
            )
        )
        ids.append(
            sample(logits[0, -1], noise(sampling.seed, step, 130), sampling, ids[1:])
        )
    return [chat.vocab[token] for token in ids[-sampling.new_tokens :]]


def test_sampling_is_greedy_at_zero_and_shares_its_noise_otherwise():
    """One draw of noise picks the same token for equal scores, within the top k."""
    logits: torch.Tensor = torch.randn(130, generator=torch.Generator().manual_seed(1))
    hot: Sampling = warm(3, temperature=1.5)
    narrow: Sampling = warm(3, top_k=4, temperature=1.5)
    assert sample(logits, noise(0, 0, 130), GREEDY, []) == int(logits.argmax())
    assert torch.equal(noise(3, 5, 130), noise(3, 5, 130))
    assert not torch.equal(noise(3, 5, 130), noise(3, 6, 130))
    assert not torch.equal(noise(3, 5, 130), noise(4, 5, 130))
    drawn: list[int] = [
        sample(logits, noise(3, step, 130), hot, []) for step in range(60)
    ]
    assert drawn == [
        sample(logits.clone(), noise(3, step, 130), hot, []) for step in range(60)
    ]
    assert len(set(drawn)) > 10, "a warm temperature spreads over many tokens"
    best: set[int] = set(logits.topk(4).indices.tolist())
    picked: set[int] = {
        sample(logits, noise(3, step, 130), narrow, []) for step in range(60)
    }
    assert 1 < len(picked) and picked <= best
    # Noise added to scores draws from their softmax: two equal tokens, one hopeless.
    three: torch.Tensor = torch.tensor([0.0, 0.0, -50.0])
    counts: np.ndarray = np.bincount(
        [sample(three, noise(0, step, 3), hot, []) for step in range(200)],
        minlength=3,
    )
    assert counts[2] == 0 and min(counts[0], counts[1]) > 60


def test_top_p_keeps_the_fewest_likeliest_tokens_that_reach_it():
    """Probabilities 0.5, 0.3, 0.15, 0.05: top-p 0.7 keeps two, 0.85 three."""
    logits: torch.Tensor = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()
    for top_p, kept in ((0.4, 1), (0.7, 2), (0.85, 3), (0.97, 4), (1.0, 4)):
        sampling: Sampling = Sampling(
            new_tokens=1, temperature=1.0, top_k=0, top_p=top_p, dry=0.0, seed=0
        )
        picked: set[int] = {
            sample(logits, noise(0, step, 4), sampling, []) for step in range(300)
        }
        assert picked == set(range(kept)), (top_p, picked)


def test_dry_penalises_the_token_that_would_repeat_a_stretch():
    """After "a b c x a b", the token "c" would make "a b c" again; DRY pushes it down."""
    a, b, c, x = 0, 1, 2, 3
    sequence: list[int] = [a, b, c, x, a, b]
    assert suffix_matches(sequence)[1:] == [0, 0, 0, 2, 0]
    penalty: torch.Tensor = dry_penalty(sequence, 5, 0.8)
    # "a b" (2 tokens) matched before "c": 0.8 * 1.75 ** (2 - 2)
    assert penalty.tolist() == pytest.approx([0.0, 0.0, 0.8, 0.0, 0.0])
    longer: torch.Tensor = dry_penalty([a, b, c, x, x, a, b, c], 5, 1.0)
    # "a b c" (3 tokens) appeared before, followed by "x": 1.0 * 1.75 ** (3 - 2)
    assert longer.tolist() == pytest.approx([0.0, 0.0, 0.0, 1.75, 0.0])
    assert not dry_penalty([a, b, a], 5, 1.0).any(), "one repeated token is allowed"

    # The likeliest token, "c", would repeat; with DRY on, greedy picks the next one.
    logits: torch.Tensor = torch.tensor([0.0, 0.0, 1.0, 0.5, 0.0])
    with_dry: Sampling = Sampling(
        new_tokens=1, temperature=0.0, top_k=0, top_p=1.0, dry=0.8, seed=0
    )
    assert sample(logits, noise(0, 0, 5), GREEDY, sequence) == c
    assert sample(logits, noise(0, 0, 5), with_dry, sequence) == x


def test_both_models_continue_a_prompt_and_name_the_latents_that_fired():
    """Each step adds a token to both texts, and the replaced model reads its own programs."""
    chat: Chat = chat_with()
    records: list[dict[str, Any]] = list(generate(chat, "a cax", GREEDY))
    assert records[0] == {
        "prompt": ["a", " ", "c", "a", "x"],
        "fired": [[2], [], [5], [2], []],
        "failed": 1,
    }
    assert [record["step"] for record in records[1:]] == [0, 1, 2, 3]
    plain: list[str] = [record["plain"] for record in records[1:]]
    replaced: list[str] = [record["replaced"] for record in records[1:]]
    assert plain == continued(chat, "a cax", None, GREEDY)

    def from_scratch(rows: Any, tokens: torch.Tensor, residual: Any) -> torch.Tensor:
        """The stand-in run on the whole sequence again, with a silent BOS in front."""
        strings: list[str] = [chat.vocab[token] for token in tokens[0, 1:].tolist()]
        fired: torch.Tensor = torch.from_numpy(stand_in(strings, 0)[0]).float()
        return torch.cat([torch.zeros(1, 3), fired])[None]

    assert replaced == continued(chat, "a cax", from_scratch, GREEDY)
    assert plain != replaced, "a random replacement changes what comes next"
    whole: NewFires = stand_in(records[0]["prompt"] + replaced, 0)[0]
    for place, record in enumerate(records[1:], start=5):
        named: set[int] = {LATENTS[column] for column in np.flatnonzero(whole[place])}
        assert record["fired"] == sorted(named)
    assert records[-1]["failed"] == 1 + sum(text == "x" for text in replaced)
    seconds: list[float] = [record["seconds"] for record in records[1:]]
    assert seconds == sorted(seconds) and seconds[0] > 0
    assert steps(list(generate(chat, "a cax", GREEDY))) == steps(records)

    for sampling in (
        warm(1),
        Sampling(new_tokens=4, temperature=1.0, top_k=8, top_p=0.9, dry=0.8, seed=1),
    ):
        again: list[dict[str, Any]] = list(generate(chat, "a cax", sampling))
        assert steps(again) == steps(list(generate(chat, "a cax", sampling)))
        assert [r["plain"] for r in again[1:]] == continued(
            chat, "a cax", None, sampling
        )
    assert steps(list(generate(chat, "a cax", warm(1)))) != steps(
        list(generate(chat, "a cax", warm(2)))
    )


def test_checkpoints_without_programs_run_none():
    """A readout alone and an oracle fire from no program, and report none."""
    for firing in ("none", "oracle"):
        chat: Chat = chat_with(firing, no_programs)
        records: list[dict[str, Any]] = list(generate(chat, "ab", GREEDY))
        assert records[0] == {"prompt": ["a", "b"], "fired": [[], []], "failed": 0}
        assert all(r["fired"] == [] and r["failed"] == 0 for r in records[1:])
        firings: Firings = {
            "none": lambda rows, tokens, residual: torch.zeros(*tokens.shape, 0),
            "oracle": oracle(chat.bundle.sae, [0, 3, 6]),
        }[firing]
        assert [r["replaced"] for r in records[1:]] == continued(
            chat, "ab", firings, GREEDY
        )


def test_a_model_stops_at_the_end_token_and_bad_requests_are_refused():
    """The end-of-sequence token ends one text while the other goes on; limits are enforced."""
    first: dict[str, Any] = list(generate(chat_with(), "a cax", GREEDY))[1]
    last: str = first["plain"]
    assert last != first["replaced"]

    class Ending(CharacterTokenizer):
        """The plain model's first token here is the end-of-sequence token."""

        eos_token_id: int = ord(last) + 2

    records: list[dict[str, Any]] = list(
        generate(chat_with(tokenizer=Ending()), "a cax", GREEDY)
    )
    assert [record["plain"] for record in records[1:]] == [last, None, None, None]
    assert all(record["replaced"] not in (None, last) for record in records[1:])

    # Once both have ended there are no more steps: here both are pushed to end at once.
    chat: Chat = chat_with(tokenizer=Ending())
    chat.bundle.model.unembed.b_U[Ending.eos_token_id] = 100.0
    ended: list[dict[str, Any]] = list(generate(chat, "a cax", GREEDY))
    assert len(ended) == 2 and ended[1]["plain"] == ended[1]["replaced"] == last

    class Starting(CharacterTokenizer):
        """A tokenizer whose BOS can be typed."""

        bos_token_id: int = ord("b") + 2

    class Marked(CharacterTokenizer):
        """A tokenizer with two added tokens, of which only "c" is special."""

        added_tokens_decoder: dict[int, Any] = {
            ord("a") + 2: SimpleNamespace(special=False),
            ord("c") + 2: SimpleNamespace(special=True),
        }

    chat = chat_with()
    cold: Sampling = warm(0, temperature=-1.0)
    assert next(generate(chat_with(tokenizer=Marked()), "ab", GREEDY))["prompt"]
    for refused, prompt, sampling, why in (
        (chat, "", GREEDY, "empty"),
        (chat_with(tokenizer=Starting()), "abc", GREEDY, "special token"),
        (chat_with(tokenizer=Marked()), "abc", GREEDY, "special token"),
        (chat, "abcdefgh", GREEDY, r"more than the 12 tokens allowed"),
        (chat, "ab", replace(GREEDY, new_tokens=0), "least"),
        (chat, "ab", cold, "least"),
        (chat, "ab", replace(GREEDY, dry=-0.1), "least"),
        (chat, "ab", replace(GREEDY, top_p=0.0), "top_p"),
        (chat, "ab", replace(GREEDY, top_p=1.5), "top_p"),
    ):
        with pytest.raises(Refused, match=why):
            next(generate(refused, prompt, sampling))
    assert len(list(generate(chat, "abcdefg", GREEDY))) == 5  # exactly 12 tokens


def test_the_terminal_session_writes_both_texts_and_carries_on_after_a_refusal():
    """Each prompt gets the two continuations and a line of counts; a refusal gets its reason."""
    chat: Chat = chat_with()
    lines: list[str] = []
    converse(chat, ["a cax", "far too long a prompt", "ab"], lines.append)
    records: list[dict[str, Any]] = list(generate(chat, "a cax", GREEDY))
    plain: str = "".join(record["plain"] for record in records[1:])
    replaced: str = "".join(record["replaced"] for record in records[1:])
    same: list[bool] = [r["plain"] == r["replaced"] for r in records[1:]]
    agreed: int = (same + [False]).index(False)
    assert lines[0] == f"\ncustom:\n{plain}"
    assert lines[1] == f"\ncustom with blocks 0 to 0 replaced (published):\n{replaced}"
    assert lines[2].startswith(f"\nthe same for the first {agreed} of 4 tokens; ")
    assert " ms per token; " in lines[2]
    assert lines[2].endswith(f"{records[-1]['failed']} program failures")
    assert lines[3].startswith("refused: 21 prompt tokens and 4 new ones")
    assert len(lines) == 7 and lines[4].startswith("\ncustom:\n")


def test_typed_prompts_join_lines_that_end_in_a_backslash(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """One prompt per line, a trailing backslash carrying on; an empty line ends the session."""
    monkeypatch.setattr(sys, "stdin", io.StringIO("one\ntwo \\\n\\\nthree\n\nnever\n"))
    assert list(typed_prompts()) == ["one", "two \n\nthree"]
    assert capsys.readouterr().out.count("prompt> ") == 3


class Wire:
    """Stands in for a connection: the request to read, and whatever is written back."""

    def __init__(self, request: bytes) -> None:
        """Hold one request's bytes."""
        self.incoming: io.BytesIO = io.BytesIO(request)
        self.sent: io.BytesIO = io.BytesIO()

    def makefile(self, *arguments: Any, **options: Any) -> io.BytesIO:
        """The handler reads its request from here."""
        return self.incoming

    def sendall(self, data: bytes) -> None:
        """The handler writes its reply here."""
        self.sent.write(data)


def call(
    handler: type[BaseHTTPRequestHandler], method: str, path: str, body: Any = None
) -> tuple[int, str]:
    """Run the handler on one request, without a socket; the status and what it sent."""
    payload: bytes = b"" if body is None else json.dumps(body).encode()
    head: bytes = (
        f"{method} {path} HTTP/1.0\r\nContent-Length: {len(payload)}\r\n\r\n".encode()
    )
    wire: Wire = Wire(head + payload)
    # Wire supplies the socket operations used by this handler; no server is needed.
    handler(wire, ("127.0.0.1", 0), None)  # ty: ignore[invalid-argument-type]
    status, _, text = wire.sent.getvalue().partition(b"\r\n\r\n")
    return int(status.split()[1]), text.decode()


def test_the_handler_serves_one_page_and_streams_a_line_per_step():
    """The page loads nothing from elsewhere; a generation arrives as lines of JSON."""
    chat: Chat = chat_with()
    handler: type[BaseHTTPRequestHandler] = make_handler(chat)
    status, page = call(handler, "GET", "/")
    assert status == 200 and "<script>" in page and 'fetch("generate"' in page
    for outside in ("http://", "https://", "src=", "<link", "@import", "url("):
        assert outside not in page, outside
    status, text = call(handler, "GET", "/info")
    assert status == 200 and json.loads(text) == {
        "names": {
            "plain": "custom",
            "replaced": "custom with blocks 0 to 0 replaced (published)",
        },
        "firing": "program",
        "programs": 3,
        "max_tokens": 12,
        "new_tokens": 4,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "dry": 0.0,
        "seed": 0,
        "links": {
            "plain": "https://models/plain",
            "replaced": "https://site/model.html?m=published",
            "latent": "https://site/feature.html?cap=131072&latent=",
        },
    }
    body: dict[str, Any] = {
        "prompt": "a cax",
        "new_tokens": 3,
        "temperature": 0.8,
        "top_k": 5,
        "top_p": 0.9,
        "dry": 0.8,
        "seed": 11,
    }
    asked: Sampling = Sampling(
        new_tokens=3, temperature=0.8, top_k=5, top_p=0.9, dry=0.8, seed=11
    )
    status, text = call(handler, "POST", "/generate", body)
    assert status == 200 and text.endswith("\n")
    streamed: list[dict[str, Any]] = [json.loads(line) for line in text.splitlines()]
    assert steps(streamed) == steps(list(generate(chat, "a cax", asked)))
    assert len(streamed) == 4 and "prompt" in streamed[0]

    for refused, why in (
        (body | {"prompt": "abcdefghij"}, "more than the 12 tokens"),
        ({k: v for k, v in body.items() if k != "seed"}, "send exactly"),
        (body | {"extra": 1}, "send exactly"),
    ):
        status, text = call(handler, "POST", "/generate", refused)
        assert status == 400 and why in json.loads(text)["error"]
    assert call(handler, "GET", "/elsewhere")[0] == 404
    assert call(handler, "POST", "/elsewhere", body)[0] == 404


def test_the_handler_reports_workers_that_failed():
    """A failure in mid-stream ends it with an error line; one before it is a 500."""
    calls: list[int] = []

    def failing(strings: list[str], start: int) -> tuple[NewFires, int]:
        """The stand-in, until its third call."""
        calls.append(start)
        if len(calls) >= 3:
            raise LiveError("the sandbox workers did not answer")
        return stand_in(strings, start)

    handler: type[BaseHTTPRequestHandler] = make_handler(chat_with(fire=failing))
    body: dict[str, Any] = {
        "prompt": "ab",
        "new_tokens": 4,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "dry": 0.0,
        "seed": 0,
    }
    status, text = call(handler, "POST", "/generate", body)
    lines: list[dict[str, Any]] = [json.loads(line) for line in text.splitlines()]
    assert status == 200 and calls == [0, 2, 3]
    assert [sorted(line)[0] for line in lines] == ["failed", "failed", "error"]
    assert lines[-1] == {"error": "the sandbox workers did not answer"}
    status, text = call(handler, "POST", "/generate", body)
    assert status == 500 and json.loads(text) == lines[-1]


def test_the_commands_open_a_published_checkpoint_and_close_its_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """``chat`` loads a checkpoint by name, runs its programs' columns, and shuts them down."""
    config: PaperConfig = paper_config(tmp_path)
    config.sandbox = SandboxConfig(
        wasmtime="no-such-wasmtime", timeout=1.0, memory_mb=64, windows_per_process=1
    )
    hub: FakeHub = FakeHub()
    programs: list[Program] = [
        Program(
            latent=latent, kind="python", family="swarm", extra=extra, source=source
        )
        for latent, extra, source in (
            (2, False, "def feature(prefix):\n    return prefix[-1] == 'a'\n"),
            (5, False, "def feature(prefix):\n    return prefix[-2:-1] == [' ']\n"),
            (2, True, "def feature(prefix):\n    return prefix[-1] in 'aeiou'\n"),
        )
    ]
    save_programs(programs, config.run / "programs.jsonl")
    weights: dict[str, torch.Tensor] = random_replacement(
        [2, 5], [2], "mlp2"
    ).state_dict()
    state: dict[str, torch.Tensor] = {
        name: weights[name] for name in ("A", "c", "W1", "W2", "W", "V", "members")
    }
    state |= {
        "b": weights["bias"],
        "on_value": weights["on_values"][weights["members"]],
    }
    alone: dict[str, torch.Tensor] = random_replacement([], [], "embed1").state_dict()
    for name, kept, record in (
        (
            "checkpoint",
            state,
            {
                "args": {
                    "mask": "program",
                    "param": "vec",
                    "readout": "mlp2",
                    "seed": 0,
                },
                "extra_rules": {"parents": [2]},
            },
        ),
        (
            "alone",
            {name: alone[name] for name in ("A", "c", "members")},
            {"args": {"mask": None, "readout": "embed1", "seed": 0}},
        ),
    ):
        buffer: io.BytesIO = io.BytesIO()
        torch.save(kept, buffer)
        hub.items[f"{name}.pt"] = buffer.getvalue()
        hub.items[f"{name}.json"] = record
    bundle: Bundle = talkative_bundle()
    monkeypatch.setattr(commands, "load", lambda model: bundle)
    monkeypatch.setattr(commands, "open_hub", lambda config: hub)
    monkeypatch.setattr(
        commands,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda name: CharacterTokenizer()),
    )

    # A checkpoint that fires on no program asks for no worker: wasmtime is never looked for.
    readout: Chat = commands.open_chat(config, "alone")
    assert (readout.firing, readout.latents) == ("none", [])
    assert len(list(generate(readout, "ab", GREEDY))) == 5
    readout.close()

    closed: list[int] = []

    def trusted_programs(programs: list[Program], sandbox: Any, chat: Any) -> Any:
        """Stands in for the workers: the same programs, run in this interpreter."""

        def fire(strings: list[str], start: int) -> tuple[NewFires, int]:
            """Every program on the whole sequence, cut to its new positions."""
            if not programs:
                return no_programs(strings, start)
            grid: np.ndarray = np.column_stack(
                [native(program.source, [strings])[0] for program in programs]
            )
            return grid[start:], 0

        return SimpleNamespace(fire=fire, close=lambda: closed.append(len(programs)))

    monkeypatch.setattr(commands, "live_programs", trusted_programs)
    published: Chat = commands.open_chat(config, "published")
    assert (published.firing, published.latents) == ("program", [2, 5, 2])
    assert steps(list(generate(published, "a cax", GREEDY))) == steps(
        list(
            generate(
                chat_with(fire=lambda s, start: (stand_in(s, start)[0], 0)),
                "a cax",
                GREEDY,
            )
        )
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("a cax\n\nnever read\n"))
    commands.chat_command(config, "published")
    printed: str = capsys.readouterr().out
    assert printed.count("prompt> ") == 2 and "never read" not in printed
    assert "custom with blocks 0 to 0 replaced (published):" in printed
    assert "the same for the first" in printed and closed == [3]

    # rollouts: every prompt and run, for each named checkpoint (all of them when none is)
    plan: Path = tmp_path / "rollouts.toml"
    plan.write_text(
        'new_tokens = 3\nseeds = [4, 5]\nprompts = ["a cax", "ab"]\n'
        "[settings.warm]\ntemperature = 1.0\ntop_k = 0\ntop_p = 1.0\ndry = 0.0\n"
        "[settings.cold]\ntemperature = 0.0\ntop_k = 0\ntop_p = 1.0\ndry = 0.0\n"
    )
    commands.rollouts_command(config, plan, [])
    for name in ("published", "alone"):
        lines: list[dict[str, Any]] = [
            json.loads(line)
            for line in (config.run / "rollouts" / f"{name}.jsonl")
            .read_text()
            .splitlines()
        ]
        # each prompt: warm with seeds 4 and 5, then cold once
        assert [
            (line["prompt"], line["setting"], line["sampling"]["seed"])
            for line in lines
        ] == [
            (prompt, setting, seed)
            for prompt in ("a cax", "ab")
            for setting, seed in (("warm", 4), ("warm", 5), ("cold", 4))
        ]
        assert all(line["checkpoint"] == name for line in lines)
        assert lines[0]["sampling"]["new_tokens"] == 3
        assert "seconds" not in lines[0]["records"][1]
    cold: dict[str, Any] = json.loads(
        (config.run / "rollouts" / "published.jsonl").read_text().splitlines()[2]
    )
    assert cold["records"] == steps(
        list(
            generate(
                chat_with(fire=lambda s, start: (stand_in(s, start)[0], 0)),
                "a cax",
                replace(GREEDY, new_tokens=3, seed=4),
            )
        )
    )
    assert closed == [3, 3, 0], "each checkpoint's workers are closed after its prompts"
    texts, runs = commands.rollout_plan(PAPER.with_name("rollouts.toml"))
    assert len(texts) == len(set(texts)) == 29
    assert [(setting, sampling.seed) for setting, sampling in runs] == [
        ("sampled", 0),
        ("sampled", 1),
        ("sampled", 2),
        ("greedy", 0),
    ]
    assert all(sampling.new_tokens == 200 for _, sampling in runs)


def test_the_command_line_and_the_shipped_settings(monkeypatch: pytest.MonkeyPatch):
    """Both commands take a config and a checkpoint; the configs ship Gemma's sampling."""
    asked: list[tuple[str, Sampling, str]] = []
    for command in ("chat", "chat_serve"):
        monkeypatch.setattr(
            commands,
            f"{command}_command",
            lambda config, name, command=command: asked.append(
                (command, config.chat.sampling, name)
            ),
        )
        monkeypatch.setattr(
            sys, "argv", ["cyborg-clm", command, str(PAPER), "pair-mlp-programs-extras"]
        )
        cli.main()
    shipped: Sampling = Sampling(
        new_tokens=200, temperature=1.0, top_k=64, top_p=0.95, dry=0.0, seed=0
    )
    assert asked == [
        ("chat", shipped, "pair-mlp-programs-extras"),
        ("chat_serve", shipped, "pair-mlp-programs-extras"),
    ]
    for name in ("paper.toml", "smoke.toml"):
        config: PaperConfig = PaperConfig.read(PAPER.with_name(name))
        assert config.chat.sampling == shipped and config.chat.max_tokens == 256
        assert config.chat.workers > 0 and config.chat.timeout > 0
    # every published checkpoint has its run on the website
    paper: PaperConfig = PaperConfig.read(PAPER)
    assert set(paper.chat.site_runs) == set(paper.published.checkpoints)
