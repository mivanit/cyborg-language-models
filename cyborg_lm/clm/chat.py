"""One prompt, continued twice: by the untouched model, and by the model with its early blocks replaced.

"Talking to" either is plain continuation. The model is a pretrained one, not
a chat model, so there is no chat template: the prompt is tokenised as it is,
BOS goes in front, and each of the two samples what comes next, a token at a
time, until it has ``new_tokens`` of them or produces the end-of-sequence
token. The whole sequence goes through the model again at every step.

The two share their sampling noise. At each step one draw of Gumbel noise is
added to both models' scores, so where the two give the same distribution they
pick the same token, and their texts part only where the models differ.

``generate`` yields one record per step, ``converse`` is the session in a
terminal, and ``serve`` the web page with the JSON it calls. A checkpoint that
fires on programs has them run live on every token it reads
(``cyborg_lm.clm.replacement.live``); the records name the latents whose
programs fired on each token of the replaced model's text.

Token text is the vocabulary's spelling with real spaces: what programs read.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import quote

import numpy as np
import torch
from jaxtyping import Bool, Float
from torch import Tensor
from transformers import PreTrainedTokenizerBase

from cyborg_lm.clm.config import ChatConfig, Sampling
from cyborg_lm.clm.replacement.benchmarks import LogitsOf, replaced_logits
from cyborg_lm.clm.replacement.checkpoints import FiringSource
from cyborg_lm.clm.replacement.experiments import oracle
from cyborg_lm.clm.replacement.live import Fire, LiveError, NewFires
from cyborg_lm.core.data import Rows
from cyborg_lm.core.model import Bundle, Residual, Tokens
from cyborg_lm.core.replacement.masks import Fired, Firings
from cyborg_lm.core.replacement.model import Replacement

FIELDS: set[str] = {
    "prompt",
    "new_tokens",
    "temperature",
    "top_k",
    "top_p",
    "dry",
    "seed",
}
"""The JSON fields ``POST /generate`` takes: the prompt, and those of ``Sampling``."""

DRY_BASE: float = 1.75
"""How fast the DRY penalty grows with each further repeated token."""
DRY_ALLOWED: int = 2
"""The longest repeated stretch that the DRY penalty leaves alone."""


class Refused(ValueError):
    """A prompt or a setting that will not be run; the message says why."""


@dataclass
class Chat:
    """What a session talks to: the model, one checkpoint, and its programs running live.

    ``firing`` says what decides the checkpoint's firings. ``fire`` runs its
    programs on new positions of a sequence and ``latents`` names the latent of
    each program's column; a checkpoint that runs no programs has no columns.
    ``vocab`` is the string of every token id and ``close`` ends whatever
    ``fire`` keeps running.
    """

    name: str
    bundle: Bundle
    tokenizer: PreTrainedTokenizerBase
    vocab: list[str]
    replacement: Replacement
    firing: FiringSource
    fire: Fire
    latents: list[int]
    close: Callable[[], None]
    config: ChatConfig

    @property
    def names(self) -> dict[str, str]:
        """What to call the two models."""
        plain: str = self.bundle.model.cfg.model_name
        return {
            "plain": plain,
            "replaced": f"{plain} with blocks 0 to {self.bundle.layer} replaced "
            f"({self.name})",
        }

    @property
    def links(self) -> dict[str, str]:
        """Where the page links each model's name, and the start of a latent's link.

        An empty string is no link: the site is not set, or has no run for
        this checkpoint. The replaced model links its page on the site
        (``model.html?m=<checkpoint name>``, the ids of the site's Models page).
        A latent's link is ``latent`` followed by its index.
        """
        site: str = self.config.site
        run: str = self.config.site_runs.get(self.name, "")
        return {
            "plain": self.config.model_page,
            "replaced": f"{site}model.html?m={quote(self.name)}"
            if site and run
            else "",
            "latent": f"{site}feature.html?cap=131072&latent=" if site else "",
        }


def no_programs(strings: list[str], start: int) -> tuple[NewFires, int]:
    """The ``Fire`` of a checkpoint that runs no programs: no columns, no failures."""
    return np.zeros((len(strings) - start, 0), dtype=bool), 0


@dataclass
class Grown:
    """Where the programs fire on one sequence as it grows: a row per token.

    The first row is BOS, where nothing fires. ``failed`` counts the times a
    program failed at a position.
    """

    fire: Fire
    fired: Bool[np.ndarray, "tokens columns"]
    strings: list[str] = field(default_factory=list)
    failed: int = 0

    def extend(self, strings: list[str]) -> None:
        """Add tokens and run the programs on just those positions."""
        start: int = len(self.strings)
        self.strings += strings
        new: NewFires
        failed: int
        new, failed = self.fire(self.strings, start)
        self.fired = np.concatenate([self.fired, new])
        self.failed += failed

    def firings(self, rows: Rows, tokens: Tokens, residual: Residual) -> Fired:
        """The firings of the sequence so far, as a replacement reads them."""
        return torch.from_numpy(self.fired[None]).to(residual.device).float()

    def named(self, latents: list[int], last: int) -> list[list[int]]:
        """For each of the last ``last`` tokens, the latents whose programs fired on it."""
        return [
            sorted({latents[column] for column in np.flatnonzero(row)})
            for row in self.fired[len(self.fired) - last :]
        ]


def noise(seed: int, step: int, vocab: int) -> Float[Tensor, " vocab"]:
    """The Gumbel noise of one step, the same for both models."""
    state: int = int(np.random.SeedSequence([seed, step]).generate_state(1)[0])
    uniform: Float[Tensor, " vocab"] = torch.rand(
        vocab, generator=torch.Generator().manual_seed(state), dtype=torch.float64
    )
    return -torch.log(-torch.log(uniform.clamp_min(1e-300)))


def suffix_matches(sequence: list[int]) -> list[int]:
    """For each earlier end ``e``, how many tokens ``sequence[:e]`` and the whole share at their ends.

    Entry ``j`` (from 1) is for ``e = len(sequence) - j``; entry 0 is unused.
    This is the Z-array of the reversed sequence, built in linear time.
    """
    backwards: list[int] = sequence[::-1]
    n: int = len(backwards)
    z: list[int] = [0] * n
    left: int = 0
    right: int = 0
    i: int
    for i in range(1, n):
        if i < right:
            z[i] = min(right - i, z[i - left])
        while i + z[i] < n and backwards[z[i]] == backwards[i + z[i]]:
            z[i] += 1
        if i + z[i] > right:
            left, right = i, i + z[i]
    return z


def dry_penalty(
    sequence: list[int], vocab: int, multiplier: float
) -> Float[Tensor, " vocab"]:
    """The DRY penalty of each possible next token, given the tokens so far.

    A token that would extend a stretch of ``n`` tokens which already
    appeared, followed by that token, loses ``multiplier * DRY_BASE ** (n -
    DRY_ALLOWED)`` from its score when ``n`` is at least ``DRY_ALLOWED``
    (Weidmann's DRY sampler, without its sequence breakers). The penalty
    is subtracted, so it does not depend on where a model's scores sit.
    """
    penalty: Float[Tensor, " vocab"] = torch.zeros(vocab, dtype=torch.float64)
    matched: list[int] = suffix_matches(sequence)
    j: int
    for j in range(1, len(sequence)):
        if matched[j] >= DRY_ALLOWED:
            token: int = sequence[len(sequence) - j]
            amount: float = multiplier * DRY_BASE ** (matched[j] - DRY_ALLOWED)
            penalty[token] = max(float(penalty[token]), amount)
    return penalty


def sample(
    logits: Float[Tensor, " vocab"],
    drawn: Float[Tensor, " vocab"],
    sampling: Sampling,
    sequence: list[int],
) -> int:
    """Pick the next token after ``sequence`` (the tokens read so far, without BOS).

    The DRY penalty comes off first. At temperature zero the likeliest token
    is taken; otherwise the scores are scaled, cut to the top-k and then the
    top-p tokens, and the best score after adding the noise wins. Adding
    Gumbel noise to scores and taking the best is a draw from their softmax,
    so two models given the same noise agree wherever their scores do.
    """
    scores: Float[Tensor, " vocab"] = logits.double().cpu()
    if sampling.dry:
        scores = scores - dry_penalty(sequence, len(scores), sampling.dry)
    if sampling.temperature == 0:
        return int(scores.argmax())
    scores = scores / sampling.temperature
    if sampling.top_k:
        scores[scores.argsort(descending=True)[sampling.top_k :]] = -torch.inf
    if sampling.top_p < 1:
        order: Tensor = scores.argsort(descending=True)
        chances: Float[Tensor, " vocab"] = scores[order].softmax(0)
        # keep a token while the likelier ones before it add up to less than top_p
        scores[order[chances.cumsum(0) - chances >= sampling.top_p]] = -torch.inf
    return int((scores + drawn).argmax())


def special_ids(tokenizer: PreTrainedTokenizerBase) -> set[int]:
    """The tokens the tokenizer marks as special, which typed text can spell.

    For Gemma these are BOS, EOS, padding, the unknown token and the turn and
    image markers. The replacement was trained on text without them, and one
    of the image markers has no row in the model's embedding.
    """
    return {tokenizer.bos_token_id, tokenizer.eos_token_id} | {
        token
        for token, added in tokenizer.added_tokens_decoder.items()
        if added.special
    }


def generate(chat: Chat, prompt: str, sampling: Sampling) -> Iterator[dict[str, Any]]:
    """Continue a prompt with both models, a record per step.

    The first record is the prompt: its tokens' text, and for each the latents
    whose programs fire on it. Every later record is one step: the text of the
    token each model added (``None`` once that model has stopped), the latents
    whose programs fire on the replaced model's new token, the number of times
    a program has failed at a position so far, and the seconds since the first
    step began. A prompt or setting that cannot be run raises ``Refused``
    before the first record.
    """
    bos: int = chat.tokenizer.bos_token_id
    eos: int = chat.tokenizer.eos_token_id
    ids: list[int] = chat.tokenizer.encode(prompt, add_special_tokens=False)
    longest: int = chat.config.max_tokens
    if not ids:
        raise Refused("the prompt is empty")
    if special_ids(chat.tokenizer).intersection(ids):
        raise Refused("the prompt contains a special token")
    if (
        sampling.new_tokens < 1
        or min(sampling.temperature, sampling.top_k, sampling.dry, sampling.seed) < 0
        or not 0 < sampling.top_p <= 1
    ):
        raise Refused(
            "new_tokens must be at least 1, top_p above 0 and at most 1, "
            "the other settings at least 0"
        )
    if 1 + len(ids) + sampling.new_tokens > longest:
        raise Refused(
            f"{len(ids)} prompt tokens and {sampling.new_tokens} new ones, with BOS, "
            f"are more than the {longest} tokens allowed ([chat] max_tokens)"
        )
    grown: Grown = Grown(chat.fire, np.zeros((1, len(chat.latents)), dtype=bool))
    grown.extend([chat.vocab[token] for token in ids])
    yield {
        "prompt": list(grown.strings),
        "fired": grown.named(chat.latents, len(ids)),
        "failed": grown.failed,
    }
    members: list[int] = chat.replacement.members.tolist()
    firings: Firings = (
        oracle(chat.bundle.sae, members) if chat.firing == "oracle" else grown.firings
    )
    logits_of: dict[str, LogitsOf] = {
        "plain": lambda rows, tokens: chat.bundle.model(tokens),
        "replaced": replaced_logits(chat.bundle, chat.replacement, firings),
    }
    sequences: dict[str, list[int]] = {name: [bos, *ids] for name in logits_of}
    running: list[str] = list(logits_of)
    started: float = time.perf_counter()
    step: int
    for step in range(sampling.new_tokens):
        drawn: Float[Tensor, " vocab"] = noise(
            sampling.seed, step, chat.bundle.model.cfg.d_vocab_out
        )
        added: dict[str, str] = {}
        name: str
        for name in running:
            tokens: Tokens = torch.tensor([sequences[name]], device=chat.bundle.device)
            token: int = sample(
                logits_of[name](np.zeros(1, dtype=np.int64), tokens)[0, -1],
                drawn,
                sampling,
                sequences[name][1:],
            )
            sequences[name].append(token)
            added[name] = chat.vocab[token]
        fired: list[int] = []
        if "replaced" in added:
            grown.extend([added["replaced"]])
            fired = grown.named(chat.latents, 1)[0]
        running = [name for name in running if sequences[name][-1] != eos]
        yield {
            "step": step,
            "plain": added.get("plain"),
            "replaced": added.get("replaced"),
            "fired": fired,
            "failed": grown.failed,
            "seconds": time.perf_counter() - started,
        }
        if not running:
            return


def typed_prompts() -> Iterator[str]:
    """Prompts typed at the terminal, until an empty one or the end of input.

    A line that ends in a backslash goes on with the next line, so a prompt
    can have several lines.
    """
    while True:
        print("\nprompt> ", end="", flush=True)
        lines: list[str] = [sys.stdin.readline().rstrip("\n")]
        while lines[-1].endswith("\\"):
            lines[-1] = lines[-1][:-1]
            print("      > ", end="", flush=True)
            lines.append(sys.stdin.readline().rstrip("\n"))
        prompt: str = "\n".join(lines)
        if not prompt:
            return
        yield prompt


def converse(chat: Chat, prompts: Iterable[str], write: Callable[[str], None]) -> None:
    """Continue each prompt with both models and write the two texts, one after the other.

    Under them goes one line: for how many tokens the two agreed, the time per
    step, and the program failures (the times a program failed at a position
    of the replaced model's text). A prompt that is refused is answered with
    the reason, and the session carries on.
    """
    prompt: str
    name: str
    for prompt in prompts:
        texts: dict[str, str] = {"plain": "", "replaced": ""}
        agreed: int = 0
        parted: bool = False
        record: dict[str, Any] = {}
        try:
            for record in generate(chat, prompt, chat.config.sampling):
                if "step" not in record:
                    continue
                for name in texts:
                    texts[name] += record[name] or ""
                parted = parted or record["plain"] != record["replaced"]
                agreed += not parted
        except Refused as refusal:
            write(f"refused: {refusal}")
            continue
        for name in texts:
            write(f"\n{chat.names[name]}:\n{texts[name]}")
        write(
            f"\nthe same for the first {agreed} of {record['step'] + 1} tokens; "
            f"{1000 * record['seconds'] / (record['step'] + 1):.0f} ms per token; "
            f"{record['failed']} program failures"
        )


def rollout(chat: Chat, prompt: str, sampling: Sampling) -> dict[str, Any]:
    """One prompt continued by both models, as one JSON-ready record.

    ``records`` are those of ``generate``, without their timing, so that the
    same checkpoint, prompt and settings give the same record anywhere.
    """
    records: list[dict[str, Any]] = [
        {key: value for key, value in record.items() if key != "seconds"}
        for record in generate(chat, prompt, sampling)
    ]
    return {
        "checkpoint": chat.name,
        "names": chat.names,
        "firing": chat.firing,
        "prompt": prompt,
        "sampling": asdict(sampling),
        "records": records,
    }


def make_handler(chat: Chat) -> type[BaseHTTPRequestHandler]:
    """The handler of the page's three routes.

    ``GET /`` is the page: one HTML file with its script and style inside,
    which loads nothing else. ``GET /info`` says what is being served and the
    configured sampling settings. ``POST /generate`` takes exactly ``FIELDS``
    as JSON and answers with the records of ``generate``, one JSON object per
    line, each sent as soon as it exists. A request that is refused gets
    status 400 and ``{"error": why}``. If the workers fail, the stream ends
    with an ``{"error": why}`` line, or the status is 500 if nothing was sent
    yet. Closing the connection stops a generation.
    """
    page: bytes = (files("cyborg_lm.clm") / "chat.html").read_bytes()
    info: dict[str, Any] = {
        "names": chat.names,
        "firing": chat.firing,
        "programs": len(chat.latents),
        "max_tokens": chat.config.max_tokens,
        "new_tokens": chat.config.new_tokens,
        "temperature": chat.config.temperature,
        "top_k": chat.config.top_k,
        "top_p": chat.config.top_p,
        "dry": chat.config.dry,
        "seed": chat.config.seed,
        "links": chat.links,
    }

    class Handler(BaseHTTPRequestHandler):
        """Map the three routes onto the page, the description and ``generate``."""

        def reply(self, status: int, kind: str, body: bytes) -> None:
            """Send a whole reply at once."""
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def reply_json(self, status: int, body: dict[str, Any]) -> None:
            """Send a JSON reply."""
            self.reply(status, "application/json", json.dumps(body).encode())

        def do_GET(self) -> None:
            """Serve the page, or describe what it talks to."""
            if self.path == "/":
                self.reply(200, "text/html; charset=utf-8", page)
            elif self.path == "/info":
                self.reply_json(200, info)
            else:
                self.reply_json(404, {"error": f"nothing at {self.path}"})

        def do_POST(self) -> None:
            """Continue a prompt, a line of JSON per step."""
            if self.path != "/generate":
                self.reply_json(404, {"error": f"nothing at {self.path}"})
                return
            size: int = int(self.headers["Content-Length"])
            body: dict[str, Any] = json.loads(self.rfile.read(size))
            records: Iterator[dict[str, Any]]
            first: dict[str, Any]
            try:
                if set(body) != FIELDS:
                    raise Refused(f"send exactly {sorted(FIELDS)}")
                records = generate(chat, body.pop("prompt"), Sampling(**body))
                # The prompt is checked, and its programs run, before anything is sent.
                first = next(records)
            except Refused as refusal:
                self.reply_json(400, {"error": str(refusal)})
                return
            except LiveError as failure:
                self.reply_json(500, {"error": str(failure)})
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            try:
                self.wfile.write(json.dumps(first).encode() + b"\n")
                record: dict[str, Any]
                for record in records:
                    self.wfile.write(json.dumps(record).encode() + b"\n")
            except LiveError as failure:
                self.wfile.write(json.dumps({"error": str(failure)}).encode() + b"\n")
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page closed the connection: its Stop button

    return Handler


def serve(chat: Chat) -> None:
    """Serve the page until interrupted, one request at a time.

    A generation holds the workers from its first token to its last, so
    requests are not answered in parallel.
    """
    server: HTTPServer
    with HTTPServer((chat.config.host, chat.config.port), make_handler(chat)) as server:
        print(f"serving on http://{chat.config.host}:{server.server_port}", flush=True)
        server.serve_forever()
