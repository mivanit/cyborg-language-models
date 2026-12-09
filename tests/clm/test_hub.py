"""Round trips for the published-dataset format: local reader and HTTP range reads against frozen published bytes."""

from __future__ import annotations

import gzip
import io
import json
import re
import tarfile
import time
from collections.abc import Iterator
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any
from urllib.error import HTTPError, URLError

import pytest

from cyborg_lm.clm import hub as hub_module
from cyborg_lm.clm.hub import PLAIN, Entry, Hub, gunzip_one, path_hash

ITEMS: dict[str, Any] = {
    **{
        f"swarm/size/sources/{i:064x}.json": {"source": f"def f{i}(prefix): return {i}"}
        for i in range(40)
    },
    **{
        f"explain/sae/features/rel.sae.{k}.jsonl.gz": b'{"k": %d}\n{"row": 2}\n' % k
        for k in range(25)
    },
    "slices/catalog/7.json": {"latent": 7, "rows": [1, 2, 3]},
    "finetune/logs/ft-a+b@c.jsonl": b'{"kind": "start"}\n',
    "unicode/π.json": {"x": "ü"},
}
PLAINS: dict[str, Any] = {
    "index.json": {"runs": []},
    "swarm/size/catalog.json.gz": {"candidates": [1]},
}
ALIASES: dict[str, str] = {
    f"finetune/programs/sources/00/{0:064x}.json": f"swarm/size/sources/{0:064x}.json",
    "swarm-rare/explain/sae/features/rel.sae.3.jsonl.gz": "explain/sae/features/rel.sae.3.jsonl.gz",
}


def content(value: object) -> bytes:
    """Convert a fixture value to the uncompressed bytes expected from the reader."""
    return (
        value
        if isinstance(value, bytes)
        else json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    )


@pytest.fixture(autouse=True)
def no_real_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the machine's own Hugging Face token away from the local test servers."""
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "no-such-token"))


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Provide a fresh published dataset containing packed, plain, and aliased items."""
    root: Path = tmp_path / "ds"
    with tarfile.open(Path(__file__).parent / "fixtures/hub-v1.tar.gz") as archive:
        archive.extractall(root, filter="data")
    return root


def expected(path: str) -> bytes:
    """Resolve fixture aliases and return their expected uncompressed contents."""
    value: Any = {**ITEMS, **PLAINS}.get(path)
    return content(value if value is not None else ITEMS[ALIASES[path]])


def test_fnv_vectors() -> None:
    """Keep path hashing compatible with standard FNV-1a test vectors."""
    assert path_hash("") == 0xCBF29CE484222325
    assert path_hash("a") == 0xAF63DC4C8601EC8C
    assert path_hash("foobar") == 0x85944171F73967E8


def test_local_round_trip(dataset: Path) -> None:
    """Recover every item locally, preserve aliases, and distinguish absent paths."""
    hub: Hub = Hub.local(dataset)
    path: str
    for path in [*ITEMS, *PLAINS, *ALIASES]:
        assert hub.read(path) == expected(path), path
    assert set(hub.paths()) == set(ITEMS) | set(PLAINS) | set(ALIASES)
    assert list(hub.paths("slices/")) == ["slices/catalog/7.json"]
    assert not hub.exists("swarm/features/7.json")
    with pytest.raises(KeyError):
        hub.read("swarm/features/7.json")
    alias_entry: Entry | None = hub.entry(next(iter(ALIASES)))
    assert alias_entry == hub.entry(ALIASES[next(iter(ALIASES))])


def test_packed_items_are_single_gzip_streams(dataset: Path) -> None:
    """Store packed members as single gzip streams while preserving plain gzip files."""
    hub: Hub = Hub.local(dataset)
    path: str
    for path in ITEMS:
        entry: Entry | None = hub.entry(path)
        assert entry is not None and entry.pack != PLAIN
        assert gunzip_one(hub.stored(path)) == expected(path)
    with pytest.raises(ValueError):
        gunzip_one(gzip.compress(b"a") + gzip.compress(b"b"))
    assert (dataset / "swarm/size/catalog.json.gz").read_bytes() == hub.stored(
        "swarm/size/catalog.json.gz"
    )


def test_tar_extracts_the_original_tree(dataset: Path, tmp_path: Path) -> None:
    """Allow standard tar extraction to recover the original paths and gzipped contents."""
    out: Path = tmp_path / "x"
    tar_path: Path
    tar: tarfile.TarFile
    for tar_path in (dataset / "packs").iterdir():
        with tarfile.open(tar_path) as tar:
            tar.extractall(out, filter="data")
    path: str
    for path in ITEMS:
        stored: Path = out / (path if path.endswith(".gz") else path + ".gz")
        assert gzip.decompress(stored.read_bytes()) == expected(path)


def test_download_refuses_paths_outside_dest(dataset: Path, tmp_path: Path) -> None:
    """A tampered path listing cannot make ``download`` write outside its destination."""
    listing: Path = dataset / "index" / "paths.txt.gz"
    listing.write_bytes(gzip.compress(b"swarm/size/../../../outside.json\n"))
    with pytest.raises(ValueError, match="outside"):
        Hub.local(dataset).download("swarm/size", tmp_path / "dl")
    assert not (tmp_path / "outside.json").exists()


def test_verify_catches_corruption(dataset: Path) -> None:
    """Reject a packed member whose stored compressed bytes have been corrupted."""
    out: Path = dataset
    tar: Path = out / "packs" / "misc.tar"
    data: bytearray = bytearray(tar.read_bytes())
    hub: Hub = Hub.local(out)
    entry: Entry | None = hub.entry("slices/catalog/7.json")
    assert entry is not None
    data[entry.offset + entry.length // 2] ^= 0xFF
    tar.write_bytes(bytes(data))
    with pytest.raises(Exception):
        Hub.local(out).read("slices/catalog/7.json")


class _Server:
    """A static host shaped like HF: ``resolve`` redirects to a signed link that serves byte ranges."""

    def __init__(
        self, root: Path, honor_range: bool = True, token: str | None = None
    ) -> None:
        """Prepare a local HTTP server that can ignore range requests or require a token, as a private repo does."""
        self.root: Path = root
        self.honor_range: bool = honor_range
        self.token: str | None = token
        self.two_hops: bool = False
        # as HF does for small non-LFS files: resolve -> relative /api/resolve-cache/..., served there
        self.resolve_cache: bool = False
        self.resolves: int = 0
        self.links_with_auth: int = 0
        server: _Server = self

        class Handler(BaseHTTPRequestHandler):
            """Serve dataset redirects and optionally honor CDN-style byte ranges."""

            def log_message(self, format: str, *args: object) -> None:
                """Silence request logs during tests."""

            def do_HEAD(self) -> None:
                """Return the same headers as GET without sending file contents."""
                self.route(head=True)

            def do_GET(self) -> None:
                """Serve an entire file or the requested byte range."""
                self.route(head=False)

            def route(self, head: bool) -> None:
                """Resolve dataset paths to signed URLs, then serve local file bytes."""
                match: re.Match[str] | None = re.match(
                    r"^/datasets/me/data/resolve/rev1/(.+)$", self.path
                )
                auth: str | None = self.headers.get("Authorization")
                if match is not None:
                    if server.token and auth != f"Bearer {server.token}":
                        self.send_response(401)
                        self.end_headers()
                        return
                    if server.two_hops and "hop=1" not in self.path:
                        # as for a renamed repo: first to another resolve URL on this host
                        self.send_response(307)
                        self.send_header("Location", self.path + "?hop=1")
                        self.end_headers()
                        return
                    server.resolves += 1
                    if server.resolve_cache:
                        self.send_response(307)
                        self.send_header(
                            "Location",
                            f"/api/resolve-cache/datasets/me/data/rev1/{match.group(1)}",
                        )
                        self.end_headers()
                        return
                    self.send_response(302)
                    self.send_header(
                        "Location",
                        f"/cdn/{match.group(1).split('?')[0]}?Expires={int(time.time()) + 3600}&Signature=x",
                    )
                    self.end_headers()
                    return
                cached: re.Match[str] | None = re.match(
                    r"^/api/resolve-cache/datasets/me/data/rev1/([^?]+)", self.path
                )
                if (
                    cached is not None
                    and server.token
                    and auth != f"Bearer {server.token}"
                ):
                    self.send_response(401)
                    self.end_headers()
                    return
                if cached is None:
                    server.links_with_auth += auth is not None
                match = cached or re.match(r"^/cdn/([^?]+)", self.path)
                file: Path = server.root / (match.group(1) if match else "-missing-")
                if not file.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                body: bytes = file.read_bytes()
                rng: re.Match[str] | None = re.match(
                    r"bytes=(\d+)-(\d+)", self.headers.get("Range", "")
                )
                if rng is not None and server.honor_range:
                    start: int = int(rng.group(1))
                    end: int = int(rng.group(2))
                    self.send_response(206)
                    self.send_header(
                        "Content-Range", f"bytes {start}-{end}/{len(body)}"
                    )
                    body = body[start : end + 1]
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head:
                    self.wfile.write(body)

        self.httpd: ThreadingHTTPServer = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread: Thread = Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def endpoint(self) -> str:
        """Expose the ephemeral local address used by remote-reader tests."""
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"


@pytest.fixture
def served(dataset: Path) -> Iterator[_Server]:
    """Run the fixture server for one test and shut it down afterward."""
    server: _Server = _Server(dataset)
    server.thread.start()
    yield server
    server.httpd.shutdown()


def test_remote_round_trip_and_link_cache(served: _Server) -> None:
    """Read remote contents correctly while resolving each signed file URL only once."""
    hub: Hub = Hub(repo="me/data", revision="rev1", endpoint=served.endpoint)
    path: str
    for path in [*ITEMS, *PLAINS, *ALIASES]:
        assert hub.read(path) == expected(path), path
    assert not hub.exists("nope.json")
    # one redirect per distinct file (2 packs, 2 plain files, packs.json, paths not read, touched shards)
    touched_shards: int = len(hub._shards)
    assert served.resolves == 2 + len(PLAINS) + 1 + touched_shards
    assert len(list(hub.paths())) == len(ITEMS) + len(PLAINS) + len(ALIASES)


def test_private_repo_token_goes_only_to_resolve(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read a token-protected repo with the token from HF_TOKEN; the signed links never see it."""
    server: _Server = _Server(dataset, token="secret")
    server.thread.start()
    try:
        monkeypatch.setenv("HF_TOKEN", "secret")
        hub: Hub = Hub(repo="me/data", revision="rev1", endpoint=server.endpoint)
        assert hub.read("slices/catalog/7.json") == expected("slices/catalog/7.json")
        assert server.links_with_auth == 0
        monkeypatch.setenv("HF_TOKEN", "")
        anonymous: Hub = Hub(repo="me/data", revision="rev1", endpoint=server.endpoint)
        with pytest.raises(HTTPError, match="401"):
            anonymous.read("slices/catalog/7.json")
        # A resolve URL that itself redirects on GET: the token must not follow the redirect.
        monkeypatch.setenv("HF_TOKEN", "secret")
        server.two_hops = True
        again: Hub = Hub(repo="me/data", revision="rev1", endpoint=server.endpoint)
        assert again.read("slices/catalog/7.json") == expected("slices/catalog/7.json")
        assert server.links_with_auth == 0
        # A small file HF serves through /api/resolve-cache/ needs the token there too.
        server.two_hops = False
        server.resolve_cache = True
        small: Hub = Hub(repo="me/data", revision="rev1", endpoint=server.endpoint)
        assert small.read("slices/catalog/7.json") == expected("slices/catalog/7.json")
    finally:
        server.httpd.shutdown()


def test_a_trickling_body_counts_as_stalled(monkeypatch: pytest.MonkeyPatch) -> None:
    """A body that keeps arriving, but slower than MIN_RATE, raises instead of waiting forever."""
    clock: list[float] = [0.0]

    class Trickle(io.BytesIO):
        """A binary stream that delivers one byte after each timeout interval."""

        def read(self, size: int | None = -1, /) -> bytes:
            """Advance the test clock while keeping the connection alive."""
            clock[0] += (
                hub_module.TIMEOUT
            )  # each small piece takes a whole TIMEOUT to arrive
            return b"x"

    monkeypatch.setattr(hub_module.time, "monotonic", lambda: clock[0])
    with pytest.raises(TimeoutError, match="stalled"):
        hub_module._read_by_deadline(Trickle(), "packs/sources.tar", 1000)


def test_remote_retries_a_dropped_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A timed-out handshake or a 503 is retried; a 404 is not."""
    hub: Hub = Hub(repo="me/data", revision="rev1")
    failures: list[Exception] = [
        URLError(TimeoutError("The handshake operation timed out")),
        HTTPError("u", 503, "busy", Message(), None),
    ]
    calls: list[str] = []

    def flaky(relpath: str, start: int | None, length: int | None) -> bytes:
        calls.append(relpath)
        if failures:
            raise failures.pop(0)
        return b"ok"

    monkeypatch.setattr(hub, "_fetch_remote", flaky)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    assert hub.file("build.json") == b"ok"
    assert len(calls) == 3

    def missing(relpath: str, start: int | None, length: int | None) -> bytes:
        calls.append(relpath)
        raise HTTPError("u", 404, "missing", Message(), None)

    monkeypatch.setattr(hub, "_fetch_remote", missing)
    with pytest.raises(HTTPError):
        hub.file("build.json")
    assert len(calls) == 4


def test_remote_refuses_a_full_response_to_a_range(dataset: Path) -> None:
    """Reject a server's full-file response when the index requested one packed member."""
    server: _Server = _Server(dataset, honor_range=False)
    server.thread.start()
    try:
        hub: Hub = Hub(repo="me/data", revision="rev1", endpoint=server.endpoint)
        with pytest.raises(ValueError, match="range"):
            hub.read("slices/catalog/7.json")
    finally:
        server.httpd.shutdown()


def test_download_writes_plain_files_byte_for_byte(
    dataset: Path, tmp_path: Path
) -> None:
    """Download packed JSON uncompressed while retaining an explicitly plain gzip file."""
    out: Path = Hub.local(dataset).download("swarm/size/", tmp_path / "dl")
    assert (out / "catalog.json.gz").read_bytes() == (
        dataset / "swarm/size/catalog.json.gz"
    ).read_bytes()
    assert (out / f"sources/{0:064x}.json").read_bytes() == expected(
        f"swarm/size/sources/{0:064x}.json"
    )
