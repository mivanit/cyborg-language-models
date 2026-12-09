"""Read the published CLM dataset (``mivanitskiy/clm-data-v1``) from Hugging Face or a local copy.

Every item keeps the root-relative path it had in the original data tree, e.g.
``swarm/size/sources/<sha>.json``. A lookup index maps each path to where its bytes live:

- ``index/<xx>.bin``: 256 shards, ``xx`` = the top byte of the path's 64-bit FNV-1a hash. Each shard is
  ``MAGIC``, a little-endian u32 entry count, then ``ENTRY`` records sorted by hash.
- ``index/packs.json``: pack id -> pack file, plus the format version.
- ``index/paths.txt.gz``: every published path, one per line.
- ``packs/<name>.tar``: plain POSIX tars; each member is one item stored as exactly one gzip stream, so
  ``tar x`` rebuilds the original tree with every item gzipped.
- Plain files (pack ``PLAIN``) sit at their own path in the repository, byte for byte.

``Hub.read`` returns an item's decompressed bytes either way. Remote reads use HTTP range requests;
the browser loader in the CLM site implements the same lookup. The external publishing tool writes this layout.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import struct
import time
import zlib
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.client import HTTPResponse, IncompleteRead
from pathlib import Path
from typing import Any, BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, OpenerDirector, Request, build_opener

FORMAT_VERSION: int = 1
MAGIC: bytes = b"CLMIDX01"
COUNT: struct.Struct = struct.Struct("<I")
# hash, pack id, flags, pad, length, offset
ENTRY: struct.Struct = struct.Struct("<QHBxIQ")
PLAIN: int = 0xFFFF
FLAG_GZ_PATH: int = 1
FNV_OFFSET: int = 0xCBF29CE484222325
FNV_PRIME: int = 0x100000001B3
MASK64: int = (1 << 64) - 1
DEFAULT_ENDPOINT: str = "https://huggingface.co"
# refresh a cached signed download link this many seconds before it expires
LINK_MARGIN: float = 120.0
RETRIES: int = 4
# seconds one wait on the network may take; a lossy connection can trickle a few bytes per
# minute and never hit a longer limit, so each request also gets a deadline from its size
TIMEOUT: float = 30.0
# the slowest transfer accepted before a request counts as stalled and is retried, bytes/second
MIN_RATE: float = 50_000.0
CHUNK: int = 1 << 16


def default_token() -> str | None:
    """The Hugging Face token, as the ``hf`` CLI finds it: ``HF_TOKEN``, else the file ``hf auth login`` writes."""
    token: str | None = os.environ.get("HF_TOKEN")
    if token:
        return token
    hf_home: Path = Path(
        os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")
    )
    file: Path = Path(os.environ.get("HF_TOKEN_PATH", hf_home / "token"))
    if not file.is_file():
        return None
    return file.read_text().strip() or None


def _read_by_deadline(response: BinaryIO, relpath: str, size: int) -> bytes:
    """Read a response body, giving up if it arrives slower than ``MIN_RATE`` (``size`` 0 if unknown)."""
    deadline: float = time.monotonic() + TIMEOUT + size / MIN_RATE
    parts: list[bytes] = []
    while chunk := response.read(CHUNK):
        parts.append(chunk)
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"{relpath}: stalled, {sum(map(len, parts))} of {size} bytes"
            )
    return b"".join(parts)


def path_hash(path: str) -> int:
    """64-bit FNV-1a of the UTF-8 root-relative path (no leading slash)."""
    h: int = FNV_OFFSET
    byte: int
    for byte in path.encode("utf-8"):
        h = ((h ^ byte) * FNV_PRIME) & MASK64
    return h


def shard_name(h: int) -> str:
    """Locate the shard selected by the most significant byte of a path hash."""
    return f"index/{h >> 56:02x}.bin"


def gunzip_one(data: bytes) -> bytes:
    """Decompress exactly one gzip stream; trailing bytes are an error."""
    d: zlib._Decompress = zlib.decompressobj(31)
    out: bytes = d.decompress(data) + d.flush()
    if not d.eof or d.unused_data:
        raise ValueError("not exactly one gzip stream")
    return out


@dataclass(frozen=True)
class Entry:
    """An indexed item's pack ID, path flags, stored byte length, and pack offset."""

    pack: int
    flags: int
    length: int
    offset: int


def parse_shard(data: bytes) -> tuple[list[int], list[Entry]]:
    """Decode a shard into parallel hash and entry lists for binary-search lookup."""
    if data[: len(MAGIC)] != MAGIC:
        raise ValueError("not a CLM index shard")
    n: int = COUNT.unpack_from(data, len(MAGIC))[0]
    start: int = len(MAGIC) + COUNT.size
    if len(data) != start + n * ENTRY.size:
        raise ValueError("index shard has the wrong length")
    hashes: list[int] = []
    entries: list[Entry] = []
    h: int
    pack: int
    flags: int
    length: int
    offset: int
    for h, pack, flags, length, offset in ENTRY.iter_unpack(data[start:]):
        hashes.append(h)
        entries.append(Entry(pack, flags, length, offset))
    return hashes, entries


class _NoRedirect(HTTPRedirectHandler):
    """Expose redirect responses so the reader can cache their signed URLs."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        """Decline urllib's automatic redirect handling."""
        return


@dataclass
class Hub:
    """Reader for the published dataset. ``root`` set = local copy; otherwise HF ``repo`` at ``revision``.

    Pin ``revision`` to a commit: pack offsets are only valid for the exact bytes they were built with.
    ``token`` (default: ``default_token()``) reads a private repository; it is sent only to ``endpoint``,
    never to the signed download link a ``resolve`` redirects to.
    """

    repo: str | None = None
    revision: str = "main"
    root: Path | None = None
    endpoint: str = DEFAULT_ENDPOINT
    token: str | None = field(default_factory=default_token, repr=False)
    base_url: str | None = None
    _shards: dict[str, tuple[list[int], list[Entry]]] = field(
        default_factory=dict, repr=False
    )
    _packs: dict[int, str] | None = field(default=None, repr=False)
    _links: dict[str, tuple[str, float]] = field(default_factory=dict, repr=False)
    _paths: list[str] | None = field(default=None, repr=False)

    @classmethod
    def local(cls, root: Path) -> Hub:
        """Open a published dataset directory without making network requests."""
        return cls(root=Path(root))

    @classmethod
    def url(cls, base_url: str) -> Hub:
        """Open a copy at any URL that serves the layout with Range support (a static host, or an HF
        ``.../resolve/<sha>/`` URL)."""
        return cls(base_url=base_url.rstrip("/") + "/")

    def file(self, relpath: str) -> bytes:
        """A layout file's bytes by repository path (``index/00.bin``, ``build.json``), bypassing the index."""
        return self._fetch(relpath)

    # transport ------------------------------------------------------------------------------------
    def _url(self, relpath: str) -> str:
        """Build the repository URL for a root-relative published file."""
        if self.base_url is not None:
            return self.base_url + quote(relpath)
        assert self.repo is not None, "remote Hub needs repo or base_url"
        return f"{self.endpoint}/datasets/{self.repo}/resolve/{self.revision}/{quote(relpath)}"

    def _fetch(
        self, relpath: str, start: int | None = None, length: int | None = None
    ) -> bytes:
        """Read a whole file or exact byte range, retrying rate limits, server errors and network failures."""
        if self.root is not None:
            f: BinaryIO
            with open(self.root / relpath, "rb") as f:
                if start is None:
                    return f.read()
                f.seek(start)
                data: bytes = f.read(length)
            if len(data) != length:
                raise ValueError(f"{relpath}: short read at {start}")
            return data
        attempt: int
        error: HTTPError
        for attempt in range(RETRIES):
            try:
                return self._fetch_remote(relpath, start, length)
            except HTTPError as error:
                if (
                    error.code == 403
                    and self._links.pop(relpath, None) is not None
                    and attempt == 0
                ):
                    continue  # a cached signed link was refused (expired or revoked): resolve again
                if (error.code != 429 and error.code < 500) or attempt == RETRIES - 1:
                    raise
                retry_after: str | None = error.headers.get("Retry-After")
                time.sleep(
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else 5 * 2**attempt
                )
            except (URLError, TimeoutError, ConnectionError, IncompleteRead):
                # the network, not the answer: a full run makes tens of thousands of
                # requests, and one dropped connection must not end it
                if attempt == RETRIES - 1:
                    raise
                self._links.pop(relpath, None)
                time.sleep(5 * 2**attempt)
        raise AssertionError("unreachable")

    def _fetch_remote(
        self, relpath: str, start: int | None, length: int | None
    ) -> bytes:
        """Fetch through a cached signed URL and validate any requested byte range."""
        headers: dict[str, str] = {}
        if start is not None:
            assert length is not None and length > 0
            headers["Range"] = f"bytes={start}-{start + length - 1}"
        cached: tuple[str, float] | None = self._links.get(relpath)
        if cached is not None and cached[1] - LINK_MARGIN > time.time():
            url: str = cached[0]
        else:
            url = self._resolve(relpath, headers)
        opener: OpenerDirector = build_opener()
        response: HTTPResponse
        with opener.open(self._request(url, headers), timeout=TIMEOUT) as response:
            status: int = response.status
            content_range: str | None = response.headers.get("Content-Range")
            if start is None:
                if status != 200:
                    raise ValueError(f"{relpath}: HTTP {status}")
                return _read_by_deadline(
                    response, relpath, int(response.headers.get("Content-Length") or 0)
                )
            assert length is not None
            expected: str = f"bytes {start}-{start + length - 1}/"
            # check before reading: a host that ignores Range would otherwise send the whole pack
            if status != 206 or not (content_range or "").startswith(expected):
                raise ValueError(
                    f"{relpath}: expected a {length}-byte range at {start}, got HTTP {status} {content_range}"
                )
            body: bytes = _read_by_deadline(response, relpath, length)
        if len(body) != length:
            raise ValueError(f"{relpath}: got {len(body)} of {length} bytes at {start}")
        return body

    def _request(
        self, url: str, headers: dict[str, str], method: str = "GET"
    ) -> Request:
        """A request carrying the token only when it goes to ``endpoint``'s ``resolve``, not a signed link.

        The token is an unredirected header: if ``endpoint`` answers this very
        request with a redirect to another host, urllib follows it without the token.
        """
        request: Request = Request(url, headers=headers, method=method)
        # small non-LFS files: HF's resolve answers with a relative redirect to /api/resolve-cache/...,
        # which a private repo also guards with the token
        on_endpoint: bool = url.startswith(self.endpoint + "/")
        if (
            self.token
            and on_endpoint
            and ("/resolve/" in url or "/resolve-cache/" in url)
        ):
            request.add_unredirected_header("Authorization", f"Bearer {self.token}")
        return request

    def _resolve(self, relpath: str, headers: dict[str, str]) -> str:
        """The URL to read: HF answers ``resolve`` with a redirect to a signed link, which is cached."""
        url: str = self._url(relpath)
        error: HTTPError
        try:
            with build_opener(_NoRedirect).open(
                self._request(url, headers, method="HEAD"), timeout=TIMEOUT
            ):
                return url  # no redirect: a plain static host
        except HTTPError as error:
            if error.code not in (301, 302, 303, 307, 308):
                raise
            location: str = error.headers["Location"]
        if location.startswith("/"):
            location = self.endpoint + location
        match: re.Match[str] | None = re.search(r"[?&]Expires=(\d+)", location)
        if match is not None:
            self._links[relpath] = (location, float(match.group(1)))
        return location

    # index ----------------------------------------------------------------------------------------
    def packs(self) -> dict[int, str]:
        """Load and cache the supported manifest's pack-ID-to-file mapping."""
        if self._packs is None:
            meta: dict[str, Any] = json.loads(self._fetch("index/packs.json"))
            if meta["format"] != FORMAT_VERSION:
                raise ValueError(f"unsupported dataset format {meta['format']}")
            self._packs = {int(k): v["file"] for k, v in meta["packs"].items()}
        return self._packs

    def entry(self, path: str) -> Entry | None:
        """Look up a path in its cached index shard, or return None if absent."""
        h: int = path_hash(path)
        name: str = shard_name(h)
        if name not in self._shards:
            self._shards[name] = parse_shard(self._fetch(name))
        hashes: list[int]
        entries: list[Entry]
        hashes, entries = self._shards[name]
        i: int = bisect_left(hashes, h)
        return entries[i] if i < len(hashes) and hashes[i] == h else None

    # items ----------------------------------------------------------------------------------------
    def exists(self, path: str) -> bool:
        """Check whether the index contains a path without fetching its contents."""
        return self.entry(path) is not None

    def stored(self, path: str) -> bytes:
        """The bytes as stored: a packed item's gzip stream, or a plain file's exact bytes."""
        e: Entry | None = self.entry(path)
        if e is None:
            raise KeyError(path)
        if e.pack == PLAIN:
            return self._fetch(path)
        return self._fetch(self.packs()[e.pack], e.offset, e.length)

    def read(self, path: str) -> bytes:
        """An item's decompressed bytes."""
        e: Entry | None = self.entry(path)
        if e is None:
            raise KeyError(path)
        data: bytes = self.stored(path)
        if e.pack != PLAIN:
            return gunzip_one(data)
        return gzip.decompress(data) if path.endswith(".gz") else data

    def json(self, path: str) -> Any:
        """Decode an item's JSON; the caller supplies any application-specific schema."""
        return json.loads(self.read(path))

    def paths(self, prefix: str = "") -> Iterator[str]:
        """Yield published paths with the requested prefix in manifest order."""
        if self._paths is None:
            text: str = gzip.decompress(self._fetch("index/paths.txt.gz")).decode(
                "utf-8"
            )
            self._paths = text.split("\n")[:-1]
        line: str
        for line in self._paths:
            if line.startswith(prefix):
                yield line

    def download(self, prefix: str, dest: Path) -> Path:
        """Write every item under directory ``prefix`` to ``dest``: plain files byte for byte, packed items
        decompressed."""
        if prefix and not prefix.endswith("/"):
            prefix += "/"
        dest = Path(dest).resolve()
        path: str
        for path in self.paths(prefix):
            target: Path = (dest / path[len(prefix) :]).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"refusing to write outside {dest}: {path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            e: Entry | None = self.entry(path)
            assert e is not None, path
            target.write_bytes(
                self.stored(path) if e.pack == PLAIN else self.read(path)
            )
        return dest


def gzip_bytes(data: bytes) -> bytes:
    """One deterministic gzip stream: level 9, mtime 0, no file name."""
    return gzip.compress(data, compresslevel=9, mtime=0)
