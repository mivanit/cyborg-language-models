"""The paper's windows of The Pile: which documents, which tokens, in which order.

Each role (census, fit, tune, val, test, dev, lm_test, val_xl, train) reads a
prefix of one shard of ``monology/pile-uncopyrighted``. ``fetch`` downloads the
prefixes, ``tokenize`` turns each into a flat token store, and ``prepare``
samples four corpora from the stores:

    explain   census, fit, tune, val, test   what programs are written and judged on
    val_xl    val                            a larger val set for choosing programs
    test_xl   test                           a larger test set for reporting them
    train     train, dev, lm_test            what the replacement trains and is measured on

The sampling reproduces the original pipeline exactly, so that programs,
checkpoints and masks made there line up with windows made here. ``prepare``
returns the three fingerprints the original logged, for comparison.
"""

from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
import os
import random
import re
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from multiprocessing.pool import Pool
from pathlib import Path
from typing import BinaryIO, TypeAlias

import numpy as np
import zstandard
from huggingface_hub import HfFileSystem
from jaxtyping import Int, UInt8, UInt32
from muutils.json_serialize import serializable_dataclass
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase

from cyborg_lm.clm.config import PileConfig, Source
from cyborg_lm.core.config import FoldName
from cyborg_lm.core.data import FOLDS, Corpus, documents, token_strings
from cyborg_lm.core.progress import bar
from cyborg_lm.core.records import Record

EXPLANATION_ROLES: tuple[FoldName, ...] = ("census", "fit", "tune", "val", "test")
"""The five explanation folds, in the order the original samples them.

The order matters twice: a document seen in an earlier fold is dropped from
later ones, and each fold's shuffle is seeded with its name.
"""

ROLES: tuple[str, ...] = (*EXPLANATION_ROLES, "dev", "lm_test", "val_xl", "train")
BATCH: int = 1000
"""Documents tokenised per call; the tokenizer spreads a batch over its own threads."""

# A plain alias, not a ``type`` statement: it types a field of a saved record.
Hashes: TypeAlias = UInt8[np.ndarray, "documents 32"]
type DocumentRows = Int[np.ndarray, " windows"]
type Offsets = Int[np.ndarray, " windows"]


def sources(config: PileConfig) -> dict[str, Source]:
    """Every role's source, by role name."""
    return {role: getattr(config.shards, role) for role in ROLES}


def raw_path(config: PileConfig, source: Source) -> Path:
    """Where a shard's raw documents live once fetched."""
    return config.raw / "train" / f"{source.shard:02d}.jsonl.zst"


def store_path(config: PileConfig, source: Source) -> Path:
    """Where a source's token store lives; one store per shard and prefix length."""
    return config.tokens / f"{source.shard:02d}-{source.documents}"


def fetch(config: PileConfig, source: Source) -> Path:
    """Download a shard's first documents, or all of them, unless already there.

    The remote file is read as a stream, so a prefix costs a prefix.
    """
    target: Path = raw_path(config, source)
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial: Path = target.with_name(target.name + ".part")
    remote: BinaryIO
    reader: io.BufferedReader[zstandard.ZstdDecompressionReader]
    count: int = 0
    progress: tqdm
    with (
        HfFileSystem().open(f"{config.repo}/train/{target.name}", "rb") as remote,
        io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(remote)) as reader,
        zstandard.open(partial, "wb") as destination,
        bar(
            total=source.limit, desc=f"fetch {source.shard:02d}", unit="doc"
        ) as progress,
    ):
        line: bytes
        for line in reader:
            if count == source.limit:
                break
            destination.write(line)
            count += 1
            progress.update()
    assert source.limit is None or count == source.limit, (
        f"shard {source.shard:02d} has {count} documents, not {source.limit}"
    )
    partial.rename(target)
    return target


def document_hashes(text: str) -> tuple[bytes, bytes]:
    """Two identities of a document: its exact text, and its text with case,
    punctuation and spacing removed.

    Short documents use the exact hash for both: stripped of punctuation, many
    of them would collide.
    """
    exact: bytes = hashlib.sha256(text.encode()).digest()
    plain: str = re.sub(
        r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()
    ).strip()
    if len(plain) < 64:
        return exact, exact
    return exact, hashlib.sha256(plain.encode()).digest()


@serializable_dataclass
class ShardIndex(Record):
    """Where each document sits in a token store, and its two hashes.

    ``starts`` and ``lengths`` count tokens; every document is followed by one
    EOS token, which ``lengths`` leaves out.
    """

    shard: int
    starts: Int[np.ndarray, " documents"]
    lengths: Int[np.ndarray, " documents"]
    exact: Hashes
    normalized: Hashes

    def hashes(self) -> set[bytes]:
        """Both identities of every document, including those too short to use."""
        return {
            row.tobytes() for table in (self.exact, self.normalized) for row in table
        }


def batches(texts: Iterator[str], limit: int | None) -> Iterator[list[str]]:
    """Group the first ``limit`` documents, or all of them, into batches."""
    batch: list[str] = []
    count: int
    text: str
    for count, text in enumerate(texts):
        if count == limit:
            break
        batch.append(text)
        if len(batch) == BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


type Encoded = tuple[UInt32[np.ndarray, " tokens"], tuple[bytes, bytes]]
"""One document's token ids and its two hashes."""

TOKENIZER: PreTrainedTokenizerBase | None = None
"""The tokenizer in use, inherited by the worker processes when they fork."""


def one_thread() -> None:
    """Start a worker: its tokenizer keeps to one thread, since the pool is the parallelism."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def encode(batch: list[str]) -> list[Encoded]:
    """Tokenise and hash a batch of documents; runs in a worker process.

    Special-token spellings that occur in the text are tokenised as ordinary
    text, so a document's tokens never include EOS.
    """
    tokenizer: PreTrainedTokenizerBase | None = TOKENIZER
    assert tokenizer is not None
    encoded: list[list[int]] = tokenizer(
        batch, add_special_tokens=False, split_special_tokens=True
    )["input_ids"]
    return [
        (np.asarray(ids, dtype=np.uint32), document_hashes(text))
        for ids, text in zip(encoded, batch)
    ]


def tokenize(
    config: PileConfig, source: Source, tokenizer: PreTrainedTokenizerBase
) -> None:
    """Write a source's token store: flat token ids, one EOS after each document.

    Batches of documents are tokenised by ``config.workers`` processes and
    written in the order they were read.
    """
    global TOKENIZER
    TOKENIZER = tokenizer
    store: Path = store_path(config, source)
    store.mkdir(parents=True)
    eos: UInt32[np.ndarray, " one"] = np.array([tokenizer.eos_token_id], np.uint32)
    lengths: list[int] = []
    exact: list[bytes] = []
    normalized: list[bytes] = []
    texts: Iterator[list[str]] = batches(
        documents(raw_path(config, source)), source.limit
    )
    pool: Pool
    destination: BinaryIO
    progress: tqdm
    tokens: int = 0
    with (
        multiprocessing.get_context("fork").Pool(config.workers, one_thread) as pool,
        open(store / "tokens.bin", "wb") as destination,
        bar(
            total=source.limit, desc=f"tokenize {source.shard:02d}", unit="doc"
        ) as progress,
    ):
        encoded: list[Encoded]
        for encoded in pool.imap(encode, texts):
            ids: UInt32[np.ndarray, " tokens"]
            hashes: tuple[bytes, bytes]
            for ids, hashes in encoded:
                assert eos[0] not in ids, "EOS inside a document"
                ids.tofile(destination)
                eos.tofile(destination)
                lengths.append(len(ids))
                exact.append(hashes[0])
                normalized.append(hashes[1])
                tokens += len(ids)
            progress.set_postfix_str(f"{tokens:,} tokens", refresh=False)
            progress.update(len(encoded))
    TOKENIZER = None
    assert source.limit is None or len(lengths) == source.limit, (
        f"shard {source.shard:02d} has {len(lengths)} documents, not {source.limit}"
    )
    sizes: Int[np.ndarray, " documents"] = np.asarray(lengths, dtype=np.int64)
    ShardIndex(
        shard=source.shard,
        starts=np.concatenate(([0], np.cumsum(sizes + 1)[:-1])),
        lengths=sizes,
        exact=np.frombuffer(b"".join(exact), dtype=np.uint8).reshape(-1, 32),
        normalized=np.frombuffer(b"".join(normalized), dtype=np.uint8).reshape(-1, 32),
    ).save(store / "index.zanj")


@dataclass
class TokenizedShard:
    """A token store opened for reading."""

    index: ShardIndex
    tokens: UInt32[np.ndarray, " tokens"]

    @classmethod
    def read(cls, config: PileConfig, source: Source) -> TokenizedShard:
        """Open a store written by ``tokenize``; the tokens stay on disk."""
        store: Path = store_path(config, source)
        return cls(
            ShardIndex.read(store / "index.zanj"),
            np.memmap(store / "tokens.bin", mode="r", dtype=np.uint32),
        )


@dataclass
class Windows:
    """The windows sampled for one fold: each one's document and token offset."""

    shard: TokenizedShard
    rows: DocumentRows
    offsets: Offsets
    fold: FoldName

    def fingerprint_bytes(self) -> bytes:
        """What the original hashed to identify a fold: shard, offsets, document hashes."""
        return (
            np.int64(self.shard.index.shard).tobytes()
            + self.offsets.tobytes()
            + self.shard.index.exact[self.rows].tobytes()
        )


def candidate_windows(
    index: ShardIndex,
    rows: Int[np.ndarray, " documents"],
    width: int,
    cap: int,
    seed: int,
) -> tuple[DocumentRows, Offsets]:
    """Every window a set of documents may contribute, at most ``cap`` each.

    A document is cut into consecutive windows from its start. If it has more
    than ``cap``, that many are drawn with a generator seeded by the document's
    own hash, and kept in the order drawn.
    """
    chosen: list[int] = []
    offsets: list[int] = []
    row: np.integer
    for row in rows:
        total: int = int(index.lengths[row] // width)
        picks: Sequence[int] = (
            random.Random(f"{seed}:{index.exact[row].tobytes().hex()}").sample(
                range(total), cap
            )
            if total > cap
            else range(total)
        )
        part: int
        for part in picks:
            chosen.append(int(row))
            offsets.append(int(index.starts[row]) + part * width)
    return np.asarray(chosen, dtype=np.int64), np.asarray(offsets, dtype=np.int64)


def explanation_windows(
    shards: dict[str, TokenizedShard], config: PileConfig
) -> list[Windows]:
    """Sample the five explanation folds, one shard each.

    A document whose exact or normalized hash appeared in an earlier fold's
    shard is left out, so no text is shared between folds.
    """
    seen: set[bytes] = set()
    result: list[Windows] = []
    role: FoldName
    for role in bar(EXPLANATION_ROLES, desc="explanation folds", unit="fold"):
        count: int = config.windows[role]
        index: ShardIndex = shards[role].index
        kept: list[int] = []
        row: int
        for row in range(len(index.starts)):
            exact: bytes = index.exact[row].tobytes()
            norm: bytes = index.normalized[row].tobytes()
            if exact not in seen and norm not in seen:
                kept.append(row)
                seen.update((exact, norm))
        rows: DocumentRows
        offsets: Offsets
        rows, offsets = candidate_windows(
            index,
            np.asarray(kept, dtype=np.int64),
            config.context - 1,
            config.windows_per_document,
            config.fold_seed,
        )
        assert len(rows) >= count, (
            f"{role}: only {len(rows)} candidate windows for {count} requested"
        )
        order: list[int] = list(range(len(rows)))
        random.Random(f"{config.fold_seed}:{role}").shuffle(order)
        pick: Int[np.ndarray, " selected"] = np.asarray(order[:count], dtype=np.int64)
        result.append(Windows(shards[role], rows[pick], offsets[pick], role))
    assert len(np.unique(result[-1].rows)) >= config.min_test_documents, (
        "too few distinct test documents"
    )
    return result


def training_windows(
    shard: TokenizedShard, folds: list[Windows], config: PileConfig
) -> Windows:
    """The training windows: one block along a fixed order of the shard's documents.

    Documents that gave a window to an explanation fold are left out. The rest
    are ranked by a permutation seeded with the shard number, their windows laid
    out in that order, and the layout cut into blocks of ``windows["train"]``.
    A document belongs to the block its first window falls in, so a block can
    run a few windows over; a smaller block is a prefix of a larger one.
    """
    seen: set[bytes] = {
        fold.shard.index.exact[row].tobytes() for fold in folds for row in fold.rows
    }
    kept: Int[np.ndarray, " documents"] = np.asarray(
        [i for i, sha in enumerate(shard.index.exact) if sha.tobytes() not in seen],
        dtype=np.int64,
    )
    rows: DocumentRows
    offsets: Offsets
    rows, offsets = candidate_windows(
        shard.index,
        kept,
        config.context - 1,
        config.windows_per_document,
        config.fold_seed,
    )
    # Every kept document is ranked, also those too short to give a window.
    rank: Int[np.ndarray, " documents"] = np.empty(len(kept), dtype=np.int64)
    rank[np.random.default_rng([shard.index.shard, 0]).permutation(len(kept))] = (
        np.arange(len(kept))
    )
    local_rows: DocumentRows = np.searchsorted(kept, rows)
    order: Int[np.ndarray, " windows"] = np.argsort(rank[local_rows], kind="stable")
    ordered: DocumentRows = local_rows[order]
    first: Int[np.ndarray, " windows"] = np.zeros(len(rows), dtype=np.int64)
    starts: Int[np.ndarray, " documents"] = np.flatnonzero(
        np.r_[True, ordered[1:] != ordered[:-1]]
    )
    first[starts] = starts
    first = np.maximum.accumulate(first)
    block: int = config.windows["train"]
    pick: Int[np.ndarray, " selected"] = order[first // block == config.train_seed]
    assert len(pick) >= block - config.windows_per_document, (
        f"only {len(pick)} training windows for block {config.train_seed}"
    )
    return Windows(shard, rows[pick], offsets[pick], "train")


def heldout_windows(
    shard: TokenizedShard,
    count: int,
    fold: FoldName,
    seen: set[bytes],
    config: PileConfig,
) -> Windows:
    """One window from each of ``count`` documents not seen anywhere else.

    Documents are visited in an order seeded with the shard number. Those
    taken are added to ``seen``, so sets drawn later avoid them too.
    """
    index: ShardIndex = shard.index
    rows: DocumentRows
    offsets: Offsets
    rows, offsets = candidate_windows(
        index, np.arange(len(index.starts)), config.context - 1, 1, config.fold_seed
    )
    offset_of: dict[int, int] = dict(zip(rows.tolist(), offsets.tolist(), strict=True))
    picked: list[int] = []
    row: int
    for row in (
        np.random.default_rng([index.shard, 0]).permutation(len(index.starts)).tolist()
    ):
        if row not in offset_of:
            continue
        exact: bytes = index.exact[row].tobytes()
        normalized: bytes = index.normalized[row].tobytes()
        if exact in seen or normalized in seen:
            continue
        seen.update((exact, normalized))
        picked.append(row)
        if len(picked) == count:
            break
    assert len(picked) == count, (
        f"shard {index.shard}: only {len(picked)} usable documents for {count}"
    )
    return Windows(
        shard,
        np.asarray(picked, dtype=np.int64),
        np.asarray([offset_of[i] for i in picked], dtype=np.int64),
        fold,
    )


def assemble(
    groups: list[Windows], tokenizer: PreTrainedTokenizerBase, context: int
) -> Corpus:
    """Read the sampled windows' tokens and put BOS in front of each."""
    total: int = sum(len(group.rows) for group in groups)
    tokens: Int[np.ndarray, "windows context"] = np.empty(
        (total, context), dtype=np.int64
    )
    tokens[:, 0] = tokenizer.bos_token_id
    folds: list[Int[np.ndarray, " windows"]] = []
    docs: list[Int[np.ndarray, " windows"]] = []
    start: int = 0
    n_docs: int = 0
    group: Windows
    for group in groups:
        end: int = start + len(group.rows)
        tokens[start:end, 1:] = group.shard.tokens[
            group.offsets[:, None] + np.arange(context - 1)[None, :]
        ]
        assert not (tokens[start:end, 1:] == tokenizer.eos_token_id).any(), (
            "a window crosses a document boundary"
        )
        unique: Int[np.ndarray, " documents"]
        inverse: Int[np.ndarray, " windows"]
        unique, inverse = np.unique(group.rows, return_inverse=True)
        docs.append(inverse + n_docs)
        n_docs += len(unique)
        folds.append(np.full(len(group.rows), FOLDS.index(group.fold)))
        start = end
    return Corpus(
        tokens=tokens,
        folds=np.concatenate(folds),
        docs=np.concatenate(docs),
        vocab=token_strings(tokenizer),
    )


@serializable_dataclass
class PileData(Record):
    """What identifies the prepared windows, for comparison with the original's logs.

    The three fingerprints cover the census fold, fit and tune, and val and
    test. ``token_hashes`` is the SHA-256 of each set's token ids (int64, BOS
    included), keyed by fold name, ``val_xl`` or ``test_xl``. ``windows`` counts
    what was sampled under the same keys.
    """

    census_fp: str
    fit_fp: str
    eval_fp: str
    token_hashes: dict[str, str]
    windows: dict[str, int]


def prepare(
    config: PileConfig, tokenizer: PreTrainedTokenizerBase
) -> tuple[dict[str, Corpus], PileData]:
    """Sample the four corpora from the token stores.

    The held-out sets exclude whole populations, not only sampled documents:
    dev and lm_test avoid every document of the explanation and training
    sources; val_xl also avoids dev's and lm_test's; test_xl is drawn from the
    test source itself, avoiding the documents the test fold used.
    """
    by_role: dict[str, TokenizedShard] = {
        role: TokenizedShard.read(config, source)
        for role, source in bar(
            sources(config).items(), desc="read token stores", unit="store"
        )
    }
    folds: list[Windows] = explanation_windows(by_role, config)
    train: Windows = training_windows(by_role["train"], folds, config)

    def population(roles: Sequence[str]) -> set[bytes]:
        """Every document hash in the given roles' sources."""
        return set().union(*(by_role[role].index.hashes() for role in roles))

    seen: set[bytes] = population((*EXPLANATION_ROLES, "train"))
    dev: Windows = heldout_windows(
        by_role["dev"], config.windows["dev"], "dev", seen, config
    )
    lm_test: Windows = heldout_windows(
        by_role["lm_test"], config.windows["lm_test"], "lm_test", seen, config
    )
    val_xl: Windows = heldout_windows(
        by_role["val_xl"],
        config.windows["val_xl"],
        "val",
        population((*EXPLANATION_ROLES, "dev", "lm_test", "train")),
        config,
    )
    used: set[bytes] = population([role for role in ROLES if role != "test"])
    test_index: ShardIndex = by_role["test"].index
    row: np.integer
    for row in np.unique(folds[-1].rows):
        used.update(
            (test_index.exact[row].tobytes(), test_index.normalized[row].tobytes())
        )
    test_xl: Windows = heldout_windows(
        by_role["test"], config.windows["test_xl"], "test", used, config
    )
    groups: dict[str, list[Windows]] = {
        "explain": folds,
        "train": [train, dev, lm_test],
        "val_xl": [val_xl],
        "test_xl": [test_xl],
    }
    corpora: dict[str, Corpus] = {
        name: assemble(windows, tokenizer, config.context)
        for name, windows in groups.items()
    }
    token_hashes: dict[str, str] = {}
    counts: dict[str, int] = {}
    name: str
    windows: list[Windows]
    for name, windows in groups.items():
        group: Windows
        for group in windows:
            key: str = group.fold if name in ("explain", "train") else name
            rows: Int[np.ndarray, " windows"] = corpora[name].rows(group.fold)
            token_hashes[key] = hashlib.sha256(
                corpora[name].tokens[rows].tobytes()
            ).hexdigest()
            counts[key] = len(rows)
    spec: bytes = json.dumps(
        {"tokenizer": config.tokenizer, "seq_length": config.context}, sort_keys=True
    ).encode()
    fingerprints: list[str] = [
        hashlib.sha256(
            spec + b"".join(group.fingerprint_bytes() for group in subset)
        ).hexdigest()[:16]
        for subset in (folds[:1], folds[1:3], folds[3:])
    ]
    return corpora, PileData(
        census_fp=fingerprints[0],
        fit_fp=fingerprints[1],
        eval_fp=fingerprints[2],
        token_hashes=token_hashes,
        windows=counts,
    )
