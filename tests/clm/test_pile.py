"""The Pile sampler on small raw shards, with a tokenizer of one token per character."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zstandard

from cyborg_lm.clm.config import PileConfig, Shards, Source
from cyborg_lm.clm.pile import (
    EXPLANATION_ROLES,
    ROLES,
    PileData,
    TokenizedShard,
    document_hashes,
    prepare,
    raw_path,
    sources,
    tokenize,
)
from cyborg_lm.core.config import FoldName
from cyborg_lm.core.data import Corpus

SENTENCE: str = "{shard:02d}{i:02d}abc " * 12
"""A document of eight-character units naming it, so every window of eight
characters (the test's context) shows which document it came from."""


class CharacterTokenizer:
    """One token per character; 0 is BOS and 1 is EOS, which no text can produce."""

    bos_token_id: int = 0
    eos_token_id: int = 1
    added_tokens_decoder: dict[int, Any] = {}

    def __len__(self) -> int:
        """Include the two reserved IDs in the fixture vocabulary size."""
        return 130

    def __call__(
        self, texts: list[str], *, add_special_tokens: bool, split_special_tokens: bool
    ) -> dict[str, list[list[int]]]:
        """Encode each document without adding document-boundary tokens."""
        assert not add_special_tokens and split_special_tokens
        return {"input_ids": [[ord(c) + 2 for c in text] for text in texts]}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Map characters to IDs above the two reserved boundary tokens."""
        assert not add_special_tokens
        return [ord(c) + 2 for c in text]

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        """Recover character spellings and explicit labels for reserved IDs."""
        return [chr(i - 2) if i >= 2 else "<bos>" if i == 0 else "<eos>" for i in ids]


def config_at(root: Path, first_shard: int) -> PileConfig:
    """The recipe at toy sizes, reading nine consecutive shards."""
    return PileConfig(
        repo="unused",
        raw=root / "raw",
        tokens=root / "tokens",
        tokenizer="fixture/characters",
        workers=2,
        context=9,
        windows_per_document=4,
        fold_seed=0,
        train_seed=0,
        min_test_documents=2,
        windows=dict(
            census=9,
            fit=7,
            tune=5,
            val=5,
            test=5,
            train=18,
            dev=4,
            lm_test=6,
            val_xl=7,
            test_xl=7,
        ),
        shards=Shards(
            **{
                role: Source(shard=first_shard + i, documents=32)
                for i, role in enumerate(ROLES)
            }
        ),
    )


def write_raw(config: PileConfig, named: int) -> None:
    """Thirty-two documents per shard: long, short, repeated, and repeated across shards.

    ``named`` is the shard number written into the text, so two sets of files
    can hold the same documents under different shard numbers.
    """
    role: str
    source: Source
    for i, (role, source) in enumerate(sources(config).items()):
        docs: list[str] = [
            SENTENCE.format(shard=named + i, i=j) * (1 + j % 3) for j in range(32)
        ]
        docs[1] = "short"
        if role == "fit":  # census's first document again
            docs[2] = SENTENCE.format(shard=named, i=0)
        if role == "tune":  # and again, differing only in case
            docs[2] = SENTENCE.format(shard=named, i=0).upper()
        docs[3] = docs[4]
        path: Path = raw_path(config, source)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines: str = "".join(json.dumps({"text": text}) + "\n" for text in docs)
        path.write_bytes(zstandard.ZstdCompressor().compress(lines.encode()))


def prepared(root: Path, first_shard: int) -> tuple[dict[str, Corpus], PileData]:
    """Write raw shards, tokenise every source and sample the corpora."""
    config: PileConfig = config_at(root, first_shard)
    write_raw(config, named=10)
    source: Source
    for source in sources(config).values():
        # Only the small tokenizer interface above is needed by this fixture.
        tokenizer: Any = CharacterTokenizer()
        tokenize(config, source, tokenizer)
    tokenizer: Any = CharacterTokenizer()
    return prepare(config, tokenizer)


def test_token_store_has_one_eos_after_each_document(tmp_path: Path):
    """Stored tokens preserve document boundaries, offsets and exact and normalized hashes."""
    config: PileConfig = config_at(tmp_path, 10)
    write_raw(config, named=10)
    source: Source = config.shards.census
    tokenizer: Any = CharacterTokenizer()
    tokenize(config, source, tokenizer)
    shard: TokenizedShard = TokenizedShard.read(config, source)
    index = shard.index
    assert shard.tokens.dtype == np.uint32 and len(index.starts) == 32
    assert np.all(shard.tokens[index.starts + index.lengths] == 1)
    assert int((shard.tokens == 1).sum()) == 32
    assert np.array_equal(index.starts[1:], index.starts[:-1] + index.lengths[:-1] + 1)
    assert index.lengths[1] == len("short")
    assert bytes(index.exact[1]) == hashlib.sha256(b"short").digest()
    # A short document's two hashes are the same; a long one's differ.
    assert np.array_equal(index.exact[1], index.normalized[1])
    assert not np.array_equal(index.exact[0], index.normalized[0])
    assert document_hashes("A b, c! " * 20)[1] == document_hashes("a B c " * 20)[1]
    tokenizer: Any = CharacterTokenizer()
    with pytest.raises(FileExistsError):
        tokenize(config, source, tokenizer)


def test_prepare_samples_four_corpora_that_share_no_documents(tmp_path: Path):
    """Sampling keeps folds disjoint and records their window counts and token hashes."""
    corpora, data = prepared(tmp_path, 10)
    explain: Corpus = corpora["explain"]
    train: Corpus = corpora["train"]
    assert [len(explain.rows(fold)) for fold in EXPLANATION_ROLES] == [9, 7, 5, 5, 5]
    assert 18 - 4 <= len(train.rows("train")) <= 18 + 4
    assert len(train.rows("dev")) == 4 and len(train.rows("lm_test")) == 6
    assert len(corpora["val_xl"].rows("val")) == 7
    assert len(corpora["test_xl"].rows("test")) == 7
    assert data.windows["train"] == len(train.rows("train"))
    assert all(len(fp) == 16 for fp in (data.census_fp, data.fit_fp, data.eval_fp))
    assert (
        data.token_hashes["dev"]
        == hashlib.sha256(train.tokens[train.rows("dev")].tobytes()).hexdigest()
    )
    assert train.tokens.dtype == np.int64

    def texts(corpus: Corpus, fold: FoldName) -> set[str]:
        """The windows of one fold as text, lower-cased like the normalized hash."""
        return {"".join(row).lower() for row in corpus.strings(corpus.rows(fold))}

    every: dict[str, set[str]] = {
        fold: texts(explain, fold) for fold in EXPLANATION_ROLES
    } | {fold: texts(train, fold) for fold in ("train", "dev", "lm_test")}
    every["val_xl"] = texts(corpora["val_xl"], "val")
    every["test_xl"] = texts(corpora["test_xl"], "test")
    names: list[str] = list(every)
    for i, one in enumerate(names):
        for other in names[i + 1 :]:
            assert every[one].isdisjoint(every[other]), (one, other)
    # Held-out sets take one window per document.
    for corpus, fold in (
        (train, "dev"),
        (train, "lm_test"),
        (corpora["val_xl"], "val"),
    ):
        docs: np.ndarray = corpus.docs[corpus.rows(fold)]
        assert len(set(docs.tolist())) == len(docs)
    assert all((corpus.tokens[:, 0] == 0).all() for corpus in corpora.values())
    assert not any((corpus.tokens[:, 1:] == 1).any() for corpus in corpora.values())


def test_explanation_folds_do_not_depend_on_shard_numbers(tmp_path: Path):
    """Renumbering identical shards changes fingerprints without changing explanation rows."""
    before, data_before = prepared(tmp_path / "a", 10)
    after, data_after = prepared(tmp_path / "b", 50)
    assert np.array_equal(before["explain"].tokens, after["explain"].tokens)
    assert np.array_equal(before["explain"].docs, after["explain"].docs)
    assert np.array_equal(before["explain"].folds, after["explain"].folds)
    fold: str
    for fold in EXPLANATION_ROLES:
        assert data_before.token_hashes[fold] == data_after.token_hashes[fold]
    # The fingerprints include the shard number; the training order is seeded by it.
    assert data_before.census_fp != data_after.census_fp


def test_a_smaller_training_block_is_a_prefix_of_a_larger_one(tmp_path: Path):
    """Reducing the training budget retains the same initial sampled windows."""
    config: PileConfig = config_at(tmp_path, 10)
    write_raw(config, named=10)
    source: Source
    for source in sources(config).values():
        tokenizer: Any = CharacterTokenizer()
        tokenize(config, source, tokenizer)
    tokenizer: Any = CharacterTokenizer()
    large: Corpus = prepare(config, tokenizer)[0]["train"]
    small_config: PileConfig = dataclasses.replace(
        config, windows=config.windows | {"train": 8}
    )
    tokenizer: Any = CharacterTokenizer()
    small: Corpus = prepare(small_config, tokenizer)[0]["train"]
    few: np.ndarray = small.tokens[small.rows("train")]
    many: np.ndarray = large.tokens[large.rows("train")]
    assert 8 - 4 <= len(few) < len(many)
    assert np.array_equal(few, many[: len(few)])
