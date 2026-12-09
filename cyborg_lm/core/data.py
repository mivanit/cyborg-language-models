"""Token windows, the fold each belongs to, and how to cut them from documents."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO, TypeAlias, get_args

import numpy as np
import zstandard
from jaxtyping import Int
from muutils.json_serialize import serializable_dataclass
from transformers import PreTrainedTokenizerBase

from cyborg_lm.core.config import DataConfig, FoldName
from cyborg_lm.core.records import Record

FOLDS: tuple[FoldName, ...] = get_args(FoldName)

TokenGrid: TypeAlias = Int[np.ndarray, "windows context"]
"""Token ids, one window per row, with BOS in column zero.

A plain alias because it types a saved field (see the note in ``config``).
"""

type Rows = Int[np.ndarray, " rows"]
"""Indices of windows in a corpus."""

type StringCodes = Int[np.ndarray, "windows width"]
"""Content tokens as integers where equal strings share a code."""


@serializable_dataclass
class Corpus(Record):
    """Fixed-length token windows from documents that never straddle folds.

    Programs see token strings, not ids, so ``vocab`` records the string of every
    token id. ``width`` is the number of tokens a program sees per window: the
    context without BOS. ``strings_code`` and ``token_code`` are derived from
    ``vocab`` on construction and are not saved.
    """

    tokens: TokenGrid
    folds: Int[np.ndarray, " windows"]
    docs: Int[np.ndarray, " windows"]
    vocab: list[str]

    @property
    def width(self) -> int:
        """Content tokens per window."""
        return self.tokens.shape[1] - 1

    def rows(self, fold: FoldName) -> Rows:
        """Windows of one fold, in corpus order."""
        return np.flatnonzero(self.folds == FOLDS.index(fold))

    def strings(self, rows: Rows) -> list[list[str]]:
        """Content token strings of the chosen windows."""
        return [[self.vocab[token] for token in row[1:]] for row in self.tokens[rows]]

    def __post_init__(self) -> None:
        """Number the distinct token strings once; list programs are matched on them.

        Two token ids can spell the same string. Programs see strings, so
        anything that counts or matches tokens must treat those ids as one key.
        """
        self.strings_code: dict[str, int] = {
            string: code for code, string in enumerate(dict.fromkeys(self.vocab))
        }
        self.token_code: Int[np.ndarray, " vocabulary"] = np.array(
            [self.strings_code[string] for string in self.vocab]
        )

    def string_codes(self, rows: Rows) -> StringCodes:
        """Content tokens of the chosen windows as codes of their strings."""
        return self.token_code[self.tokens[rows, 1:]]


def token_strings(tokenizer: PreTrainedTokenizerBase) -> list[str]:
    """The string programs see for each token id: vocabulary spellings with real spaces."""
    spellings: list[str] = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    return [spelling.replace("▁", " ") for spelling in spellings]


def documents(source: Path) -> Iterator[str]:
    """Yield the ``text`` of each JSON line, reading ``.zst`` files as a stream."""
    stream: TextIO
    if source.suffix == ".zst":
        stream = io.TextIOWrapper(
            zstandard.ZstdDecompressor().stream_reader(open(source, "rb")),
            encoding="utf-8",
        )
    else:
        stream = open(source, encoding="utf-8")
    with stream:
        line: str
        for line in stream:
            yield json.loads(line)["text"]


def prepare(config: DataConfig, tokenizer: PreTrainedTokenizerBase) -> Corpus:
    """Fill each fold in turn with windows from consecutive documents.

    A document gives all its windows to one fold, so folds share no documents.
    Windows are consecutive, non-overlapping slices from the start of a document,
    each prefixed with BOS; documents shorter than one window are skipped.
    """
    width: int = config.context - 1
    bos: int = tokenizer.bos_token_id
    windows: list[list[int]] = []
    folds: list[int] = []
    docs: list[int] = []
    source: Iterator[str] = documents(config.source)
    document: int = 0
    fold: FoldName
    for fold in FOLDS:
        needed: int = config.windows[fold]
        while needed > 0:
            ids: list[int] = tokenizer.encode(next(source), add_special_tokens=False)
            taken: int = min(len(ids) // width, config.windows_per_document, needed)
            slot: int
            for slot in range(taken):
                windows.append([bos, *ids[slot * width : (slot + 1) * width]])
                folds.append(FOLDS.index(fold))
                docs.append(document)
            needed -= taken
            document += 1
    return Corpus(
        tokens=np.array(windows, dtype=np.int64),
        folds=np.array(folds, dtype=np.int64),
        docs=np.array(docs, dtype=np.int64),
        vocab=token_strings(tokenizer),
    )
