"""Programs run live: the token-list index, and sandbox workers that stay up."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from cyborg_lm.clm.config import ChatConfig
from cyborg_lm.clm.programs.published import RENDERED_LIST, RenderedList
from cyborg_lm.clm.replacement.live import (
    LiveError,
    LivePrograms,
    TokenLists,
    live_programs,
)
from cyborg_lm.core.config import SandboxConfig
from cyborg_lm.core.data import FOLDS, Corpus
from cyborg_lm.core.programs.program import START, Program

WASMTIME: str = shutil.which("wasmtime") or "~/.wasmtime/bin/wasmtime"
"""On the path, or where wasmtime's own installer puts it."""

SANDBOX: SandboxConfig = SandboxConfig(
    wasmtime=WASMTIME, timeout=15.0, memory_mb=256, windows_per_process=4
)

RENDERED: str = (
    RENDERED_LIST
    + "TOKENS = set(('\\n',))\nPREVIOUS = set(('é',))\nPAIRS = set((('b', 'x'),))\n"
    + "\ndef feature(prefix: list[str]) -> bool:\n"
    + "    prev = prefix[-2] if len(prefix) > 1 else '<START>'\n"
    + "    score = float(prefix[-1] in TOKENS or prev in PREVIOUS"
    + " or (prev, prefix[-1]) in PAIRS)\n"
    + "    return score >= 0.5\n"
)


def chat_config(workers: int) -> ChatConfig:
    """Settings for a pool of ``workers`` processes; only the pool's fields matter here."""
    return ChatConfig(
        host="127.0.0.1",
        port=0,
        workers=workers,
        timeout=60.0,
        max_tokens=16,
        model_page="",
        site="",
        site_runs={},
        new_tokens=4,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        dry=0.0,
        seed=0,
    )


def python(source: str) -> Program:
    """A written program for some latent."""
    return Program(latent=0, kind="python", family="swarm", source=source)


def trusted(source: str, strings: list[str]) -> tuple[list[bool], int]:
    """What a worker should answer for one source: run here, a failure firing nowhere."""
    namespace: dict = {}
    fires: list[bool] = []
    failed: int = 0
    try:
        exec(source, namespace)
    except Exception:
        return [False] * len(strings), len(strings)
    for position in range(len(strings)):
        try:
            value = namespace["feature"](strings[: position + 1])
        except Exception:
            value = None
        fires.append(value is True)
        failed += type(value) is not bool
    return fires, failed


def test_the_index_fires_where_each_rendered_list_does():
    """One lookup per position gives what every list gives over a whole corpus."""
    lists: dict[int, RenderedList] = {
        0: RenderedList(["a"], [], [], 0.5, None),
        1: RenderedList([], ["b"], [], 0.5, None),
        2: RenderedList([], [START], [("a", "b"), (START, "c")], 1.0, None),
        3: RenderedList(["a"], [], [], 0.0, None),  # its score is always enough
        4: RenderedList(["a"], [], [], 1.5, None),  # and here never
        5: RenderedList([], [], [], 0.0, True),
        6: RenderedList([], [], [], 0.0, False),
        7: RenderedList(["c", "not in the vocabulary"], ["a"], [("c", "c")], 0.5, None),
    }
    rng: np.random.Generator = np.random.default_rng(3)
    tokens: np.ndarray = np.column_stack(
        [np.zeros(40, dtype=int), rng.integers(1, 5, size=(40, 6))]
    )
    corpus: Corpus = Corpus(
        tokens=tokens,
        folds=np.full(40, FOLDS.index("test")),
        docs=np.arange(40),
        vocab=["<bos>", "a", "b", "c", "d"],
    )
    rows: np.ndarray = np.arange(40)
    index: TokenLists = TokenLists.build(lists)
    found: np.ndarray = np.zeros((40, 6, len(lists)), dtype=bool)
    for window, strings in enumerate(corpus.strings(rows)):
        for position in range(6):
            found[window, position, index.at(strings, position)] = True
    for column, rendered in lists.items():
        assert np.array_equal(found[..., column], rendered.fires(corpus, rows)), column
    assert found[..., 3].all() and not found[..., 4].any() and found[..., 2].any()


def test_workers_answer_new_positions_and_count_each_failure():
    """Workers under wasmtime match trusted execution, position by position."""
    sources: list[str] = [
        "def feature(prefix):\n    return prefix[-1] == 'b' and len(prefix) > 1\n",
        # raises on one token and answers on the others
        "def feature(prefix):\n    return {'b': True, '': False, 'é': True}[prefix[-1]]\n",
        "def feature(prefix):\n    return 1\n",  # never a bool
        "import nothing_of_this_name\n",  # cannot be defined
        # prints and empties its own copy of the tokens: neither reaches another program
        "def feature(prefix):\n    print('1' * 50)\n    prefix.clear()\n    return True\n",
        "def feature(prefix):\n    return prefix[-1] in ('\\n', '日本', '\\\\', '')\n",
    ]
    programs: list[Program] = [python(source) for source in sources] + [
        Program(latent=1, kind="python", family="unigram", source=RENDERED),
        Program(
            latent=2,
            kind="lists",
            family="bigram",
            tokens=["日本"],
            pairs=[[START, "b"]],
        ),
    ]
    live: LivePrograms = live_programs(programs, SANDBOX, chat_config(4))
    assert sorted(len(share) for share in live.workers.columns) == [1, 1, 2, 2]
    strings: list[str] = ["b", "x", "é", "\n", "b", "", "日本", "\\", " a b"]
    expected: list[tuple[list[bool], int]] = [
        trusted(source, strings) for source in sources
    ]
    fired, failed = live.fire(strings, 0)
    assert fired.shape == (9, 8)
    for column in range(len(sources)):
        assert fired[:, column].tolist() == expected[column][0], column
    assert failed == sum(count for _, count in expected) == 5 + 9 + 9
    assert np.flatnonzero(fired[:, 6]).tolist() == [1, 3]  # b then x; the newline
    assert np.flatnonzero(fired[:, 7]).tolist() == [0, 6]  # b at the start; 日本
    later, failed_later = live.fire(strings, 6)
    assert np.array_equal(later, fired[6:]) and failed_later == 3 + 3 + 3
    live.close()
    assert all(process.poll() is not None for process in live.workers.processes)
    with pytest.raises(LiveError, match="shut down"):
        live.fire(strings, 0)


def test_a_call_out_of_time_or_a_dead_worker_ends_the_session():
    """An overrun shuts every worker down and says so, and so does a worker that exits."""
    hangs: str = (
        "def feature(prefix):\n"
        "    while prefix[-1] == 'hang':\n        pass\n    return True\n"
    )
    live: LivePrograms = live_programs(
        [python(hangs), python("def feature(prefix):\n    return False\n")],
        SANDBOX,
        chat_config(2),
    )
    assert live.fire(["a", "b"], 0)[0].tolist() == [[True, False]] * 2
    live.workers.timeout = 1.0
    with pytest.raises(
        LiveError, match=r"did not answer within 1 s \(\[chat\] timeout\)"
    ):
        live.fire(["a", "b", "hang"], 2)
    assert all(process.poll() is not None for process in live.workers.processes)
    with pytest.raises(LiveError, match="shut down"):
        live.fire(["a"], 0)

    # A program that ends its interpreter takes the worker's other programs with it.
    quiet: Program = python("def feature(prefix):\n    return False\n")
    exits: LivePrograms = live_programs(
        [python("def feature(prefix):\n    raise SystemExit('leaving')\n"), quiet],
        SANDBOX,
        chat_config(2),
    )
    with pytest.raises(LiveError, match="stopped.*leaving"):
        exits.fire(["a"], 0)
    assert all(process.poll() is not None for process in exits.workers.processes)

    # A worker killed from outside between two calls is found at the next one.
    killed: LivePrograms = live_programs([quiet, quiet], SANDBOX, chat_config(2))
    killed.workers.processes[0].kill()
    killed.workers.processes[0].wait()
    with pytest.raises(LiveError, match="gone"):
        killed.fire(["a"], 0)
    assert all(process.poll() is not None for process in killed.workers.processes)


def test_no_program_to_run_starts_no_process():
    """Token lists alone, or no programs at all, never look for wasmtime."""
    absent: SandboxConfig = SandboxConfig(
        wasmtime="no-such-wasmtime", timeout=1.0, memory_mb=64, windows_per_process=1
    )
    listed: Program = Program(latent=4, kind="lists", family="unigram", tokens=["a"])
    live: LivePrograms = live_programs([listed], absent, chat_config(2))
    fired, failed = live.fire(["b", "a"], 0)
    assert fired.tolist() == [[False], [True]] and failed == 0
    empty, failed = live_programs([], absent, chat_config(2)).fire(["b", "a"], 1)
    assert empty.shape == (1, 0) and failed == 0
    with pytest.raises(AssertionError, match="is not an executable"):
        live_programs(
            [python("def feature(prefix):\n    return True\n")], absent, chat_config(2)
        )
