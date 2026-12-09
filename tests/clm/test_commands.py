"""One paper run through its commands, offline: toy shards, a tiny model, a fake dataset."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from helpers import install_harness, native
from sae_lens import SAE
from test_pile import CharacterTokenizer, config_at, write_raw
from transformer_lens import HookedTransformer, HookedTransformerConfig

from cyborg_lm.clm import commands
from cyborg_lm.clm.config import (
    AblationConfig,
    Arm,
    ArmTarget,
    BenchmarkConfig,
    ChatConfig,
    CheckpointTarget,
    Expected,
    MasksConfig,
    PaperConfig,
    PublishedConfig,
    SelectConfig,
    Task,
    Training,
    VerifyConfig,
)
from cyborg_lm.clm.pile import PileData
from cyborg_lm.clm.programs.published import RENDERED_LIST
from cyborg_lm.clm.programs.selection import normalized_size
from cyborg_lm.clm.replacement.ablation import AblationResult
from cyborg_lm.clm.replacement.benchmarks import BenchmarkResult
from cyborg_lm.core.collect import Acts, on_values
from cyborg_lm.core.config import ExplainConfig, ModelConfig, SandboxConfig
from cyborg_lm.core.data import Corpus
from cyborg_lm.core.model import Bundle
from cyborg_lm.core.programs.program import Program, read_programs, save_programs
from cyborg_lm.core.replacement.evaluate import Evaluation
from cyborg_lm.core.replacement.masks import Masks
from cyborg_lm.core.replacement.train import Trained

LISTED: str = (
    RENDERED_LIST
    + "TOKENS = set(('a', 'b'))\nPREVIOUS = set(())\nPAIRS = set(((' ', '1'),))\n"
    + "\ndef feature(prefix: list[str]) -> bool:\n"
    + "    prev = prefix[-2] if len(prefix) > 1 else '<START>'\n"
    + "    score = float(prefix[-1] in TOKENS or prev in PREVIOUS"
    + " or (prev, prefix[-1]) in PAIRS)\n"
    + "    return score >= 0.5\n"
)


def source_for(character: str) -> str:
    """Render a predicate that fires on one final character."""
    return f"def feature(prefix):\n    return prefix[-1] == {character!r}\n"


def npy(array: np.ndarray) -> bytes:
    """The bytes of an array saved as a ``.npy`` file."""
    buffer: io.BytesIO = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


class FakeHub:
    """Stands in for the dataset reader: JSON items and raw bytes by path."""

    def __init__(self) -> None:
        """Start an empty in-memory dataset for the command pipeline."""
        self.items: dict[str, Any] = {}

    def json(self, path: str) -> Any:
        """Return a decoded dataset fixture by path."""
        return self.items[path]

    def read(self, path: str) -> bytes:
        """Return the raw checkpoint payload stored at a dataset path."""
        return self.items[path]


def character_bundle() -> Bundle:
    """A random two-layer model over the character tokenizer's 130 ids."""
    torch.set_num_threads(1)
    torch.manual_seed(5)
    model: HookedTransformer = HookedTransformer(
        HookedTransformerConfig(
            n_layers=2,
            d_model=16,
            n_ctx=16,
            d_head=8,
            n_heads=2,
            d_mlp=32,
            d_vocab=130,
            act_fn="relu",
            normalization_type="LN",
            device="cpu",
        )
    )
    sae: SAE = SAE.from_dict(
        {
            "architecture": "standard",
            "d_in": 16,
            "d_sae": 8,
            "dtype": "float32",
            "device": "cpu",
            "metadata": {"hook_name": "blocks.0.hook_resid_post"},
        }
    )
    sae.b_dec.data.normal_(std=0.1)
    return Bundle(model, sae, 0)


def paper_config(root: Path) -> PaperConfig:
    """Build a small offline recipe covering published, program and readout-only arms."""
    program_arm: Arm = Arm(firing="program", masks="built", extras=True, readout="mlp2")
    return PaperConfig(
        run=root / "run",
        model=ModelConfig(name="tiny", release="none", sae_id="none", device="cpu"),
        verify=VerifyConfig(train_gpu=0, side_gpu=0),
        sandbox=SandboxConfig(
            wasmtime="unused", timeout=5.0, memory_mb=64, windows_per_process=6
        ),
        explain=ExplainConfig(
            latents=[], min_firing_rate=0.0, collect_batch_size=8, select_tolerance=0.0
        ),
        pile=config_at(root, 10),
        published=PublishedConfig(
            kind="local",
            repo="unused",
            revision="unused",
            url="unused",
            directory=root / "unused",
            program_set="set.json",
            run="run.json",
            checkpoints={"published": "checkpoint", "alone": "alone"},
            original_masks="original",
        ),
        masks=MasksConfig(block=6, workers=2, group=2),
        select=SelectConfig(cap=400, rare_below=2, near_tie=0.001, size_slack=10),
        ablation=AblationConfig(
            table="ablation.json",
            catalog="catalog.json",
            windows=3,
            seed=1337,
            batch_size=2,
        ),
        benchmarks=BenchmarkConfig(
            tasks={"piqa": Task(shots=0, documents=3)},
            questions=2,
            seed=7,
            batch_size=2,
            block=1,
        ),
        chat=ChatConfig(
            host="127.0.0.1",
            port=0,
            workers=2,
            timeout=60.0,
            max_tokens=12,
            model_page="",
            site="",
            site_runs={},
            new_tokens=4,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            dry=0.0,
            seed=0,
        ),
        train=Training(
            hidden=8, batch_size=4, init_windows=8, dev_evals=2, lrs=[1e-2], seeds=[0]
        ),
        arms={
            "built": program_arm,
            "original": Arm(
                firing="program", masks="original", extras=True, readout="mlp2"
            ),
            "alone": Arm(firing="none", masks="none", extras=False, readout="embed1"),
            "pair-alone": Arm(
                firing="none", masks="none", extras=False, readout="mlp2"
            ),
            "oracle": Arm(firing="oracle", masks="none", extras=False, readout="mlp2"),
            "shuffled": Arm(
                firing="shuffled_extras", masks="built", extras=True, readout="mlp2"
            ),
            "random": Arm(
                firing="random_tokens", masks="none", extras=False, readout="mlp2"
            ),
        },
        expected=Expected(
            census_fp="unknown",
            fit_fp="unknown",
            eval_fp="unknown",
            token_hashes={"dev": "unknown"},
            arms={"built": ArmTarget(start_dev_kl=1.0, dev_kl=1.0, test_kl=1.0)},
            checkpoints={"published": CheckpointTarget(dev_kl=1.0, test_kl=1.0)},
            ablation={"clean": 1.0},
            benchmarks={"alone": {"piqa": 0.25}},
        ),
    )


def collected(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[PaperConfig, FakeHub, list[int]]:
    """A run taken through tokenize, prepare and collect, and the latents that fire."""
    config: PaperConfig = paper_config(root)
    write_raw(config.pile, named=10)
    hub: FakeHub = FakeHub()
    bundle: Bundle = character_bundle()

    class Tokenizers:
        """Replace remote tokenizer loading with the fixed character vocabulary."""

        @staticmethod
        def from_pretrained(name: str) -> CharacterTokenizer:
            """Return the fixture tokenizer without accessing a model repository."""
            return CharacterTokenizer()

    monkeypatch.setattr(commands, "AutoTokenizer", Tokenizers)
    monkeypatch.setattr(commands, "load", lambda model: bundle)
    monkeypatch.setattr(commands, "open_hub", lambda config: hub)
    monkeypatch.setattr(commands, "Sandbox", lambda config: native)

    commands.tokenize_command(config)
    commands.tokenize_command(config)  # stores already there are left alone
    commands.prepare_command(config)
    hub.items["original/on_value.npy"] = npy(np.ones(8, np.float32))
    commands.collect_command(config)
    explain: Corpus = Corpus.read(config.run / "explain" / "corpus.zanj")
    rates: np.ndarray = on_values(
        Acts.read(config.run / "explain" / "acts.zanj"), explain
    )[1]
    firing: list[int] = np.flatnonzero(rates).tolist()
    assert len(firing) >= 3, "the random SAE should have a few live latents"
    return config, hub, firing


def test_a_paper_run_from_raw_shards_to_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Offline commands carry data through training, checkpoint evaluation and reports."""
    config: PaperConfig
    hub: FakeHub
    firing: list[int]
    config, hub, firing = collected(tmp_path, monkeypatch)
    data: PileData = PileData.read(config.run / "data.json")
    train: Corpus = Corpus.read(config.run / "train" / "corpus.zanj")
    assert data.windows["train"] == len(train.rows("train"))

    # The published set: three members (one a rendered list) and two extras.
    members: dict[int, str] = dict(
        zip(sorted(firing[:3]), (source_for("c"), LISTED, source_for(" ")))
    )
    extras: list[tuple[int, str]] = [
        (firing[0], source_for("0")),
        (firing[1], source_for("1")),
    ]

    def row(text: str, **more: Any) -> dict[str, Any]:
        """Publish source text in the fake hub and return its bound candidate record."""
        sha: str = hashlib.sha256(text.encode()).hexdigest()
        hub.items[f"sources/{sha}.json"] = {"source": text}
        return {
            "family": "swarm",
            "candidate_id": sha[:8],
            "source": {"url": f"sources/{sha}.json", "sha256": sha, "verified": True},
        } | more

    hub.items["set.json"] = {
        "predictors": [row(text, latent=latent) for latent, text in members.items()],
        "extras": [
            row(text, occurrences=1, parent_latents=[parent]) for parent, text in extras
        ],
    }
    # The paper's ablation record names an explainer per latent; the catalog has its source.
    hub.items["ablation.json"] = {
        "programs": {"features": [{"feature": k, "type": "kind"} for k in members]}
    }
    hub.items["catalog.json"] = {
        "candidates": [
            {
                "candidate_id": f"main:{latent}:original:kind",
                "family": "swarm",
                "source_url": row(text)["source"]["url"],
            }
            for latent, text in members.items()
        ]
    }
    hub.items["run.json"] = {
        "extra_rules": {
            "sha256": [hashlib.sha256(t.encode()).hexdigest() for _, t in extras],
            "parents": [parent for parent, _ in extras],
        }
    }
    commands.import_command(config)
    commands.masks_command(config, [0])
    blocks: Path = config.run / "masks" / "blocks"
    assert sorted(p.name for p in blocks.iterdir()) == ["0.failed.json", "0.zanj"]
    assert json.loads((blocks / "0.failed.json").read_text()) == []
    commands.masks_command(config, [])
    built: Masks = commands.built_masks(config, train)
    assert built.n_columns == 5 and built.crashed.sum() == 0

    # The paper's masks for the same windows: ours, cut into its three files.
    start: int = 0
    splits: dict[str, Any] = {}
    for split, fold in (("fresh", "train"), ("val", "dev"), ("test", "lm_test")):
        rows: int = len(train.rows(fold))
        low: int = start * built.context
        high: int = (start + rows) * built.context
        hub.items[f"original/{split}.ptr.npy"] = npy(
            built.ptr[low : high + 1] - built.ptr[low]
        )
        hub.items[f"original/{split}.idx.npy"] = npy(
            built.idx[built.ptr[low] : built.ptr[high]].astype(np.uint16)
        )
        splits[split] = {
            "n_rows": rows,
            "n_ctx": built.context,
            "n_cols": 5,
            "tokens_sha256": data.token_hashes[fold],
        }
        start += rows
    manifest: dict[str, Any] = {
        "splits": splits,
        "columns": {
            "latent": list(members),
            "rule_parent": [parent for parent, _ in extras],
            "rule_sha": [hashlib.sha256(t.encode()).hexdigest() for _, t in extras],
        },
        "files_sha256": {
            path.removeprefix("original/"): hashlib.sha256(stored).hexdigest()
            for path, stored in hub.items.items()
            if path.startswith("original/")
        },
    }
    hub.items["original/manifest.json"] = json.dumps(manifest).encode()
    commands.compare_command(config)
    agreement: dict[str, dict[str, int]] = json.loads(
        (config.run / "masks" / "agreement.json").read_text()
    )
    assert sum(block["firings in both"] for block in agreement.values()) == len(
        built.idx
    )
    assert all(block["columns that differ"] == 0 for block in agreement.values())
    differences: Path = config.run / "masks" / "differences.json"
    assert json.loads(differences.read_text()) == []

    # A program that failed on a block of ours is named, with what it missed.
    first_block: Path = config.run / "masks" / "blocks" / "0.zanj"
    ours: Masks = Masks.read(first_block)
    kept: np.ndarray = ours.idx != 0
    failed: Masks = Masks(
        n_columns=ours.n_columns,
        context=ours.context,
        ptr=np.concatenate(([0], np.cumsum(kept)))[ours.ptr],
        idx=ours.idx[kept],
        crashed=np.eye(1, ours.n_columns, dtype=np.int64)[0],
    )
    failed.save(first_block)
    commands.compare_command(config)
    named: list[dict[str, Any]] = json.loads(differences.read_text())
    assert [(row["block"], row["column"], row["failed here"]) for row in named] == [
        (0, 0, True)
    ]
    assert named[0]["latent"] == sorted(members)[0] and not named[0]["extra"]
    assert named[0]["only ours"] == 0
    assert named[0]["only the paper's"] == (ours.idx == 0).sum() > 0
    ours.save(first_block)
    commands.compare_command(config)

    for name in config.arms:
        commands.train_command(config, name)
    commands.train_command(config, "built")  # a finished run is not repeated

    def kl(arm: str, fold: str) -> np.ndarray:
        """Read the per-window KL values saved for an arm and fold."""
        return Evaluation.read(config.run / "arms" / arm / "0.01-0" / f"{fold}.zanj").kl

    assert np.array_equal(kl("built", "dev"), kl("original", "dev"))
    assert not np.array_equal(kl("built", "lm_test"), kl("alone", "lm_test"))

    # Publish the trained arm in the original's layout; reading it back must give its losses.
    weights: dict[str, torch.Tensor] = Trained.read(
        config.run / "arms" / "built" / "0.01-0" / "trained.zanj"
    ).weights
    state: dict[str, torch.Tensor] = {
        name: weights[name] for name in ("A", "c", "W1", "W2", "W", "V", "members")
    }
    state["b"] = weights["bias"]
    state["on_value"] = weights["on_values"][weights["members"]]
    buffer: io.BytesIO = io.BytesIO()
    torch.save(state, buffer)
    hub.items["checkpoint.pt"] = buffer.getvalue()
    hub.items["checkpoint.json"] = {
        "args": {"mask": "program", "param": "vec", "readout": "mlp2", "seed": 0},
        "extra_rules": hub.items["run.json"]["extra_rules"],
    }
    commands.evaluate_command(config, "published", "original")
    again: Evaluation = Evaluation.read(
        config.run / "checkpoints" / "published" / "original" / "lm_test.zanj"
    )
    assert np.allclose(again.kl, kl("built", "lm_test"), rtol=1e-6, atol=1e-7)

    # The benchmarks run through a checkpoint without programs, then through one with them.
    alone: dict[str, torch.Tensor] = Trained.read(
        config.run / "arms" / "alone" / "0.01-0" / "trained.zanj"
    ).weights
    buffer = io.BytesIO()
    torch.save({name: alone[name] for name in ("A", "c", "members")}, buffer)
    hub.items["alone.pt"] = buffer.getvalue()
    hub.items["alone.json"] = {"args": {"mask": None, "readout": "embed1", "seed": 0}}
    calls: list[dict[str, Any]] = install_harness(
        monkeypatch, "piqa", [("to be", " or"), ("a very long context ", "x")]
    )
    commands.benchmark_command(config, "alone", [])
    assert calls[0]["tasks"] == ["piqa"] and len(calls[0]["samples"]["piqa"]) == 2
    kept: BenchmarkResult = BenchmarkResult.read(
        config.run / "benchmarks" / "alone" / "piqa.json"
    )
    assert kept.truncated == 1 and len(kept.samples[0]["resps"]) == 2
    commands.benchmark_command(config, "published", ["piqa"])
    cached: list[Path] = list((config.run / "benchmarks" / "masks").glob("*/*.zanj"))
    assert len(cached) == 2, "one block per prompt, every program run on each"
    with_programs: BenchmarkResult = BenchmarkResult.read(
        config.run / "benchmarks" / "published" / "piqa.json"
    )
    assert with_programs.samples[0]["resps"] != kept.samples[0]["resps"]
    commands.benchmark_command(
        config, "published", []
    )  # the finished blocks are reused
    assert len(list((config.run / "benchmarks" / "masks").glob("*/*.zanj"))) == 2

    # The decoder ablation, on the programs the paper's ablation record names.
    commands.ablate_command(config)
    ablated: AblationResult = AblationResult.read(
        config.run / "ablation" / "result.zanj"
    )
    assert len(ablated.rows) == 3 and len(set(ablated.docs.tolist())) == 3
    assert not np.array_equal(ablated.cyborg, ablated.zero)

    commands.report_command(config)
    report: str = (config.run / "report.md").read_text()
    assert "| built | 0.01-0 |" in report and "| published | original |" in report
    assert "census fingerprint" in report and "columns that differ" in report
    assert "largest absolute difference" in report
    assert "## Replacement on dev, paired with pair-alone" in report
    assert "## Replacement on lm_test, paired with pair-alone" in report
    assert "| cyborg |" in report and "| clean |" in report
    assert "| alone | piqa |" in report and "| published | piqa |" in report


def test_choosing_programs_from_fresh_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Selection applies size and score rules, filters extras and reports held-out scores."""
    config: PaperConfig
    firing: list[int]
    config, _, firing = collected(tmp_path, monkeypatch)
    commands.collect_xl_command(config)
    first: int
    second: int
    third: int
    first, second, third = firing[:3]
    wordy: str = (
        "def feature(prefix):\n    token = prefix[-1]\n    return token == 'c'\n"
    )
    documented: str = (
        'def feature(prefix):\n    """Fires on the letter c."""\n'
        "    token = prefix[-1]  # the same test, explained\n    return token == 'c'\n"
    )
    huge: str = "def feature(prefix):\n    return prefix[-1] in {}\n".format(
        sorted(hashlib.sha256(bytes([i])).hexdigest() for i in range(64))
    )

    def python(latent: int, family: str, source: str, extra: bool = False) -> Program:
        """Build a sourced candidate or extra for a chosen latent."""
        return Program(
            latent=latent, kind="python", family=family, source=source, extra=extra
        )

    def listed(latent: int, variant: str, token: str) -> Program:
        """Build a one-token list candidate with the requested fitting variant."""
        return Program(
            latent=latent,
            kind="lists",
            family="unigram",
            variant=variant,
            tokens=[token],
        )

    candidates: list[Program] = [
        # Four equal scores. The list is 7 bytes larger than the smallest program: it wins,
        # and of two identical lists the in-sample one is kept.
        python(first, "llm", wordy),
        python(first, "swarm", documented),
        listed(first, "heldout", "c"),
        listed(first, "insample", "c"),
        # A program that fails is dropped. The list is 16 bytes larger than the other: it loses.
        python(second, "llm", "def feature(p):\n    return 1 / 0\n"),
        python(second, "swarm", source_for(" ")),
        listed(second, "insample", " "),
        # Over the size cap: this latent gets no program.
        python(third, "swarm", huge),
        # Extras: kept once, not when equal to the chosen program, only beside one.
        python(first, "swarm", source_for("0"), extra=True),
        python(first, "swarm", source_for("0"), extra=True),
        python(second, "swarm", source_for(" "), extra=True),
        python(third, "swarm", source_for("1"), extra=True),
    ]
    sizes: list[int] = [normalized_size(program) for program in candidates[:7]]
    assert sizes[0] == sizes[1] and 0 < sizes[2] - sizes[0] <= 10
    assert sizes[6] - sizes[5] > 10
    save_programs(candidates, config.run / "explain" / "programs" / "hand.jsonl")
    commands.select_command(config)
    chosen: list[Program] = read_programs(config.run / "programs.jsonl")
    assert [(p.latent, p.family, p.variant, p.extra) for p in chosen] == [
        (first, "unigram", "insample", False),
        (second, "swarm", "", False),
        (first, "swarm", "", True),
    ]
    scored: list[Program] = read_programs(config.run / "candidates.jsonl")
    assert len(scored) == len(candidates)
    assert all({"val", "val_xl"} <= set(program.wf1) for program in scored)
    assert len({program.wf1["val_xl"] for program in scored[:4]}) == 1
    commands.select_command(config)  # the finished blocks are reused
    assert read_programs(config.run / "programs.jsonl")[0].variant == "insample"

    # The chosen programs on test_xl: the share of latents above each wF1 cut.
    commands.explanations_command(config)
    table: str = (config.run / "explanations.md").read_text()
    assert "| all | 2 |" in table and "| unigram | 1 |" in table
