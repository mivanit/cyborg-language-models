"""``cyborg-clm <command> <config.toml> [...]``: run one command of a paper run."""

from __future__ import annotations

import argparse
from pathlib import Path

from cyborg_lm.clm import commands
from cyborg_lm.clm.config import PaperConfig
from cyborg_lm.core.progress import log, section


def main() -> None:
    """Parse the command, the config path and the command's own arguments."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(prog="cyborg-clm")
    parsers = parser.add_subparsers(dest="command", required=True)
    name: str
    for name in (
        "fetch",
        "tokenize",
        "prepare",
        "collect",
        "collect_xl",
        "import",
        "select",
        "explanations",
        "ablate",
        "compare",
        "report",
    ):
        parsers.add_parser(name).add_argument("config")
    masks: argparse.ArgumentParser = parsers.add_parser("masks")
    masks.add_argument("config")
    masks.add_argument("blocks", nargs="*", type=int, help="block numbers; none = all")
    train: argparse.ArgumentParser = parsers.add_parser("train")
    train.add_argument("config")
    train.add_argument("arm")
    benchmark: argparse.ArgumentParser = parsers.add_parser("benchmark")
    benchmark.add_argument("config")
    benchmark.add_argument("checkpoint")
    benchmark.add_argument("tasks", nargs="*", help="task names; none = all")
    evaluate: argparse.ArgumentParser = parsers.add_parser("evaluate")
    evaluate.add_argument("config")
    evaluate.add_argument("checkpoint")
    evaluate.add_argument("masks", choices=["none", "built", "original"])
    for name in ("chat", "chat_serve"):
        chat: argparse.ArgumentParser = parsers.add_parser(name)
        chat.add_argument("config")
        chat.add_argument("checkpoint")
    rollouts: argparse.ArgumentParser = parsers.add_parser("rollouts")
    rollouts.add_argument("config")
    rollouts.add_argument("plan", help="TOML file of prompts, settings and seeds")
    rollouts.add_argument(
        "checkpoints", nargs="*", help="published checkpoint names; none = all"
    )
    arguments: argparse.Namespace = parser.parse_args()
    config: PaperConfig = PaperConfig.read(arguments.config)
    with section(f"{arguments.command} - {arguments.config}"):
        log(f"run directory {config.run}")
        run(arguments, config)


def run(arguments: argparse.Namespace, config: PaperConfig) -> None:
    """Call the command the arguments name."""
    if arguments.command == "masks":
        commands.masks_command(config, arguments.blocks)
    elif arguments.command == "train":
        commands.train_command(config, arguments.arm)
    elif arguments.command == "benchmark":
        commands.benchmark_command(config, arguments.checkpoint, arguments.tasks)
    elif arguments.command == "evaluate":
        commands.evaluate_command(config, arguments.checkpoint, arguments.masks)
    elif arguments.command == "rollouts":
        commands.rollouts_command(config, Path(arguments.plan), arguments.checkpoints)
    elif arguments.command in ("chat", "chat_serve"):
        getattr(commands, f"{arguments.command}_command")(config, arguments.checkpoint)
    else:
        getattr(commands, f"{arguments.command}_command")(config)


if __name__ == "__main__":
    main()
