"""``cyborg-lm <stage> <config.toml>``: run one stage of a run."""

from __future__ import annotations

import argparse

from cyborg_lm.core.config import Config
from cyborg_lm.core.progress import log, section
from cyborg_lm.core.stages import STAGES


def main() -> None:
    """Parse the stage and the config path, then run the stage."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(prog="cyborg-lm")
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("config")
    arguments: argparse.Namespace = parser.parse_args()
    config: Config = Config.read(arguments.config)
    with section(f"{arguments.stage} - {arguments.config}"):
        log(f"run directory {config.run}")
        STAGES[arguments.stage](config)


if __name__ == "__main__":
    main()
