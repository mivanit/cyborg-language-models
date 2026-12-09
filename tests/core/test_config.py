"""Config loading: paths beside the file, and settings that are refused."""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import EXAMPLE

from cyborg_lm.core.config import Config


def test_example_config_loads_with_paths_beside_the_file():
    """Relative paths resolve beside the recipe and explicit settings survive loading."""
    config: Config = Config.read(EXAMPLE)
    assert config.run == EXAMPLE.parent / "runs/example"
    assert config.data.source == EXAMPLE.parent / "data/documents.jsonl.zst"
    assert config.data.windows["train"] == 16384 and config.train.readout == "mlp2"


def test_a_misspelled_setting_is_an_error(tmp_path: Path):
    """An unknown training field is rejected rather than silently ignored."""
    text: str = EXAMPLE.read_text().replace("tune_head", "tune_haed")
    (tmp_path / "bad.toml").write_text(text)
    with pytest.raises(TypeError, match="tune_haed"):
        Config.read(tmp_path / "bad.toml")


def test_a_value_outside_the_choices_is_an_error(tmp_path: Path):
    """A readout name outside the declared choices fails during config loading."""
    text: str = EXAMPLE.read_text().replace('readout = "mlp2"', 'readout = "mlp"')
    (tmp_path / "bad.toml").write_text(text)
    with pytest.raises(ValueError, match="readout = 'mlp'"):
        Config.read(tmp_path / "bad.toml")
