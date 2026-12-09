"""The paper run's config: the verification and smoke files load, bad values do not."""

from __future__ import annotations

from pathlib import Path

import pytest

from cyborg_lm.clm.config import PaperConfig
from cyborg_lm.core.config import TrainConfig

VERIFY: Path = Path(__file__).parents[2] / "paper.toml"


def test_the_verification_config_loads_and_bad_values_are_refused(tmp_path: Path):
    """Run recipes preserve explicit settings and reject unknown firing modes."""
    config: PaperConfig = PaperConfig.read(VERIFY)
    assert config.pile.shards.train.limit is None
    assert config.pile.shards.census.limit == 200000
    assert config.pile.windows["train"] == 262144 and config.pile.context == 64
    assert config.arms["pair-mlp-programs-extras"].masks == "original"
    assert set(config.arms) == set(config.expected.arms)
    assert set(config.published.checkpoints) == set(config.expected.checkpoints)
    assert config.expected.arms["pair-mlp-alone"].start_dev_kl == 0.952642
    settings: TrainConfig = config.train.settings(
        config.arms["token-map-alone"], 1e-3, 0
    )
    assert settings.readout == "embed1" and not settings.extras
    assert settings.hidden == 16384 and settings.dev_evals == 8
    smoke: PaperConfig = PaperConfig.read(VERIFY.with_name("smoke.toml"))
    assert smoke.pile.shards.train.limit == 20000 and smoke.run != config.run
    assert all(arm.masks != "original" for arm in smoke.arms.values())
    assert config.arms["pair-mlp-shuffled-extras"].firing == "shuffled_extras"
    assert smoke.arms["random-tokens"].firing == "random_tokens"
    text: str = VERIFY.read_text().replace('firing = "oracle"', 'firing = "oracel"')
    (tmp_path / "bad.toml").write_text(text)
    with pytest.raises(ValueError, match="oracel"):
        PaperConfig.read(tmp_path / "bad.toml")
