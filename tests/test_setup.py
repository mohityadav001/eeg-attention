from pathlib import Path

import pytest
import yaml

from eegattn.config import load_config
from eegattn.logging_utils import get_logger
from eegattn.seeds import set_seed

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"


def test_config_matches_plan():
    cfg = load_config(CONFIG)
    assert cfg["preprocessing"]["reference"] == "average"
    assert cfg["contrast"]["standards"] == {"auditory": "low_tone", "visual": "dark_bar"}


def test_bad_filter_is_rejected(tmp_path):
    cfg = load_config(CONFIG)
    cfg["preprocessing"]["lowpass_hz"] = 200
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        load_config(bad)


def test_same_seed_same_numbers():
    assert (set_seed(1).random(5) == set_seed(1).random(5)).all()


def test_logger_writes_file(tmp_path):
    get_logger("unit_test", tmp_path).info("hello")
    assert "hello" in (tmp_path / "unit_test.log").read_text()
