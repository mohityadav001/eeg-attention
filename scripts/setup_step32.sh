#!/usr/bin/env bash
# Step 3.2: configuration, seeds, logging and tests. Existing files are kept.
set -euo pipefail
cd "${1:-/home/mohityadav001/Documents/Projects/EEG/eeg-attention}"

write() {
    if [ -e "$1" ]; then echo "kept     $1"; cat > /dev/null; else cat > "$1"; echo "created  $1"; fi
}

write configs/experiment.yaml <<'YAML'
# Analysis plan v1.0, with the average-reference amendment of 2026-12-23.
# Do not change any value after seeing a decoding score.
seed: 42
paths:
  raw: data/raw/ds002893
  derivatives: data/derivatives
  logs: results/logs
preprocessing:
  sfreq_hz: 250.0              # the 10 files at 250.029 Hz are resampled to this
  highpass_hz: 0.1
  lowpass_hz: 40.0
  ica_fit_highpass_hz: 1.0
  reference: average           # over scalp EEG channels only
  non_scalp_channels: [LM, REye, LEye]
  epoch_s: [-0.2, 0.6]
  baseline_s: [-0.2, 0.0]
contrast:
  standards: {auditory: low_tone, visual: dark_bar}
  train_conditions: [attend_auditory, attend_visual]
  press_exclusion_s: [-0.5, 0.8]   # around each stimulus
exclusion:
  min_standards_per_cell: 100
  max_bad_scalp_channels: 6
  min_target_detection: 0.5
evaluation:
  outer: leave_one_subject_out
  inner_group_folds: 5
  deep_model_seeds: 5
statistics:
  permutations: 1000
  alpha: 0.05
  correction: holm
  min_useful_gain: 0.02        # H3, balanced accuracy
YAML

write src/eegattn/config.py <<'PY'
"""Load the experiment settings and fail early if something is wrong."""
from pathlib import Path

import yaml

REQUIRED = ("seed", "paths", "preprocessing", "contrast", "exclusion", "evaluation", "statistics")


def load_config(path="configs/experiment.yaml"):
    cfg = yaml.safe_load(Path(path).read_text())
    missing = [key for key in REQUIRED if key not in cfg]
    if missing:
        raise ValueError(f"Missing sections in {path}: {missing}")
    pre = cfg["preprocessing"]
    if not pre["highpass_hz"] < pre["lowpass_hz"] < pre["sfreq_hz"] / 2:
        raise ValueError("Need highpass < lowpass < half the sampling rate")
    start, stop = pre["epoch_s"]
    base_start, base_stop = pre["baseline_s"]
    if not start <= base_start < base_stop <= stop:
        raise ValueError("The baseline must lie inside the epoch")
    return cfg
PY

write src/eegattn/seeds.py <<'PY'
"""Make random steps repeatable."""
import random

import numpy as np


def set_seed(seed):
    """Seed the global generators and return a NumPy generator to pass around."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # installed in Phase 8
        torch.manual_seed(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)
PY

write src/eegattn/logging_utils.py <<'PY'
"""Write messages to the screen and to a log file."""
import logging
from pathlib import Path


def get_logger(name, log_dir="results/logs"):
    logger = logging.getLogger(name)
    if logger.handlers:            # already set up: avoid duplicate lines
        return logger
    logger.setLevel(logging.INFO)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(Path(log_dir) / f"{name}.log")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger
PY

write tests/test_setup.py <<'PY'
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
PY
