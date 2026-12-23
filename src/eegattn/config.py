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
