#!/usr/bin/env bash
# Step 5.1: bad-channel code, preprocessing script and tests. Existing files are kept.
set -euo pipefail
cd "${1:-.}"
[ -d src/eegattn ] || { echo "Run this from the project folder"; exit 1; }

write() {
    if [ -e "$1" ]; then echo "kept     $1"; cat > /dev/null; else cat > "$1"; echo "created  $1"; fi
}

write src/eegattn/preprocessing/channels.py <<'PY'
"""Find bad scalp channels on task periods (criteria from the PREP pipeline)."""
import mne
import numpy as np
from pyprep.find_noisy_channels import NoisyChannels


def task_mask(onsets, labels, n_samples, sfreq, window_s):
    """True for samples within window_s after a tone or square. Attention is not used."""
    mask = np.zeros(n_samples, dtype=bool)
    for onset, label in zip(onsets, labels):
        if str(label).endswith(("_tone", "_bar")):
            start = int(round(onset * sfreq))
            mask[start: start + int(round(window_s * sfreq))] = True
    return mask


def median_reference(data):
    """Subtract the median across channels; the result ignores the original reference."""
    return data - np.median(data, axis=0, keepdims=True)


def decide_bads(flags, frontal):
    """flags: {test: [channels]}. A frontal channel flagged only for amplitude is kept."""
    reasons = {}
    for test, channels in flags.items():
        for channel in channels:
            reasons.setdefault(channel, []).append(test)
    return {c: r for c, r in reasons.items() if not (c in frontal and r == ["deviation"])}


def find_bad_channels(raw, settings, non_scalp, window_s, seed):
    """Return ({channel: [reasons]}, {channel: task SD in uV}). Does not change raw."""
    scalp = raw.copy().drop_channels([c for c in non_scalp if c in raw.ch_names])
    ref = mne.io.RawArray(median_reference(scalp.get_data()), scalp.info, verbose="error")
    ref.filter(settings["detect_highpass_hz"], None, verbose="error")
    mask = task_mask(raw.annotations.onset, raw.annotations.description,
                     raw.n_times, raw.info["sfreq"], window_s)
    task = mne.io.RawArray(ref.get_data()[:, mask], scalp.info, verbose="error")

    noisy = NoisyChannels(task, do_detrend=False, random_state=seed)
    noisy.find_bad_by_nan_flat()
    noisy.find_bad_by_deviation(deviation_threshold=settings["deviation_z"])
    noisy.find_bad_by_hfnoise(HF_zscore_threshold=settings["hf_noise_z"])
    noisy.find_bad_by_correlation(
        correlation_secs=settings["correlation_window_s"],
        correlation_threshold=settings["correlation_min"],
        frac_bad=settings["correlation_bad_fraction"])
    found = noisy.get_bads(as_dict=True)
    flags = {key.replace("bad_by_", ""): list(map(str, value))
             for key, value in found.items() if key != "bad_all"}

    sd = dict(zip(task.ch_names, task.get_data().std(axis=1) * 1e6))
    return decide_bads(flags, settings["frontal_channels"]), sd
PY

write scripts/preprocess_01.py <<'PY'
"""Step 5.1: combine runs, resample, find bad channels, filter.

Usage: python scripts/preprocess_01.py 004      (one participant)
       python scripts/preprocess_01.py all
"""
import json
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from eegattn.config import load_config
from eegattn.logging_utils import get_logger
from eegattn.preprocessing.channels import find_bad_channels
from eegattn.seeds import set_seed

mne.set_log_level("ERROR")
cfg = load_config()
pre, settings = cfg["preprocessing"], cfg["bad_channels"]
window_s = cfg["additions_2026_12_23"]["task_window_s"]
raw_root = Path(cfg["paths"]["raw"])
out_root = Path(cfg["paths"]["derivatives"]) / "preproc"
log = get_logger("preprocess_01", cfg["paths"]["logs"])
set_seed(cfg["seed"])


def process(subject):
    out = out_root / f"sub-{subject}"
    out.mkdir(parents=True, exist_ok=True)
    parts, tables, bads, patterns, offset = [], [], {}, [], 0.0

    for path in sorted(raw_root.glob(f"sub-{subject}/eeg/*_eeg.set")):
        base = str(path)[: -len("_eeg.set")]
        run = Path(base).name.split("_run-")[1]
        raw = mne.io.read_raw_eeglab(path, preload=True)
        channels = pd.read_csv(base + "_channels.tsv", sep="\t")
        raw.set_channel_types(
            {n: t.lower() for n, t in zip(channels["name"], channels["type"])})
        raw.set_montage("colin27_1020", on_missing="ignore")
        if not np.isclose(raw.info["sfreq"], pre["sfreq_hz"], atol=1e-4):
            raw.resample(pre["sfreq_hz"])

        # Detect before the low-pass, because one test looks above 40 Hz
        reasons, sd = find_bad_channels(
            raw, settings, pre["non_scalp_channels"], window_s, cfg["seed"])
        for channel, why in reasons.items():
            bads.setdefault(channel, []).extend(f"run-{run}:{w}" for w in why)
        patterns.append(pd.Series(sd))

        raw.filter(pre["highpass_hz"], pre["lowpass_hz"], picks="all")

        events = pd.read_csv(base + "_events.tsv", sep="\t")
        events["run"] = run
        events["onset"] += offset           # time within the combined file
        offset += raw.n_times / raw.info["sfreq"]
        tables.append(events)
        parts.append(raw)

    raw = mne.concatenate_raws(parts)
    raw.info["bads"] = sorted(bads)
    events = pd.concat(tables, ignore_index=True)

    # Do the event times still line up after resampling and joining?
    times = np.sort(raw.annotations.onset)
    idx = np.clip(np.searchsorted(times, events["onset"]), 1, len(times) - 1)
    error_ms = 1000 * np.minimum(np.abs(events["onset"] - times[idx]),
                                 np.abs(events["onset"] - times[idx - 1])).max()

    row = {"subject": subject, "runs": len(parts), "n_bad": len(bads),
           "bad_channels": " ".join(sorted(bads)), "max_event_error_ms": round(float(error_ms), 1)}
    if len(patterns) == 2:                  # do the two runs look alike?
        a, b = patterns
        row["run_sd_ratio"] = round(float(b.median() / a.median()), 2)
        row["run_pattern_corr"] = round(float(np.corrcoef(np.log(a), np.log(b[a.index]))[0, 1]), 2)

    raw.save(out / f"sub-{subject}_desc-filtered_raw.fif", overwrite=True)
    events.to_csv(out / f"sub-{subject}_events.tsv", sep="\t", index=False)
    (out / f"sub-{subject}_bad_channels.json").write_text(json.dumps(bads, indent=2))
    log.info("sub-%s | runs %d | bad %d %s | event error %.1f ms",
             subject, len(parts), len(bads), sorted(bads), error_ms)
    return row


target = sys.argv[1] if len(sys.argv) > 1 else "004"
if target == "all":
    subjects = sorted(p.name[4:] for p in raw_root.glob("sub-*"))
else:
    subjects = [target]
summary = pd.DataFrame([process(s) for s in subjects])
Path("results/tables").mkdir(parents=True, exist_ok=True)
summary.to_csv(f"results/tables/bad_channels_{target}.csv", index=False)
print(summary.to_string(index=False) if len(summary) < 5 else summary.describe().round(2).T)
if len(summary) >= 5:
    print("\nmore than 6 bad channels:")
    print(summary.loc[summary["n_bad"] > 6, ["subject", "n_bad", "bad_channels"]].to_string(index=False))
PY

write tests/test_preprocessing.py <<'PY'
import numpy as np

from eegattn.preprocessing.channels import decide_bads, median_reference, task_mask


def test_median_reference_ignores_original_reference():
    data = np.random.default_rng(0).normal(size=(5, 100))
    shift = np.random.default_rng(1).normal(size=100)
    assert np.allclose(median_reference(data), median_reference(data - shift))


def test_task_mask_uses_only_stimuli():
    mask = task_mask([1.0, 5.0], ["low_tone", "button_press"], 100, 10, 1.0)
    assert mask[10:20].all() and mask.sum() == 10


def test_frontal_amplitude_flag_is_not_enough():
    flags = {"deviation": ["Fp1", "Cz"], "correlation": ["Fp2"]}
    assert set(decide_bads(flags, ["Fp1", "Fp2"])) == {"Cz", "Fp2"}
PY
echo "Step 5.1 files ready"
