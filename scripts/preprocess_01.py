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
