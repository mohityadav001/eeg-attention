"""Test one extra rule: also remove front components whose map matches a removed one.

Uses the saved ICA files. No refit, and nothing is changed.
Usage: python scripts/twin_test.py
"""
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from eegattn.config import load_config
from eegattn.preprocessing.channels import task_mask
from eegattn.preprocessing.ica import FRONT_POLE, blink_check, find_blinks

mne.set_log_level("ERROR")
MIN_MAP_R = 0.95          # "nearly the same map"; fixed before running
cfg = load_config()
front_channels = cfg["ica"]["front_channels"]
window_s = cfg["additions_2026_12_23"]["task_window_s"]
root = Path(cfg["paths"]["derivatives"]) / "preproc"


def find_twins(maps, removed, peaks, front, min_r):
    """Components not yet removed, peaking at the front, with the map of a removed one."""
    r = np.abs(np.corrcoef(maps.T))
    return [j for j in range(maps.shape[1])
            if j not in removed and peaks[j] in front
            and any(r[i, j] >= min_r for i in removed)]


def measure(raw, ica, mask, subject, choices):
    sfreq = raw.info["sfreq"]
    front = [c for c in FRONT_POLE if c in ica.ch_names]
    blinks, away = find_blinks(raw, front, mask)
    before = raw.copy().set_eeg_reference("average")
    good = mne.pick_types(before.info, eeg=True, exclude="bads")

    def power(data, low, high):
        x = mne.filter.filter_data(data.get_data(picks=good), sfreq, low, high)[:, away]
        return x.var(axis=1)

    reference = {"alpha": power(before, 8, 13), "beta": power(before, 13, 30)}
    rows = []
    for rule, chosen in choices.items():
        ica.exclude = []
        after = ica.apply(raw.copy(), exclude=chosen).set_eeg_reference("average")
        left = blink_check(before, after, front, blinks, away)[0]
        row = {"subject": subject, "rule": rule, "n_removed": len(chosen),
               "blink_left_pct": round(left, 1)}
        for name, (low, high) in {"alpha": (8, 13), "beta": (13, 30)}.items():
            change = np.median(power(after, low, high) / reference[name] - 1)
            row[f"{name}_change_pct"] = round(float(100 * change), 1)
        row["passes"] = (row["blink_left_pct"] <= 20 and abs(row["alpha_change_pct"]) <= 10
                         and abs(row["beta_change_pct"]) <= 10)
        rows.append(row)
    return rows


rows, checked = [], 0
for path in sorted(root.glob("sub-*/*-ica.fif")):
    subject = path.parent.name[4:]
    ica = mne.preprocessing.read_ica(path)
    checked += 1
    removed = list(ica.exclude)
    maps = ica.get_components()
    peaks = [ica.ch_names[i] for i in np.abs(maps).argmax(axis=0)]
    twins = find_twins(maps, removed, peaks, front_channels, MIN_MAP_R) if removed else []
    if not twins:
        continue
    raw = mne.io.read_raw_fif(path.parent / f"sub-{subject}_desc-filtered_raw.fif", preload=True)
    raw.filter(1.0, None, picks="all")
    mask = task_mask(raw.annotations.onset, raw.annotations.description,
                     raw.n_times, raw.info["sfreq"], window_s)
    rows += measure(raw, ica, mask, subject, {"current": removed, "with_twins": removed + twins})
    print(".", end="", flush=True)

print(f"\nparticipants checked: {checked} | with a matching component: {len(rows) // 2}")
if rows:
    table = pd.DataFrame(rows)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    table.to_csv("results/tables/twin_test.csv", index=False)
    print(table.to_string(index=False))
