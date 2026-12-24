"""Did removing eye components change brain rhythms away from blinks? Changes nothing.

Usage: python scripts/check_rhythms.py 008 026     (or: all)
"""
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from eegattn.config import load_config
from eegattn.preprocessing.channels import task_mask
from eegattn.preprocessing.ica import FRONT_POLE, find_blinks

mne.set_log_level("ERROR")
cfg = load_config()
window_s = cfg["additions_2026_12_23"]["task_window_s"]
root = Path(cfg["paths"]["derivatives"]) / "preproc"
BANDS = {"theta_4_8": (4, 8), "alpha_8_13": (8, 13), "beta_13_30": (13, 30)}

subjects = sys.argv[1:]
if subjects == ["all"]:
    subjects = sorted(f.parent.name[4:] for f in root.glob("sub-*/*-ica.fif"))

rows = []
for subject in subjects:
    folder = root / f"sub-{subject}"
    raw = mne.io.read_raw_fif(folder / f"sub-{subject}_desc-filtered_raw.fif", preload=True)
    raw.filter(1.0, None, picks="all")
    ica = mne.preprocessing.read_ica(folder / f"sub-{subject}-ica.fif")
    sfreq = raw.info["sfreq"]
    mask = task_mask(raw.annotations.onset, raw.annotations.description,
                     raw.n_times, sfreq, window_s)
    front = [c for c in FRONT_POLE if c in ica.ch_names]
    _, away = find_blinks(raw, front, mask)

    after = ica.apply(raw.copy()).set_eeg_reference("average")
    before = raw.set_eeg_reference("average")
    good = mne.pick_types(before.info, eeg=True, exclude="bads")

    row = {"subject": subject, "blink_free_pct": round(100 * away.sum() / mask.sum())}
    for name, (low, high) in BANDS.items():
        power = []
        for data in (before, after):
            x = mne.filter.filter_data(data.get_data(picks=good), sfreq, low, high)[:, away]
            power.append(x.var(axis=1))
        # median over channels, so the few front channels do not dominate
        row[name] = round(float(100 * np.median(power[1] / power[0] - 1)), 1)
    rows.append(row)

table = pd.DataFrame(rows)
print("power change after cleaning (%), away from blinks:")
if sys.argv[1:] == ["all"]:
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    table.to_csv("results/tables/rhythm_check.csv", index=False)
    failed = table[(table["alpha_8_13"].abs() > 10) | (table["beta_13_30"].abs() > 10)]
    print(f"participants: {len(table)} | alpha or beta changed by more than 10%: {len(failed)}")
    print(failed.to_string(index=False) if len(failed) else "none")
else:
    print(table.to_string(index=False))
