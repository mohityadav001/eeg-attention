"""Is the blink split over several components? Tries removing different sets. Changes nothing.

Usage: python scripts/split_check.py 008 0 1 2
"""
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from eegattn.config import load_config
from eegattn.preprocessing.channels import task_mask
from eegattn.preprocessing.ica import FRONT_POLE, blink_check, find_blinks

mne.set_log_level("ERROR")
cfg = load_config()
window_s = cfg["additions_2026_12_23"]["task_window_s"]
subject, parts = sys.argv[1], [int(x) for x in sys.argv[2:]]
folder = Path(cfg["paths"]["derivatives"]) / "preproc" / f"sub-{subject}"
raw = mne.io.read_raw_fif(folder / f"sub-{subject}_desc-filtered_raw.fif", preload=True)
raw.filter(1.0, None, picks="all")
ica = mne.preprocessing.read_ica(folder / f"sub-{subject}-ica.fif")
sfreq = raw.info["sfreq"]
mask = task_mask(raw.annotations.onset, raw.annotations.description,
                 raw.n_times, sfreq, window_s)
front = [c for c in FRONT_POLE if c in ica.ch_names]
blinks, away = find_blinks(raw, front, mask)

# How strongly do these components move together? ICA components should hardly do so.
sources = ica.get_sources(raw).get_data()[parts][:, mask]
print(f"correlation between components {parts}:")
print(np.round(np.corrcoef(sources), 2))

before = raw.copy().set_eeg_reference("average")
good = mne.pick_types(before.info, eeg=True, exclude="bads")


def power(data, low, high):
    x = mne.filter.filter_data(data.get_data(picks=good), sfreq, low, high)[:, away]
    return x.var(axis=1)


reference = {"alpha": power(before, 8, 13), "beta": power(before, 13, 30)}
ica.exclude = []
choices = [[p] for p in parts] + [parts[:n] for n in range(2, len(parts) + 1)]
rows = []
for chosen in choices:
    after = ica.apply(raw.copy(), exclude=chosen).set_eeg_reference("average")
    row = {"removed": str(chosen),
           "blink_left_pct": round(blink_check(before, after, front, blinks, away)[0], 1)}
    for name, (low, high) in {"alpha": (8, 13), "beta": (13, 30)}.items():
        change = np.median(power(after, low, high) / reference[name] - 1)
        row[f"{name}_change_pct"] = round(float(100 * change), 1)
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
