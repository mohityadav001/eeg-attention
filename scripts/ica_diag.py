"""How much task data did each ICA actually learn from? Changes nothing.

Usage: python scripts/ica_diag.py
"""
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from eegattn.config import load_config
from eegattn.preprocessing.channels import task_mask
from eegattn.preprocessing.ica import FRONT_POLE, find_blinks

mne.set_log_level("ERROR")
cfg = load_config()
decim = cfg["ica"]["decim"]
window_s = cfg["additions_2026_12_23"]["task_window_s"]
root = Path(cfg["paths"]["derivatives"]) / "preproc"

rows = []
for folder in sorted(root.glob("sub-*")):
    subject = folder.name[4:]
    ica_file = folder / f"sub-{subject}-ica.fif"
    if not ica_file.exists():
        continue
    raw = mne.io.read_raw_fif(folder / f"sub-{subject}_desc-filtered_raw.fif", preload=True)
    raw.filter(1.0, None, picks="all")
    ica = mne.preprocessing.read_ica(ica_file)
    mask = task_mask(raw.annotations.onset, raw.annotations.description,
                     raw.n_times, raw.info["sfreq"], window_s)
    data = raw.get_data(picks=ica.ch_names)[:, mask] * 1e6
    front = [c for c in FRONT_POLE if c in ica.ch_names]
    blinks, _ = find_blinks(raw, front, mask)
    front_data = mne.filter.filter_data(raw.get_data(picks=front).mean(axis=0),
                                        raw.info["sfreq"], 1.0, 10.0)
    rows.append({
        "subject": subject,
        "used_pct": round(100 * ica.n_samples_ / np.ceil(mask.sum() / decim)),
        "typical_sd_uv": round(float(np.median(data.std(axis=1)))),
        "blink_uv": round(float(np.median(front_data[blinks]) * 1e6)) if len(blinks) else 0,
    })
    print(".", end="", flush=True)

table = pd.DataFrame(rows)
summary = pd.read_csv("results/tables/ica_summary_all.csv", dtype={"subject": str, "flags": str})
table = table.merge(summary[["subject", "n_removed", "blink_left_pct", "flags"]], on="subject")
table["flags"] = table["flags"].fillna("")
table.to_csv("results/tables/ica_diagnostic.csv", index=False)

print("\n\nflagged participants and pilots:")
show = table[(table["flags"] != "") | table["subject"].isin(["001", "003", "004"])]
print(show.sort_values("used_pct").to_string(index=False))
print("\ndata used by the ICA fit (%):")
print(table["used_pct"].describe().round().to_string())
print("\nparticipants with less than 70% used:", int((table["used_pct"] < 70).sum()))
print("rank correlation, data used vs blink left:",
      round(float(table["used_pct"].rank().corr(table["blink_left_pct"].rank())), 2))
