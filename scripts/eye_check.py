"""Do the eye channels see blinks? Plots 20 s of eye channels, front channels and components.

Usage: python scripts/eye_check.py 001
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

mne.set_log_level("ERROR")
sub = sys.argv[1]
folder = Path("data/derivatives/preproc") / f"sub-{sub}"
raw = mne.io.read_raw_fif(folder / f"sub-{sub}_desc-filtered_raw.fif", preload=True)
raw.filter(1.0, 10.0, picks="all")
ica = mne.preprocessing.read_ica(folder / f"sub-{sub}-ica.fif")
table = pd.read_csv(f"results/tables/ica/sub-{sub}_components.csv")

# 20 s starting one minute after the first tone: a focused block, chosen without looking
tones = raw.annotations.onset[[d.endswith("_tone") for d in raw.annotations.description]]
start = int((tones[0] + 60) * raw.info["sfreq"])
stop = start + int(20 * raw.info["sfreq"])

channels = [c for c in ["REye", "LEye", "Fp1", "Fp2", "F7", "F8"] if c in raw.ch_names]
traces = [(c, raw.get_data(picks=[c], start=start, stop=stop)[0] * 1e6, "uV") for c in channels]
front = table[table.peak_channel.isin(["Fp1", "Fpz", "Fp2"]) | (table.decision == "remove")]
sources = ica.get_sources(raw, start=start, stop=stop).get_data()
for row in front.sort_values("component").head(6).itertuples():
    label = f"#{row.component} {row.peak_channel}" + (" REMOVE" if row.decision == "remove" else "")
    traces.append((label, sources[row.component], "a.u."))

fig, axes = plt.subplots(len(traces), 1, figsize=(14, 1.4 * len(traces)), sharex=True)
time = np.arange(stop - start) / raw.info["sfreq"]
for ax, (label, trace, unit) in zip(axes, traces):
    ax.plot(time, trace, lw=0.8, color="black" if unit == "uV" else "tab:red")
    ax.set_ylabel(f"{label}\n({unit})", fontsize=8)
axes[0].set_title(f"sub-{sub}: 1-10 Hz, before cleaning")
axes[-1].set_xlabel("Time (s)")
fig.tight_layout()
out = Path("results/figures/ica") / f"sub-{sub}_eye_check.png"
fig.savefig(out, dpi=100)
print("saved", out)
