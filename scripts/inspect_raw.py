"""Step 4.1: look at one raw recording. Reads only; changes nothing in data/raw.

Usage: python scripts/inspect_raw.py 001
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from eegattn.config import load_config
from eegattn.logging_utils import get_logger

cfg = load_config()
subject = sys.argv[1] if len(sys.argv) > 1 else "001"
log = get_logger("inspect_raw", cfg["paths"]["logs"])
figures = Path("results/figures")
figures.mkdir(parents=True, exist_ok=True)

set_path = sorted(Path(cfg["paths"]["raw"]).glob(f"sub-{subject}/eeg/*_eeg.set"))[0]
base = str(set_path)[: -len("_eeg.set")]
name = Path(base).name
raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="error")

# Channel types come from the BIDS table, not from guesses
table = pd.read_csv(base + "_channels.tsv", sep="\t")
raw.set_channel_types({n: t.lower() for n, t in zip(table["name"], table["type"])},
                      verbose="error")
raw.set_montage("colin27_1020", on_missing="warn")

log.info("recording: %s", name)
log.info("sampling rate: %.3f Hz | duration: %.1f min", raw.info["sfreq"], raw.times[-1] / 60)
types = raw.get_channel_types()
log.info("channel types: %s", {t: types.count(t) for t in sorted(set(types))})

# 1. Timing: do MNE's event times match the BIDS table?
events = pd.read_csv(base + "_events.tsv", sep="\t")
in_set = np.sort(raw.annotations.onset)
idx = np.clip(np.searchsorted(in_set, events["onset"]), 1, len(in_set) - 1)
diff = np.minimum(np.abs(events["onset"] - in_set[idx]), np.abs(events["onset"] - in_set[idx - 1]))
log.info("largest event time difference: %.1f ms", 1000 * diff.max())

# 2. Amplitude per channel after a 1 Hz high-pass (a copy, for inspection only)
view = raw.copy().filter(1.0, None, picks=["eeg", "eog", "misc"], verbose="error")
picks = mne.pick_types(view.info, eeg=True)
names = [view.ch_names[i] for i in picks]
std_uv = view.get_data(picks=picks).std(axis=1) * 1e6
log_std = np.log(std_uv + 1e-12)
mad = np.median(np.abs(log_std - np.median(log_std)))
z = (log_std - np.median(log_std)) / (1.4826 * mad)
log.info("median scalp channel SD: %.1f uV", np.median(std_uv))
flags = {n: round(float(s), 1) for n, s, zi in zip(names, std_uv, z) if abs(zi) > 3.5 or s < 0.5}
log.info("channels to look at (name: SD in uV): %s", flags or "none")

# 3. Figures
start = min(300.0, raw.times[-1] / 2)
fig = view.copy().crop(start, start + 10).plot(
    duration=10, n_channels=len(view.ch_names), scalings=dict(eeg=40e-6, eog=100e-6, misc=40e-6),
    show=False, show_scrollbars=False, verbose="error")
fig.set_size_inches(14, 10)
fig.savefig(figures / f"{name}_traces.png", dpi=110)
plt.close(fig)

spectrum = raw.compute_psd(method="welch", fmax=100, n_fft=int(4 * raw.info["sfreq"]),
                           picks="eeg", verbose="error")
fig = spectrum.plot(show=False)
fig.savefig(figures / f"{name}_psd.png", dpi=110)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
im, _ = mne.viz.plot_topomap(std_uv, mne.pick_info(view.info, picks), axes=ax,
                             names=names, show=False)
fig.colorbar(im, ax=ax, label="SD (uV)")
fig.savefig(figures / f"{name}_channel_sd.png", dpi=110)
plt.close(fig)
log.info("figures saved in %s", figures)
