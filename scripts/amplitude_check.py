"""Step 4.1b: why is the amplitude high? Reads only.

Usage: python scripts/amplitude_check.py 001
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

from eegattn.config import load_config

cfg = load_config()
subject = sys.argv[1] if len(sys.argv) > 1 else "001"
set_path = sorted(Path(cfg["paths"]["raw"]).glob(f"sub-{subject}/eeg/*_eeg.set"))[0]
raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="error")
others = [c for c in cfg["preprocessing"]["non_scalp_channels"] if c in raw.ch_names]
raw.drop_channels(others)
fs = raw.info["sfreq"]

# True for samples within 1 s after any stimulus (task running, not a break)
task = np.zeros(raw.n_times, dtype=bool)
for onset, label in zip(raw.annotations.onset, raw.annotations.description):
    if label.endswith(("_tone", "_bar")):
        task[int(onset * fs): int((onset + 1) * fs)] = True


def summary(x):
    """Median over channels of the ordinary SD and of an outlier-resistant SD, in uV."""
    sd = x.std(axis=1)
    mad = np.median(np.abs(x - np.median(x, axis=1, keepdims=True)), axis=1)
    return np.median(sd) * 1e6, np.median(1.4826 * mad) * 1e6


print(f"share of recording during task: {task.mean():.0%}")
print(f"{'version':<28}{'SD':>8}{'robust SD':>11}")
for label, low, high, average in [
    ("1 Hz high-pass", 1.0, None, False),
    ("1-40 Hz", 1.0, 40.0, False),
    ("1-40 Hz, average reference", 1.0, 40.0, True),
]:
    data = raw.copy().filter(low, high, verbose="error").get_data()
    if average:
        data = data - data.mean(axis=0, keepdims=True)
    for part, mask in [("all", slice(None)), ("task", task)]:
        sd, robust = summary(data[:, mask])
        print(f"{label + ' (' + part + ')':<36}{sd:>8.1f}{robust:>11.1f}")
    if label == "1-40 Hz":
        n = int(fs)
        k = data.shape[1] // n
        per_second = np.median(data[:, : k * n].reshape(len(data), k, n).std(axis=2), axis=0) * 1e6
        in_task = task[: k * n].reshape(k, n).mean(axis=1) > 0.5

minutes = np.arange(k) / 60
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(minutes, per_second, lw=0.6, color="black")
ax.fill_between(minutes, 0, 1, where=in_task, color="tab:green", alpha=0.2,
                transform=ax.get_xaxis_transform(), label="task running")
ax.set(xlabel="Time (min)", ylabel="Median channel SD per second (uV)", yscale="log")
ax.legend()
out = Path("results/figures") / f"sub-{subject}_amplitude_over_time.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
print("figure:", out)
