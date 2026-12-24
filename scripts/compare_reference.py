"""Compare bad-channel detection on the original and median reference. Saves no EEG.

Usage: python scripts/compare_reference.py 004      (or: all)
"""
import sys
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from eegattn.config import load_config
from eegattn.preprocessing import channels

mne.set_log_level("ERROR")
cfg = load_config()
pre, settings = cfg["preprocessing"], cfg["bad_channels"]
window_s = cfg["additions_2026_12_23"]["task_window_s"]
figures = Path("results/figures/reference_comparison")
figures.mkdir(parents=True, exist_ok=True)


def load(path):
    raw = mne.io.read_raw_eeglab(path, preload=True)
    table = pd.read_csv(str(path)[: -len("_eeg.set")] + "_channels.tsv", sep="\t")
    raw.set_channel_types({n: t.lower() for n, t in zip(table["name"], table["type"])})
    raw.set_montage("colin27_1020", on_missing="ignore")
    if not np.isclose(raw.info["sfreq"], pre["sfreq_hz"], atol=1e-4):
        raw.resample(pre["sfreq_hz"])
    return raw


def detect(raw):
    return channels.find_bad_channels(
        raw, settings, pre["non_scalp_channels"], window_s, cfg["seed"])[0]


def plot(raw, differ, name):
    """Channel-by-second amplitude in both references; disputed channels in red."""
    scalp = raw.copy().drop_channels(
        [c for c in pre["non_scalp_channels"] if c in raw.ch_names])
    mask = channels.task_mask(raw.annotations.onset, raw.annotations.description,
                              raw.n_times, raw.info["sfreq"], window_s)
    n = int(raw.info["sfreq"])
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    for ax, label in zip(axes, ("original", "median")):
        data = scalp.get_data()
        if label == "median":
            data = channels.median_reference(data)
        data = mne.filter.filter_data(data, n, 1.0, None)[:, mask]
        k = data.shape[1] // n
        sd = data[:, : k * n].reshape(len(data), k, n).std(axis=2) * 1e6
        image = ax.imshow(np.log10(sd + 1e-3), aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(scalp.ch_names)), scalp.ch_names, fontsize=7)
        for tick in ax.get_yticklabels():
            if tick.get_text() in differ:
                tick.set_color("red")
        ax.set(title=f"{name}: {label} reference", xlabel="Task time (s)")
        fig.colorbar(image, ax=ax, label="log10 SD (uV)")
    fig.tight_layout()
    fig.savefig(figures / f"{name}.png", dpi=100)
    plt.close(fig)


target = sys.argv[1] if len(sys.argv) > 1 else "004"
pattern = "sub-*" if target == "all" else f"sub-{target}"
rows = []
for path in sorted(Path(cfg["paths"]["raw"]).glob(f"{pattern}/eeg/*_eeg.set")):
    name = path.name[: -len("_eeg.set")]
    raw = load(path)
    median = detect(raw)
    # Same function and thresholds, with the median subtraction switched off
    with patch.object(channels, "median_reference", lambda data: data):
        original = detect(raw)
    differ = set(median) ^ set(original)
    if differ:
        plot(raw, differ, name)
    rows.append({
        "recording": name,
        "n_median": len(median),
        "n_original": len(original),
        "only_median": "; ".join(f"{c}({'+'.join(median[c])})" for c in sorted(set(median) - set(original))),
        "only_original": "; ".join(f"{c}({'+'.join(original[c])})" for c in sorted(set(original) - set(median))),
        "both": " ".join(sorted(set(median) & set(original))),
    })
    print(f"{name}: median {sorted(median)} | original {sorted(original)}", flush=True)

table = pd.DataFrame(rows)
Path("results/tables").mkdir(parents=True, exist_ok=True)
table.to_csv(f"results/tables/reference_comparison_{target}.csv", index=False)
disagree = table[(table["only_median"] != "") | (table["only_original"] != "")]
print(f"\nrecordings: {len(table)} | same result: {len(table) - len(disagree)} | different: {len(disagree)}")
print(f"channel flags: median {table['n_median'].sum()} | original {table['n_original'].sum()}")
for _, row in disagree.iterrows():
    print(f"\n{row['recording']}\n  only median:   {row['only_median'] or '-'}"
          f"\n  only original: {row['only_original'] or '-'}")
