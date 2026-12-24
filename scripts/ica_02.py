"""Step 5.2: fit ICA and mark eye components. Saves the ICA, not new EEG.

Usage: python scripts/ica_02.py 001      (or: all)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from eegattn.config import load_config
from eegattn.logging_utils import get_logger
from eegattn.preprocessing.ica import eye_correlations, fit_ica, pick_eye_components
from eegattn.seeds import set_seed

mne.set_log_level("ERROR")
cfg = load_config()
settings = cfg["ica"]
window_s = cfg["additions_2026_12_23"]["task_window_s"]
root = Path(cfg["paths"]["derivatives"]) / "preproc"
figures = Path("results/figures/ica")
tables = Path("results/tables/ica")
figures.mkdir(parents=True, exist_ok=True)
tables.mkdir(parents=True, exist_ok=True)
log = get_logger("ica_02", cfg["paths"]["logs"])
set_seed(cfg["seed"])


def plot_components(ica, table, subject):
    n = len(table)
    columns = 6
    rows = int(np.ceil(n / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.3 * columns, 2.4 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    weights = ica.get_components()
    info = mne.pick_info(ica.info, mne.pick_channels(ica.info["ch_names"], ica.ch_names, ordered=True))
    for row, ax in zip(table.itertuples(), axes.ravel()):
        ax.axis("on")
        mne.viz.plot_topomap(weights[:, row.component], info, axes=ax, show=False)
        mark = {"remove": "  REMOVE", "review": "  REVIEW", "keep": ""}[row.decision]
        ax.set_title(f"#{row.component}  r={row.r_max:.2f}{mark}", fontsize=9,
                     color="red" if mark else "black")
    fig.suptitle(f"sub-{subject}: ICA components")
    fig.tight_layout()
    fig.savefig(figures / f"sub-{subject}_components.png", dpi=100)
    plt.close(fig)


def plot_before_after(raw, cleaned, mask, remove_count, subject):
    """20 s of task data around the largest eye-channel deflection."""
    sfreq = raw.info["sfreq"]
    show = [c for c in ["Fp1", "Fp2", "Fz", "Pz"] if c in raw.ch_names and c not in raw.info["bads"]]
    eye = mne.filter.filter_data(raw.get_data(picks=cfg["ica"]["eye_channels"][:1]), sfreq, 1.0, 10.0,
                                 verbose="error")[0]
    size = np.abs(eye) * mask
    size[size > np.percentile(size[mask], 99.5)] = 0          # skip freak jumps
    start = max(int(size.argmax() - 10 * sfreq), 0)
    stop = start + int(20 * sfreq)
    fig, axes = plt.subplots(len(show), 1, figsize=(14, 2 * len(show)), sharex=True, squeeze=False)
    for ax, name in zip(axes[:, 0], show):
        for data, label in ((raw, "before"), (cleaned, "after")):
            trace = data.get_data(picks=[name], start=start, stop=stop)[0]
            ax.plot(np.arange(len(trace)) / sfreq, (trace - np.median(trace)) * 1e6, lw=0.8, label=label)
        ax.set_ylabel(f"{name} (uV)")
    axes[0, 0].set_title(f"sub-{subject}: {remove_count} component(s) removed (1 Hz high-passed)")
    axes[0, 0].legend(loc="upper right")
    axes[-1, 0].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(figures / f"sub-{subject}_before_after.png", dpi=100)
    plt.close(fig)


def process(subject):
    folder = root / f"sub-{subject}"
    raw = mne.io.read_raw_fif(folder / f"sub-{subject}_desc-filtered_raw.fif", preload=True)
    ica, slow_removed, mask = fit_ica(raw, settings, window_s, cfg["seed"])
    r = eye_correlations(ica, slow_removed, mask, settings)
    weights = ica.get_components()
    peaks = [ica.ch_names[i] for i in np.abs(weights).argmax(axis=0)]
    remove, review = pick_eye_components(r.max(axis=1), peaks, settings["eye_r_min"],
                                         settings["front_channels"])
    ica.exclude = remove
    ica.save(folder / f"sub-{subject}-ica.fif", overwrite=True)

    table = pd.DataFrame({"component": range(len(peaks)), "peak_channel": peaks,
                          "r_max": r.max(axis=1).round(2)})
    for i, name in enumerate(settings["eye_channels"]):
        table[f"r_{name}"] = r[:, i].round(2)
    table["decision"] = ["remove" if i in remove else "review" if i in review else "keep"
                         for i in range(len(peaks))]
    table.to_csv(tables / f"sub-{subject}_components.csv", index=False)

    cleaned = ica.apply(slow_removed.copy())
    row = {"subject": subject, "n_components": len(peaks), "n_removed": len(remove),
           "n_review": len(review), "best_r": round(float(r.max()), 2),
           "iterations": int(ica.n_iter_)}
    # How much do the front channels still follow the eye channels?
    front = [c for c in ["Fp1", "Fpz", "Fp2"] if c in ica.ch_names]
    if front:
        for data, label in ((slow_removed, "eye_link_before"), (cleaned, "eye_link_after")):
            x = data.get_data(picks=front + settings["eye_channels"])
            x = mne.filter.filter_data(x, raw.info["sfreq"], *settings["eye_band_hz"], verbose="error")[:, mask]
            row[label] = round(float(np.abs(np.corrcoef(x)[:len(front), len(front):]).mean()), 2)

    plot_components(ica, table, subject)
    plot_before_after(slow_removed, cleaned, mask, len(remove), subject)
    (tables / f"sub-{subject}_summary.json").write_text(json.dumps(row))
    log.info("%s", row)
    print(table.sort_values("r_max", ascending=False).head(4).to_string(index=False))
    return row


target = sys.argv[1] if len(sys.argv) > 1 else "001"
if target == "all":
    subjects = sorted(p.name[4:] for p in root.glob("sub-*"))
else:
    subjects = [target]
summary = pd.DataFrame([process(s) for s in subjects])
print()
print(summary.to_string(index=False))
