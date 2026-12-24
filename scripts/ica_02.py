"""Step 5.2: fit ICA, mark eye components, check how much blink is left.

Usage: python scripts/ica_02.py 001      (or: all; finished participants are reused)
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
from eegattn.preprocessing.ica import (FRONT_POLE, add_matching_maps, blink_check, eye_signal_correlations,
                                       find_blinks, fit_ica, pick_eye_components)
from eegattn.seeds import set_seed

mne.set_log_level("ERROR")
METHOD = "front_minus_eye_v2"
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
    columns = 6
    rows = int(np.ceil(len(table) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.3 * columns, 2.4 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    weights = ica.get_components()
    for row, ax in zip(table.itertuples(), axes.ravel()):
        ax.axis("on")
        mne.viz.plot_topomap(weights[:, row.component], ica.info, axes=ax, show=False)
        mark = {"remove": "  REMOVE", "review": "  REVIEW", "keep": ""}[row.decision]
        ax.set_title(f"#{row.component}  r={row.r_max:.2f}{mark}", fontsize=9,
                     color="red" if mark else "black")
    fig.suptitle(f"sub-{subject}: ICA components")
    fig.tight_layout()
    fig.savefig(figures / f"sub-{subject}_components.png", dpi=100)
    plt.close(fig)


def plot_before_after(before, after, blinks, front, removed, subject):
    """20 s around a blink of typical (median) size."""
    sfreq = before.info["sfreq"]
    start = 0
    if len(blinks):
        size = before.get_data(picks=front).mean(axis=0)[blinks]
        middle = blinks[np.argsort(size)[len(size) // 2]]
        start = max(int(middle - 10 * sfreq), 0)
    stop = start + int(20 * sfreq)
    show = [c for c in ["Fp1", "Fpz", "Fz", "Pz"]
            if c in before.ch_names and c not in before.info["bads"]]
    fig, axes = plt.subplots(len(show), 1, figsize=(14, 2 * len(show)), sharex=True, squeeze=False)
    for ax, name in zip(axes[:, 0], show):
        for data, label in ((before, "before"), (after, "after")):
            trace = data.get_data(picks=[name], start=start, stop=stop)[0]
            ax.plot(np.arange(len(trace)) / sfreq, (trace - np.median(trace)) * 1e6, lw=0.8, label=label)
        ax.set_ylabel(f"{name} (uV)")
    axes[0, 0].set_title(f"sub-{subject}: {removed} component(s) removed (1 Hz, average reference)")
    axes[0, 0].legend(loc="upper right")
    axes[-1, 0].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(figures / f"sub-{subject}_before_after.png", dpi=100)
    plt.close(fig)


def process(subject):
    folder = root / f"sub-{subject}"
    raw = mne.io.read_raw_fif(folder / f"sub-{subject}_desc-filtered_raw.fif", preload=True)
    ica, slow_removed, mask = fit_ica(raw, settings, window_s, cfg["seed"])
    names, r = eye_signal_correlations(ica, slow_removed, mask, settings)
    peaks = [ica.ch_names[i] for i in np.abs(ica.get_components()).argmax(axis=0)]
    remove, review = pick_eye_components(r.max(axis=1), peaks, settings["eye_r_min"],
                                         settings["front_channels"])
    remove = add_matching_maps(ica.get_components(), remove, peaks,
                               settings["front_channels"], settings["matching_map_r"])
    review = [i for i in review if i not in remove]

    # Check the result on data with the same average reference before and after
    before = slow_removed.copy().set_eeg_reference("average")
    after = slow_removed.copy()
    if remove:
        ica.apply(after, exclude=remove)
    after.set_eeg_reference("average")
    front = [c for c in FRONT_POLE if c in ica.ch_names]
    blinks, away = find_blinks(slow_removed, front, mask)
    left, other = blink_check(before, after, front, blinks, away)

    ica.exclude = remove
    ica.save(folder / f"sub-{subject}-ica.fif", overwrite=True)

    table = pd.DataFrame({"component": range(len(peaks)), "peak_channel": peaks,
                          "r_max": r.max(axis=1).round(2)})
    for i, name in enumerate(names):
        table[f"r_{name}"] = r[:, i].round(2)
    table["decision"] = ["remove" if i in remove else "review" if i in review else "keep"
                         for i in range(len(peaks))]
    table.to_csv(tables / f"sub-{subject}_components.csv", index=False)

    flags = []
    if not left <= settings["blink_left_max_pct"]:
        flags.append("blink_left")
    if not remove:
        flags.append("none_removed")
    if len(remove) > 3:
        flags.append("many_removed")
    row = {"subject": subject, "method": METHOD, "n_components": len(peaks),
           "n_removed": len(remove), "n_review": len(review), "n_blinks": len(blinks),
           "blink_left_pct": round(left, 1), "other_removed_pct": round(other, 1),
           "iterations": int(ica.n_iter_),
           "used_pct": round(100 * ica.n_samples_ / np.ceil(mask.sum() / settings["decim"])), "flags": " ".join(flags)}

    plot_components(ica, table, subject)
    plot_before_after(before, after, blinks, front, len(remove), subject)
    (tables / f"sub-{subject}_summary.json").write_text(json.dumps(row))
    log.info("%s", row)
    return row


def finished(subject):
    """The saved result of an earlier run with the same method, if any."""
    path = tables / f"sub-{subject}_summary.json"
    if path.exists():
        row = json.loads(path.read_text())
        if row.get("method") == METHOD:
            return row
    return None


target = sys.argv[1] if len(sys.argv) > 1 else "001"
if target == "all":
    rows = []
    for path in sorted(root.glob("sub-*")):
        subject = path.name[4:]
        try:
            rows.append(finished(subject) or process(subject))
        except Exception as error:          # report, then carry on with the others
            log.error("FAILED sub-%s: %s", subject, error)
else:
    rows = [process(target)]

summary = pd.DataFrame(rows)
columns = ["subject", "used_pct", "n_removed", "n_blinks", "blink_left_pct", "other_removed_pct", "flags"]
if target == "all":
    summary.to_csv("results/tables/ica_summary_all.csv", index=False)
    print("\nparticipants:", len(summary))
    print(summary[["n_removed", "blink_left_pct", "other_removed_pct"]].describe().round(1).T)
    flagged = summary[summary["flags"] != ""]
    print("\nflagged for review:", len(flagged))
    print(flagged[columns].to_string(index=False) if len(flagged) else "none")
else:
    print(summary[columns].to_string(index=False))
