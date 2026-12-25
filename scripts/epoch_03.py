"""Step 5.3: make cleaned, flagged epochs. Writes new EEG under data/derivatives/epochs.

Usage: python scripts/epoch_03.py 001      (or: all; finished participants are reused)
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
from eegattn.preprocessing.epochs import near_press_mask, peak_to_peak, robust_z
from eegattn.seeds import set_seed

mne.set_log_level("ERROR")
cfg = load_config()
pre, ep = cfg["preprocessing"], cfg["epoch"]
contrast, exclusion = cfg["contrast"], cfg["exclusion"]
preproc = Path(cfg["paths"]["derivatives"]) / "preproc"
out_root = Path(cfg["paths"]["derivatives"]) / "epochs"
figures = Path("results/figures/epochs")
tables = Path("results/tables/epochs")
for folder in (out_root, figures, tables):
    folder.mkdir(parents=True, exist_ok=True)
log = get_logger("epoch_03", cfg["paths"]["logs"])
set_seed(cfg["seed"])


def build(subject):
    folder = preproc / f"sub-{subject}"
    raw = mne.io.read_raw_fif(folder / f"sub-{subject}_desc-filtered_raw.fif", preload=True)
    ica = mne.preprocessing.read_ica(folder / f"sub-{subject}-ica.fif")
    bads = json.loads((folder / f"sub-{subject}_bad_channels.json").read_text())
    events = pd.read_csv(folder / f"sub-{subject}_events.tsv", sep="\t")

    ica.apply(raw)                               # exclude was saved in Step 5.2
    raw.info["bads"] = [c for c in bads if c in raw.ch_names]
    raw.interpolate_bads(reset_bads=True)        # rebuild bad channels from neighbours
    raw.set_eeg_reference("average")             # over the 33 scalp channels (eeg type)

    stim = events[events["event_type"].isin(ep["stimulus_types"])].reset_index(drop=True)
    sfreq = raw.info["sfreq"]
    onset_samples = np.round(stim["onset"].to_numpy() * sfreq).astype(int)
    mne_events = np.column_stack([onset_samples, np.zeros(len(stim), int), np.ones(len(stim), int)])

    press = events.loc[events["event_type"] == "button_press", "onset"].to_numpy()
    stim["near_press"] = near_press_mask(stim["onset"], press, contrast["press_exclusion_s"])

    picks = mne.pick_types(raw.info, eeg=True, eog=True)   # keep EOG for the Phase 7 baseline
    # Pass metadata at construction so it shrinks with any epoch that runs off the recording edge
    epochs = mne.Epochs(raw, mne_events, tmin=pre["epoch_s"][0], tmax=pre["epoch_s"][1],
                        baseline=tuple(pre["baseline_s"]), picks=picks, metadata=stim,
                        preload=True, reject=None, reject_by_annotation=False)
    dropped = len(stim) - len(epochs)

    ptp = peak_to_peak(epochs.get_data(picks="eeg"))   # noise judged on scalp channels
    meta = epochs.metadata.copy()
    meta["ptp_uv"] = (ptp * 1e6).round(1)
    meta["robust_z"] = robust_z(ptp).round(2)
    meta["noisy"] = meta["robust_z"] > ep["reject_robust_z"]
    meta["usable"] = ~(meta["near_press"] | meta["noisy"])
    epochs.metadata = meta

    epochs.save(out_root / f"sub-{subject}_desc-clean_epo.fif", overwrite=True)
    meta.to_csv(tables / f"sub-{subject}_epochs.tsv", sep="\t", index=False)
    plot_qc(subject, meta, ptp)

    # Usable focused standards per cell, the quantity the exclusion rule reads
    focused = meta[meta["condition"].isin(contrast["train_conditions"]) & meta["usable"]
                   & meta["event_type"].isin(contrast["standards"].values())]
    cells = focused.groupby(["event_type", "attention_status"]).size()
    min_cell = int(cells.min()) if len(cells) else 0

    row = {"subject": subject, "n_epochs": len(meta), "dropped_edge": int(dropped),
           "near_press_pct": round(float(100 * meta["near_press"].mean()), 1),
           "noisy_pct": round(float(100 * meta["noisy"].mean()), 1),
           "n_bad_interpolated": len([c for c in bads if c in epochs.ch_names]),
           "min_focused_cell": min_cell,
           "excluded": bool(min_cell < exclusion["min_standards_per_cell"])}
    flags = []
    if meta["noisy"].mean() * 100 > ep["review_noisy_pct"]:
        flags.append("many_noisy")
    if row["excluded"]:
        flags.append("too_few_standards")
    row["flags"] = " ".join(flags)
    log.info("%s", row)
    return row


def plot_qc(subject, meta, ptp):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    z = robust_z(ptp)
    axes[0].hist(np.clip(z, -3, 12), bins=60, color="tab:blue")
    axes[0].axvline(cfg["epoch"]["reject_robust_z"], color="red", ls="--", label="reject above")
    axes[0].set(title=f"sub-{subject}: epoch peak-to-peak (robust z)",
                xlabel="robust z", ylabel="epochs")
    axes[0].legend()
    by_run = meta.groupby(["run", "condition"])["noisy"].mean().mul(100).unstack("condition")
    by_run.plot.bar(ax=axes[1])
    axes[1].set(title="noisy epochs by run and block (%)", xlabel="run", ylabel="% noisy")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / f"sub-{subject}_qc.png", dpi=100)
    plt.close(fig)


def finished(subject):
    path = out_root / f"sub-{subject}_desc-clean_epo.fif"
    table = tables / f"sub-{subject}_epochs.tsv"
    if path.exists() and table.exists():
        meta = pd.read_csv(table, sep="\t")
        focused = meta[meta["condition"].isin(contrast["train_conditions"]) & meta["usable"]
                       & meta["event_type"].isin(contrast["standards"].values())]
        cells = focused.groupby(["event_type", "attention_status"]).size()
        min_cell = int(cells.min()) if len(cells) else 0
        flags = []
        if meta["noisy"].mean() * 100 > ep["review_noisy_pct"]:
            flags.append("many_noisy")
        if min_cell < exclusion["min_standards_per_cell"]:
            flags.append("too_few_standards")
        return {"subject": subject, "n_epochs": len(meta),
                "near_press_pct": round(100 * meta["near_press"].mean(), 1),
                "noisy_pct": round(100 * meta["noisy"].mean(), 1),
                "min_focused_cell": min_cell,
                "excluded": min_cell < exclusion["min_standards_per_cell"],
                "flags": " ".join(flags)}
    return None


target = sys.argv[1] if len(sys.argv) > 1 else "001"
if target == "all":
    rows = []
    for path in sorted(preproc.glob("sub-*")):
        subject = path.name[4:]
        try:
            rows.append(finished(subject) or build(subject))
        except Exception as error:
            log.error("FAILED sub-%s: %s", subject, error)
else:
    rows = [build(target)]

summary = pd.DataFrame(rows)
columns = ["subject", "n_epochs", "near_press_pct", "noisy_pct", "min_focused_cell", "excluded", "flags"]
if target == "all":
    summary.to_csv("results/tables/epochs_summary_all.csv", index=False)
    print("participants:", len(summary))
    print(summary[["near_press_pct", "noisy_pct", "min_focused_cell"]].describe().round(1).T)
    print("\nexcluded for too few standards:", int(summary["excluded"].sum()))
    flagged = summary[summary["flags"] != ""]
    print("flagged:", len(flagged))
    print(flagged[columns].to_string(index=False) if len(flagged) else "none")
else:
    print(summary[columns].to_string(index=False))
