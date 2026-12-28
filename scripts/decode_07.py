"""Step 7.1: H1 baseline decoding, attended vs ignored, across subjects.

Runs two feature sets (flattened voltages, per-channel time-bin means) through the
same leave-one-subject-out logistic regression and compares them. Exploratory
significance here is a quick signed-rank test; the frozen permutation test is 7.1b.
Usage: python scripts/decode_07.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from eegattn.config import load_config
from eegattn.evaluation.cohort import primary_subjects
from eegattn.evaluation.decoding import loso_scores, make_features
from eegattn.seeds import set_seed

mne.set_log_level("ERROR")
cfg = load_config()
dec = cfg["decoding"]
root = Path(cfg["paths"]["derivatives"]) / "epochs"
set_seed(cfg["seed"])
rng = np.random.default_rng(cfg["seed"])

SETUPS = {
    "auditory": (cfg["contrast"]["standards"]["auditory"], "attend_auditory", "attend_visual"),
    "visual": (cfg["contrast"]["standards"]["visual"], "attend_visual", "attend_auditory"),
}
FEATURES = ["voltage", "binmean"]
subjects, dropped = primary_subjects(cfg)
print(f"primary participants: {len(subjects)}")


def collect(modality):
    standard, att_block, ign_block = SETUPS[modality]
    feats = {k: [] for k in FEATURES}
    y, groups = [], []
    for subject in subjects:
        epochs = mne.read_epochs(root / f"sub-{subject}_desc-clean_epo.fif").pick("eeg")
        meta = epochs.metadata.reset_index(drop=True)
        base = ((meta["event_type"] == standard) & meta["usable"]).to_numpy()
        att = base & (meta["condition"] == att_block).to_numpy()
        ign = base & (meta["condition"] == ign_block).to_numpy()
        idx = np.where(att | ign)[0]
        if att.sum() < 20 or ign.sum() < 20:
            continue
        data = epochs.get_data()[idx]
        for k in FEATURES:
            feats[k].append(make_features(data, epochs.times, epochs.info["sfreq"], k, dec))
        y.append(att[idx].astype(int))
        groups.append(np.array([subject] * len(idx)))
    return ({k: np.concatenate(v) for k, v in feats.items()},
            np.concatenate(y), np.concatenate(groups))


rows = []
for modality in SETUPS:
    feats, y, groups = collect(modality)
    for kind in FEATURES:
        scores = loso_scores(feats[kind], y, groups, dec)
        for subject, score in scores.items():
            rows.append({"subject": subject, "modality": modality,
                         "feature": kind, "balanced_accuracy": round(score, 4)})
    print(f"  {modality}: done")

table = pd.DataFrame(rows)
Path("results/tables").mkdir(parents=True, exist_ok=True)
table.to_csv("results/tables/decoding_h1.csv", index=False)

# Primary score: per participant, average the two modalities
primary = (table.groupby(["feature", "subject"])["balanced_accuracy"].mean().reset_index())
summary = []
for kind in FEATURES:
    vals = primary.loc[primary["feature"] == kind, "balanced_accuracy"].to_numpy()
    boot = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(2000)]
    stat, p = wilcoxon(vals - 0.5)
    summary.append({"feature": kind, "mean_balanced_acc": round(vals.mean(), 4),
                    "ci_low": round(float(np.percentile(boot, 2.5)), 4),
                    "ci_high": round(float(np.percentile(boot, 97.5)), 4),
                    "above_half": int((vals > 0.5).sum()), "n": len(vals),
                    "wilcoxon_p": round(float(p), 5)})
summary = pd.DataFrame(summary)
summary.to_csv("results/tables/decoding_h1_summary.csv", index=False)

print("\nby feature and modality (mean balanced accuracy):")
print(table.groupby(["feature", "modality"])["balanced_accuracy"].mean().round(4).to_string())
print("\nprimary score (averaged over modalities):")
print(summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 5))
for i, kind in enumerate(FEATURES):
    vals = primary.loc[primary["feature"] == kind, "balanced_accuracy"]
    ax.scatter(np.full(len(vals), i) + rng.uniform(-0.08, 0.08, len(vals)), vals,
               alpha=0.6, label=kind)
    ax.hlines(vals.mean(), i - 0.2, i + 0.2, color="black", lw=2)
ax.axhline(0.5, color="grey", ls="--", label="chance")
ax.set_xticks(range(len(FEATURES))); ax.set_xticklabels(FEATURES)
ax.set_ylabel("balanced accuracy (per participant)")
ax.set_title(f"H1 baseline decoding, {len(subjects)} participants")
ax.legend()
fig.tight_layout()
Path("results/figures/decoding").mkdir(parents=True, exist_ok=True)
fig.savefig("results/figures/decoding/h1_baseline.png", dpi=110)
print("\nsaved results/figures/decoding/h1_baseline.png")
