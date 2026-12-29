"""Step 7.4: EOG-only control for H1.

Same leave-one-subject-out baseline as 7.1 (per-channel time-bin means, logistic
regression), but the features come ONLY from the two eye channels. If attention
decodes about as well from the eyes as from the scalp, the headline could be driven
by residual eye activity; if it is near chance, H1 is a cortical effect.
Usage: python scripts/decode_eog_11.py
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

mne.set_log_level("ERROR")
cfg = load_config()
dec = cfg["decoding"]
root = Path(cfg["paths"]["derivatives"]) / "epochs"
rng = np.random.default_rng(cfg["seed"])
SCALP_REFERENCE = 0.566        # the H1 scalp binmean result, for context

SETUPS = {
    "auditory": (cfg["contrast"]["standards"]["auditory"], "attend_auditory", "attend_visual"),
    "visual": (cfg["contrast"]["standards"]["visual"], "attend_visual", "attend_auditory"),
}
subjects, _ = primary_subjects(cfg)
print(f"primary participants: {len(subjects)}")


def collect(modality):
    standard, att_block, ign_block = SETUPS[modality]
    X, y, g = [], [], []
    for subject in subjects:
        epochs = mne.read_epochs(root / f"sub-{subject}_desc-clean_epo.fif")
        eog = epochs.copy().pick("eog")
        if len(eog.ch_names) == 0:
            raise SystemExit("no EOG channels in the epochs; cannot run the EOG control")
        meta = epochs.metadata.reset_index(drop=True)
        base = ((meta["event_type"] == standard) & meta["usable"]).to_numpy()
        att = base & (meta["condition"] == att_block).to_numpy()
        ign = base & (meta["condition"] == ign_block).to_numpy()
        idx = np.where(att | ign)[0]
        if att.sum() < 20 or ign.sum() < 20:
            continue
        X.append(make_features(eog.get_data()[idx], eog.times, eog.info["sfreq"], "binmean", dec))
        y.append(att[idx].astype(int))
        g.append(np.array([subject] * len(idx)))
    return np.concatenate(X), np.concatenate(y), np.concatenate(g)


rows = []
for modality in SETUPS:
    X, y, g = collect(modality)
    for subject, score in loso_scores(X, y, g, dec).items():
        rows.append({"subject": subject, "modality": modality, "balanced_accuracy": round(score, 4)})
    print(f"  {modality}: done")

table = pd.DataFrame(rows)
Path("results/tables").mkdir(parents=True, exist_ok=True)
table.to_csv("results/tables/decoding_eog_control.csv", index=False)
primary = table.groupby("subject")["balanced_accuracy"].mean()
boot = [rng.choice(primary.to_numpy(), len(primary), replace=True).mean() for _ in range(2000)]
stat, p = wilcoxon(primary.to_numpy() - 0.5)

print("\nEOG-only control (per participant, averaged over modalities):")
print(f"  mean balanced accuracy: {primary.mean():.4f}  (95% CI {np.percentile(boot,2.5):.4f}-{np.percentile(boot,97.5):.4f})")
print(f"  above chance: {(primary > 0.5).sum()}/{len(primary)} | signed-rank p = {p:.4f}")
print(f"  scalp baseline for comparison: {SCALP_REFERENCE}")
print(table.groupby("modality")["balanced_accuracy"].mean().round(4).to_string())

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(np.zeros(len(primary)) + rng.uniform(-0.08, 0.08, len(primary)), primary, alpha=0.6,
           label="EOG-only, per participant")
ax.hlines(primary.mean(), -0.2, 0.2, color="black", lw=2, label=f"EOG mean {primary.mean():.3f}")
ax.axhline(0.5, color="grey", ls="--", label="chance")
ax.axhline(SCALP_REFERENCE, color="tab:green", ls=":", label=f"scalp baseline {SCALP_REFERENCE}")
ax.set_xticks([]); ax.set_ylabel("balanced accuracy")
ax.set_title("EOG-only control vs scalp decoding")
ax.legend(fontsize=8); fig.tight_layout()
Path("results/figures/decoding").mkdir(parents=True, exist_ok=True)
fig.savefig("results/figures/decoding/eog_control.png", dpi=110)
print("saved results/figures/decoding/eog_control.png")
