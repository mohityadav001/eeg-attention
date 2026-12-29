"""Subject-identity probe (exploratory).

Decode WHO the participant is (a 42-way classification) from the same per-channel
time-bin features, with whole blocks held out so the test trials are temporally
separate from training. A high score means a strong subject 'fingerprint' in the
signal: that is the between-subject structure the cross-subject task must overcome,
and why a subject-invariant representation would be valuable.
Usage: python scripts/decode_identity_12.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eegattn.config import load_config
from eegattn.evaluation.cohort import primary_subjects
from eegattn.evaluation.decoding import make_features

mne.set_log_level("ERROR")
cfg = load_config()
dec = cfg["decoding"]
root = Path(cfg["paths"]["derivatives"]) / "epochs"
FOCUSED = cfg["contrast"]["train_conditions"]
STANDARDS = cfg["contrast"]["standards"]
K = 4                      # block-held-out folds


def collect():
    subjects, _ = primary_subjects(cfg)
    X, subj, block = [], [], []
    for s in subjects:
        epochs = mne.read_epochs(root / f"sub-{s}_desc-clean_epo.fif").pick("eeg")
        meta = epochs.metadata.reset_index(drop=True)
        keep = (meta["usable"] & meta["event_type"].isin(STANDARDS.values())
                & meta["condition"].isin(FOCUSED)).to_numpy()
        X.append(make_features(epochs.get_data()[keep], epochs.times, epochs.info["sfreq"], "binmean", dec))
        subj.append(np.array([s] * int(keep.sum())))
        bl = (meta.loc[keep, "run"].astype(str) + "_" + meta.loc[keep, "sub_block"].astype(str)
              if "sub_block" in meta.columns else meta.loc[keep, "run"].astype(str))
        block.append((s + ":" + bl.astype(str)).to_numpy())
    return np.concatenate(X), np.concatenate(subj), np.concatenate(block), subjects


def fold_of_block(subj, block):
    """Assign each participant's blocks round-robin to K folds."""
    mapping = {}
    for s in np.unique(subj):
        blocks = pd.unique(block[subj == s])
        for i, b in enumerate(blocks):
            mapping[b] = i % K
    return np.array([mapping[b] for b in block])


X, subj, block, subjects = collect()
chance = 1.0 / len(subjects)
print(f"participants: {len(subjects)} | trials: {len(X)} | chance = {chance:.4f}")

fold = fold_of_block(subj, block)
acc, bal = [], []
for f in range(K):
    test = fold == f
    pipe = Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=1000, C=1.0))])
    pipe.fit(X[~test], subj[~test])
    pred = pipe.predict(X[test])
    acc.append(accuracy_score(subj[test], pred))
    bal.append(balanced_accuracy_score(subj[test], pred))

print(f"\nsubject-identity accuracy: {np.mean(acc):.4f}  (balanced {np.mean(bal):.4f})")
print(f"chance: {chance:.4f}  ->  {np.mean(acc) / chance:.0f}x chance")
pd.DataFrame({"fold": range(K), "accuracy": acc, "balanced": bal}).to_csv(
    "results/tables/subject_identity.csv", index=False)

# Fair comparison: subject identity (42-way) and attention (2-way) have different
# chance levels, so raw accuracies are not directly comparable. Show both the raw
# values (with their own chance lines) and the honest multiples-of-chance view.
identity_acc, attention_acc, attention_chance = float(np.mean(acc)), 0.566, 0.5
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].bar(["subject\nidentity", "attention\n(H1)"], [identity_acc, attention_acc],
            color=["tab:purple", "tab:blue"])
axes[0].hlines(chance, -0.4, 0.4, color="tab:purple", ls="--", lw=1.5,
               label=f"identity chance {chance:.3f}")
axes[0].hlines(attention_chance, 0.6, 1.4, color="tab:blue", ls="--", lw=1.5,
               label=f"attention chance {attention_chance:.2f}")
axes[0].set_ylabel("raw accuracy")
axes[0].set_title("Raw accuracy (different chance levels)"); axes[0].legend(fontsize=8)
mults = [identity_acc / chance, attention_acc / attention_chance]
axes[1].bar(["subject\nidentity", "attention\n(H1)"], mults, color=["tab:purple", "tab:blue"])
axes[1].axhline(1, color="grey", ls="--", label="chance (1x)")
for i, v in enumerate(mults):
    axes[1].text(i, v + 0.2, f"{v:.1f}x", ha="center")
axes[1].set_ylabel("accuracy as multiple of chance")
axes[1].set_title("Relative to chance: identity dominates"); axes[1].legend(fontsize=8)
fig.suptitle("Subject identity is encoded far more strongly than attention (relative to chance)")
fig.tight_layout()
Path("results/figures/decoding").mkdir(parents=True, exist_ok=True)
fig.savefig("results/figures/decoding/subject_identity.png", dpi=110)
print("saved results/figures/decoding/subject_identity.png")