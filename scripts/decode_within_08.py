"""Step 7.2: H2, is decoding within one person easier than across people?

Within-subject: train on a person's own blocks, test on a held-out block of theirs
(whole blocks held out, so adjacent correlated trials don't leak). Cross-subject: for
the SAME held-out trials, train on OTHER people's data subsampled to the same number of
training trials. So within vs cross differ only in WHOSE data trained the model, at
matched size, tested on identical trials. Paired sign-flip test across participants.
Usage: python scripts/decode_within_08.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eegattn.config import load_config
from eegattn.evaluation.cohort import primary_subjects
from eegattn.evaluation.decoding import make_features
from eegattn.seeds import set_seed

mne.set_log_level("ERROR")
cfg = load_config()
dec = cfg["decoding"]
C = dec.get("perm_fixed_c", 0.1)
root = Path(cfg["paths"]["derivatives"]) / "epochs"
set_seed(cfg["seed"])
rng = np.random.default_rng(cfg["seed"])

SETUPS = {
    "auditory": (cfg["contrast"]["standards"]["auditory"], "attend_auditory", "attend_visual"),
    "visual": (cfg["contrast"]["standards"]["visual"], "attend_visual", "attend_auditory"),
}
subjects, _ = primary_subjects(cfg)
print(f"primary participants: {len(subjects)}")


def pipe():
    return Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(C=C, class_weight="balanced",
                                               solver="lbfgs", max_iter=200, tol=1e-3))])


def assign_blocks(meta):
    """One id per experimental block. Use the dataset's own block column when present
    (run + sub_block); otherwise fall back to contiguous same-condition segments."""
    if "sub_block" in meta.columns:
        return (meta["run"].astype(str) + "_" + meta["sub_block"].astype(str)).to_numpy()
    order = meta.sort_values("onset")
    change = (order["condition"] != order["condition"].shift()) | \
             (order["run"].astype(str) != order["run"].astype(str).shift())
    return change.cumsum().reindex(meta.index).to_numpy()


def collect(modality):
    standard, att_block, ign_block = SETUPS[modality]
    per_subject = {}
    for subject in subjects:
        epochs = mne.read_epochs(root / f"sub-{subject}_desc-clean_epo.fif").pick("eeg")
        meta = epochs.metadata.reset_index(drop=True)
        base = ((meta["event_type"] == standard) & meta["usable"]).to_numpy()
        att = base & (meta["condition"] == att_block).to_numpy()
        ign = base & (meta["condition"] == ign_block).to_numpy()
        keep = np.where(att | ign)[0]
        if att.sum() < 20 or ign.sum() < 20:
            continue
        X = make_features(epochs.get_data()[keep], epochs.times, epochs.info["sfreq"], "binmean", dec)
        y = att[keep].astype(int)
        blocks = assign_blocks(meta)[keep]
        # a block belongs to one class here; pair attended-blocks with ignored-blocks for folds
        per_subject[subject] = (X, y, blocks)
    return per_subject


def block_folds(y, blocks):
    """Pair attended blocks with ignored blocks so every test fold has both classes."""
    att_blocks = [b for b in np.unique(blocks) if y[blocks == b][0] == 1]
    ign_blocks = [b for b in np.unique(blocks) if y[blocks == b][0] == 0]
    k = min(len(att_blocks), len(ign_blocks))
    return [(att_blocks[i], ign_blocks[i]) for i in range(k)] if k >= 2 else []


def score_subject(subject, per_subject):
    X, y, blocks = per_subject[subject]
    folds = block_folds(y, blocks)
    if not folds:
        return None
    pool_X = np.concatenate([per_subject[o][0] for o in per_subject if o != subject])
    pool_y = np.concatenate([per_subject[o][1] for o in per_subject if o != subject])
    truth, within_pred, cross_pred = [], [], []
    for a_block, i_block in folds:
        test = np.isin(blocks, [a_block, i_block])
        train = ~test
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            continue
        n = int(train.sum())
        within = pipe().fit(X[train], y[train]).predict(X[test])
        take = rng.choice(len(pool_y), size=min(n, len(pool_y)), replace=False)
        cross = pipe().fit(pool_X[take], pool_y[take]).predict(X[test])
        truth.append(y[test]); within_pred.append(within); cross_pred.append(cross)
    if not truth:
        return None
    truth = np.concatenate(truth)
    return (balanced_accuracy_score(truth, np.concatenate(within_pred)),
            balanced_accuracy_score(truth, np.concatenate(cross_pred)))


rows = []
for modality in SETUPS:
    data = collect(modality)
    for subject in data:
        result = score_subject(subject, data)
        if result:
            rows.append({"subject": subject, "modality": modality,
                         "within": round(result[0], 4), "cross": round(result[1], 4)})
    print(f"  {modality}: done")

table = pd.DataFrame(rows)
Path("results/tables").mkdir(parents=True, exist_ok=True)
table.to_csv("results/tables/decoding_h2.csv", index=False)

# per participant, average the two modalities
paired = table.groupby("subject")[["within", "cross"]].mean()
diffs = (paired["within"] - paired["cross"]).to_numpy()
obs = float(diffs.mean())
flips = rng.choice([-1, 1], size=(10000, len(diffs)))
null = (flips * np.abs(diffs)).mean(axis=1)
p = (1 + int((np.abs(null) >= abs(obs)).sum())) / (1 + 10000)

print(f"\nparticipants with a within-subject score: {len(paired)}")
print(f"within-subject mean : {paired['within'].mean():.4f}")
print(f"cross-subject  mean : {paired['cross'].mean():.4f}")
print(f"mean difference (within - cross): {obs:+.4f}  (paired sign-flip p = {p:.4f})")

fig, ax = plt.subplots(figsize=(7, 6))
for _, r in paired.iterrows():
    ax.plot([0, 1], [r["cross"], r["within"]], color="grey", alpha=0.4, marker="o")
ax.plot([0, 1], [paired["cross"].mean(), paired["within"].mean()], color="red", lw=3, marker="o",
        label="mean")
ax.axhline(0.5, color="black", ls="--", lw=1, label="chance")
ax.set_xticks([0, 1]); ax.set_xticklabels(["cross-subject", "within-subject"])
ax.set_ylabel("balanced accuracy (per participant)")
ax.set_title(f"H2: within vs cross, matched training size (p = {p:.4f})")
ax.legend()
fig.tight_layout()
Path("results/figures/decoding").mkdir(parents=True, exist_ok=True)
fig.savefig("results/figures/decoding/h2_within_vs_cross.png", dpi=110)
print("saved results/figures/decoding/h2_within_vs_cross.png")
