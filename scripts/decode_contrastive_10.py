"""Step 7.3b: supervised-contrastive EEGNet vs the cross-entropy baseline (H3).

Same encoder and the same leave-one-subject-out folds as 7.3a, but the encoder is
trained with a supervised contrastive loss, then a linear classifier is fit on its
frozen embeddings. Compared per participant with the 7.3a baseline by a paired
sign-flip test; the gain must clear the frozen 0.02 bar to count as useful.
Usage:
  python scripts/decode_contrastive_10.py
  python scripts/decode_contrastive_10.py --seeds 1 --contrastive-epochs 2 --limit-subjects 6
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from eegattn.config import load_config
from eegattn.evaluation.cohort import primary_subjects
from eegattn.models.contrastive import linear_eval, train_contrastive
from eegattn.models.eegnet import EEGNet
from eegattn.models.training import as_tensor, channel_stats

mne.set_log_level("ERROR")
cfg = load_config()
net, con = cfg["eegnet"], cfg["contrastive"]
root = Path(cfg["paths"]["derivatives"]) / "epochs"
FOCUSED = cfg["contrast"]["train_conditions"]
STANDARDS = cfg["contrast"]["standards"]


def load_subject(subject):
    epochs = mne.read_epochs(root / f"sub-{subject}_desc-clean_epo.fif").pick("eeg")
    meta = epochs.metadata.reset_index(drop=True)
    keep = (meta["usable"] & meta["event_type"].isin(STANDARDS.values())
            & meta["condition"].isin(FOCUSED)).to_numpy()
    X = epochs.get_data()[keep][:, np.newaxis, :, :].astype(np.float32)
    y = (meta.loc[keep, "attention_status"] == "attended").to_numpy().astype(int)
    modality = np.where(meta.loc[keep, "event_type"].to_numpy() == STANDARDS["auditory"],
                        "auditory", "visual")
    return X, y, modality


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(net["seeds"]))
    ap.add_argument("--contrastive-epochs", type=int, default=con["contrastive_epochs"])
    ap.add_argument("--limit-subjects", type=int, default=0)
    args = ap.parse_args()
    settings = {**net, **con}
    settings["contrastive_epochs"] = args.contrastive_epochs
    seeds = net["seeds"][:args.seeds]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    subjects, _ = primary_subjects(cfg)
    if args.limit_subjects:
        subjects = subjects[:args.limit_subjects]
    data = {s: load_subject(s) for s in subjects}
    print(f"participants: {len(subjects)} | device: {device} | seeds: {seeds}", flush=True)

    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for seed in seeds:
        for test_s in subjects:
            others = [s for s in subjects if s != test_s]
            n_val = min(net["val_subjects"], max(1, len(others) - 1))
            val_s = list(rng.choice(others, n_val, replace=False))     # same split draw as 7.3a
            train_s = [s for s in others if s not in val_s]

            Xtr = np.concatenate([data[s][0] for s in train_s])
            ytr = np.concatenate([data[s][1] for s in train_s])
            mean, std = channel_stats(Xtr)
            encoder = EEGNet(Xtr.shape[2], Xtr.shape[3], F1=net["F1"], D=net["D"], F2=net["F2"],
                             kernel_length=net["kernel_length"], dropout=net["dropout"])
            encoder = train_contrastive(encoder, as_tensor(Xtr, mean, std), ytr, settings, device, seed)

            Xte, yte, mod = data[test_s]
            pred = linear_eval(encoder, as_tensor(Xtr, mean, std), ytr, as_tensor(Xte, mean, std), device)
            for modality in ("auditory", "visual"):
                m = mod == modality
                if m.sum() >= 10 and len(np.unique(yte[m])) == 2:
                    rows.append({"seed": seed, "subject": test_s, "modality": modality,
                                 "balanced_accuracy": round(balanced_accuracy_score(yte[m], pred[m]), 4)})
        print(f"  seed {seed}: done", flush=True)

    table = pd.DataFrame(rows)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    table.to_csv("results/tables/decoding_h3_contrastive.csv", index=False)
    contrastive = table.groupby(["subject", "modality"])["balanced_accuracy"].mean() \
        .groupby("subject").mean()

    print("\nContrastive EEGNet (averaged over seeds and modalities):")
    print(f"  mean balanced accuracy: {contrastive.mean():.4f}  ({(contrastive > 0.5).sum()}/{len(contrastive)} above chance)")
    print(table.groupby("modality")["balanced_accuracy"].mean().round(4).to_string())

    base_path = Path("results/tables/decoding_h3_eegnet.csv")
    if base_path.exists():
        base = pd.read_csv(base_path, dtype={"subject": str})
        baseline = base.groupby(["subject", "modality"])["balanced_accuracy"].mean() \
            .groupby("subject").mean()
        both = pd.concat([contrastive.rename("contrastive"), baseline.rename("baseline")],
                         axis=1).dropna()
        diff = (both["contrastive"] - both["baseline"]).to_numpy()
        obs = float(diff.mean())
        flips = rng.choice([-1, 1], size=(10000, len(diff)))
        null = (flips * np.abs(diff)).mean(axis=1)
        p = (1 + int((np.abs(null) >= abs(obs)).sum())) / (1 + 10000)
        print(f"\nH3 comparison on {len(both)} participants:")
        print(f"  baseline    mean: {both['baseline'].mean():.4f}")
        print(f"  contrastive mean: {both['contrastive'].mean():.4f}")
        print(f"  mean gain (contrastive - baseline): {obs:+.4f}  (paired sign-flip p = {p:.4f})")
        print(f"  clears the 0.02 useful-gain bar: {obs >= con['min_useful_gain']}")

        fig, ax = plt.subplots(figsize=(7, 6))
        for _, r in both.iterrows():
            ax.plot([0, 1], [r["baseline"], r["contrastive"]], color="grey", alpha=0.4, marker="o")
        ax.plot([0, 1], [both["baseline"].mean(), both["contrastive"].mean()], color="red", lw=3,
                marker="o", label="mean")
        ax.axhline(0.5, color="black", ls="--", lw=1, label="chance")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["baseline", "contrastive"])
        ax.set_ylabel("balanced accuracy (per participant)")
        ax.set_title(f"H3: contrastive vs baseline (gain {obs:+.3f}, p = {p:.4f})")
        ax.legend(); fig.tight_layout()
        Path("results/figures/decoding").mkdir(parents=True, exist_ok=True)
        fig.savefig("results/figures/decoding/h3_contrastive_vs_baseline.png", dpi=110)
        print("saved results/figures/decoding/h3_contrastive_vs_baseline.png")
    else:
        print("\n(no 7.3a baseline csv found; run decode_eegnet_09.py first for the comparison)")


if __name__ == "__main__":
    main()
