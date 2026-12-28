"""Step 7.3a: EEGNet deep baseline, attended vs ignored, leave-one-subject-out.

One model per LOSO fold is trained on the pooled attended-vs-ignored task (both
modalities) from the training participants, with a few training participants held
out to decide when to stop. It is evaluated per modality on the held-out participant,
averaged over modalities, and the whole thing is repeated over several seeds.
Usage:
  python scripts/decode_eegnet_09.py                       # full run (GPU recommended)
  python scripts/decode_eegnet_09.py --seeds 1 --max-epochs 3 --limit-subjects 6   # quick test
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
from eegattn.models.eegnet import EEGNet
from eegattn.models.training import as_tensor, channel_stats, predict, train_model

mne.set_log_level("ERROR")
cfg = load_config()
net = cfg["eegnet"]
root = Path(cfg["paths"]["derivatives"]) / "epochs"
FOCUSED = cfg["contrast"]["train_conditions"]
STANDARDS = cfg["contrast"]["standards"]      # {auditory: low_tone, visual: dark_bar}


def load_subject(subject):
    epochs = mne.read_epochs(root / f"sub-{subject}_desc-clean_epo.fif").pick("eeg")
    meta = epochs.metadata.reset_index(drop=True)
    keep = (meta["usable"] & meta["event_type"].isin(STANDARDS.values())
            & meta["condition"].isin(FOCUSED)).to_numpy()
    X = epochs.get_data()[keep][:, np.newaxis, :, :]           # trials x 1 x channels x samples
    y = (meta.loc[keep, "attention_status"] == "attended").to_numpy().astype(int)
    modality = np.where(meta.loc[keep, "event_type"].to_numpy() == STANDARDS["auditory"],
                        "auditory", "visual")
    return X.astype(np.float32), y, modality


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(net["seeds"]))
    ap.add_argument("--max-epochs", type=int, default=net["max_epochs"])
    ap.add_argument("--limit-subjects", type=int, default=0)      # for quick tests
    args = ap.parse_args()
    settings = dict(net, max_epochs=args.max_epochs)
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
            n_val = min(settings["val_subjects"], max(1, len(others) - 1))
            val_s = list(rng.choice(others, n_val, replace=False))
            train_s = [s for s in others if s not in val_s]

            Xtr = np.concatenate([data[s][0] for s in train_s])
            ytr = np.concatenate([data[s][1] for s in train_s])
            Xval = np.concatenate([data[s][0] for s in val_s])
            yval = np.concatenate([data[s][1] for s in val_s])
            mean, std = channel_stats(Xtr)

            model = EEGNet(Xtr.shape[2], Xtr.shape[3], F1=net["F1"], D=net["D"], F2=net["F2"],
                           kernel_length=net["kernel_length"], dropout=net["dropout"])
            model, _ = train_model(model, as_tensor(Xtr, mean, std), ytr,
                                   as_tensor(Xval, mean, std), yval, settings, device, seed)

            Xte, yte, mod = data[test_s]
            pred = predict(model, as_tensor(Xte, mean, std), device)
            for modality in ("auditory", "visual"):
                m = mod == modality
                if m.sum() >= 10 and len(np.unique(yte[m])) == 2:
                    rows.append({"seed": seed, "subject": test_s, "modality": modality,
                                 "balanced_accuracy": round(balanced_accuracy_score(yte[m], pred[m]), 4)})
        print(f"  seed {seed}: done", flush=True)

    table = pd.DataFrame(rows)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    table.to_csv("results/tables/decoding_h3_eegnet.csv", index=False)
    # average seeds, then modalities, per participant
    per = table.groupby(["subject", "modality"])["balanced_accuracy"].mean().reset_index()
    primary = per.groupby("subject")["balanced_accuracy"].mean()
    print("\nEEGNet baseline (averaged over seeds and modalities):")
    print(f"  participants: {len(primary)}")
    print(f"  mean balanced accuracy: {primary.mean():.4f}")
    print(f"  above chance: {(primary > 0.5).sum()}/{len(primary)}")
    print(table.groupby("modality")["balanced_accuracy"].mean().round(4).to_string())

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(np.zeros(len(primary)) + rng.uniform(-0.08, 0.08, len(primary)), primary, alpha=0.6)
    ax.hlines(primary.mean(), -0.2, 0.2, color="black", lw=2, label="mean")
    ax.axhline(0.5, color="grey", ls="--", label="chance")
    ax.set_xticks([]); ax.set_ylabel("balanced accuracy (per participant)")
    ax.set_title(f"EEGNet baseline, {len(primary)} participants")
    ax.legend(); fig.tight_layout()
    Path("results/figures/decoding").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figures/decoding/h3_eegnet_baseline.png", dpi=110)
    print("saved results/figures/decoding/h3_eegnet_baseline.png")


if __name__ == "__main__":
    main()
