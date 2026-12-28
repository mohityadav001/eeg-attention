"""Step 7.1b: confirmatory permutation test for H1 (per-channel time-bin means).

The statistic is the group-mean, per-participant balanced accuracy of the
leave-one-subject-out baseline, with C fixed (not tuned) so 1000 re-runs are
feasible. The null shuffles the attended/ignored labels WITHIN each participant
and re-runs the whole LOSO; a real cross-subject signal cannot survive that.

p = (1 + number of permutations reaching the observed score) / (1 + N).

Usage:
  python scripts/decode_perm_07b.py --n-perm 1000            # uses all CPU cores
  python scripts/decode_perm_07b.py --n-perm 1000 --jobs 8   # cap the cores
"""
import os                                   # cap BLAS threads BEFORE numpy, so joblib owns the cores
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")   # inherited by parallel workers

import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)   # sklearn C->alpha rename; harmless here

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eegattn.config import load_config
from eegattn.evaluation.cohort import primary_subjects
from eegattn.evaluation.decoding import make_features

mne.set_log_level("ERROR")


def collect(cfg, feature="binmean"):
    dec = cfg["decoding"]
    root = Path(cfg["paths"]["derivatives"]) / "epochs"
    setups = {
        "auditory": (cfg["contrast"]["standards"]["auditory"], "attend_auditory", "attend_visual"),
        "visual": (cfg["contrast"]["standards"]["visual"], "attend_visual", "attend_auditory"),
    }
    subjects, _ = primary_subjects(cfg)
    data = {}
    for modality, (standard, att_block, ign_block) in setups.items():
        X, y, g = [], [], []
        for subject in subjects:
            epochs = mne.read_epochs(root / f"sub-{subject}_desc-clean_epo.fif").pick("eeg")
            meta = epochs.metadata.reset_index(drop=True)
            base = ((meta["event_type"] == standard) & meta["usable"]).to_numpy()
            att = base & (meta["condition"] == att_block).to_numpy()
            ign = base & (meta["condition"] == ign_block).to_numpy()
            idx = np.where(att | ign)[0]
            if att.sum() < 20 or ign.sum() < 20:
                continue
            X.append(make_features(epochs.get_data()[idx], epochs.times,
                                   epochs.info["sfreq"], feature, dec))
            y.append(att[idx].astype(int))
            g.append(np.array([subject] * len(idx)))
        data[modality] = (np.concatenate(X), np.concatenate(y), np.concatenate(g))
    return subjects, data


def group_mean(data, labels, C):
    """Per-subject balanced accuracy, averaged over modalities, then over subjects."""
    per_subject = {}
    for modality, (X, _, g) in data.items():
        y = labels[modality]
        for train, test in LeaveOneGroupOut().split(X, y, g):
            pipe = Pipeline([("scale", StandardScaler()),
                             ("lr", LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=200, tol=1e-3))])
            pipe.fit(X[train], y[train])
            ba = balanced_accuracy_score(y[test], pipe.predict(X[test]))
            per_subject.setdefault(g[test][0], []).append(ba)
    return float(np.mean([np.mean(v) for v in per_subject.values()]))


def permute(data, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for modality, (_, y, g) in data.items():
        yp = y.copy()
        for s in np.unique(g):
            where = np.where(g == s)[0]
            yp[where] = rng.permutation(yp[where])
        out[modality] = yp
    return out


def one_permutation(p, data, C, base_seed):
    # Cap BLAS threads INSIDE the worker at runtime: guaranteed single-threaded math
    # per worker, so 8 workers use 8 cores instead of 8x8 competing threads.
    with threadpool_limits(limits=1):
        return group_mean(data, permute(data, base_seed + 1 + p), C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--jobs", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2)))
    args = ap.parse_args()
    feature = "binmean"

    cfg = load_config()
    C = cfg["decoding"].get("perm_fixed_c", 0.1)   # feasibility shortcut; no config edit needed
    seed = cfg["seed"]
    subjects, data = collect(cfg, feature)
    print(f"participants: {len(subjects)} | feature: {feature} | "
          f"permutations: {args.n_perm} | jobs: {args.jobs} | fixed C: {C}", flush=True)

    observed = group_mean(data, {m: data[m][1] for m in data}, C)
    print(f"observed group-mean balanced accuracy (fixed C): {observed:.4f}", flush=True)

    # inner_max_num_threads=1 stops each worker's BLAS from spawning extra threads
    # and oversubscribing the cores (the cause of the earlier slowdown)
    with parallel_backend("loky", inner_max_num_threads=1):
        null = Parallel(n_jobs=args.jobs, verbose=10)(
            delayed(one_permutation)(p, data, C, seed) for p in range(args.n_perm))
    null = np.array(null)
    p_value = (1 + int((null >= observed).sum())) / (1 + args.n_perm)

    tables = Path("results/tables")
    tables.mkdir(parents=True, exist_ok=True)
    np.savez(tables / f"decoding_h1_perm_{feature}.npz",
             observed=observed, null=null, p_value=p_value)
    pd.DataFrame({"null": null}).to_csv(tables / f"decoding_h1_perm_{feature}.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(null, bins=40, color="tab:grey", alpha=0.8)
    ax.axvline(observed, color="red", lw=2, label=f"observed {observed:.3f}")
    ax.axvline(0.5, color="black", ls="--", lw=1, label="chance")
    ax.set(title=f"H1 permutation null, {feature} (p = {p_value:.4f})",
           xlabel="group-mean balanced accuracy", ylabel="permutations")
    ax.legend()
    figures = Path("results/figures/decoding")
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / f"h1_perm_{feature}.png", dpi=110)

    print(f"null mean {null.mean():.4f} (sd {null.std():.4f}) | max {null.max():.4f}")
    print(f"p-value: {p_value:.4f}")
    print(f"saved {tables / f'decoding_h1_perm_{feature}.npz'} and the histogram")


if __name__ == "__main__":
    main()
