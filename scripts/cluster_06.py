"""Step 6.2: where and when is the attention effect reliable? Exploratory.

A spatio-temporal cluster permutation test on the per-participant difference
(attended - ignored), testing it against zero across the primary participants.
It corrects for testing many channels and time points together. It does NOT
inform the frozen decoding plan: no channel, window or feature is chosen from it.
Usage: python scripts/cluster_06.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.stats import spatio_temporal_cluster_1samp_test

from eegattn.config import load_config
from eegattn.evaluation.cohort import primary_subjects


def contiguous(flags, times):
    """Return (start, stop) time spans where a boolean array is True."""
    spans, start = [], None
    for k, on in enumerate(flags):
        if on and start is None:
            start = times[k]
        if not on and start is not None:
            spans.append((start, times[k])); start = None
    if start is not None:
        spans.append((start, times[-1]))
    return spans

mne.set_log_level("ERROR")
cfg = load_config()
root = Path(cfg["paths"]["derivatives"]) / "epochs"
figures = Path("results/figures/erp")
figures.mkdir(parents=True, exist_ok=True)
ALPHA = cfg["statistics"]["alpha"]
N_PERM = cfg["statistics"]["permutations"]

SETUPS = {
    "auditory": (cfg["contrast"]["standards"]["auditory"], "attend_auditory", "attend_visual", "Cz"),
    "visual": (cfg["contrast"]["standards"]["visual"], "attend_visual", "attend_auditory", "Pz"),
}
subjects, dropped = primary_subjects(cfg)
print(f"primary participants: {len(subjects)}")


def differences(standard, att_block, ign_block):
    diffs, info = [], None
    for subject in subjects:
        epochs = mne.read_epochs(root / f"sub-{subject}_desc-clean_epo.fif").pick("eeg")
        meta = epochs.metadata.reset_index(drop=True)
        base = ((meta["event_type"] == standard) & meta["usable"]).to_numpy()
        a = np.where(base & (meta["condition"] == att_block).to_numpy())[0]
        i = np.where(base & (meta["condition"] == ign_block).to_numpy())[0]
        if len(a) < 20 or len(i) < 20:
            continue
        diff = epochs[a].average().data - epochs[i].average().data   # channels x times
        diffs.append(diff)
        info = epochs.info
    return np.array(diffs), info, epochs.times


rows = []
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for row, (modality, (standard, att_block, ign_block, channel)) in enumerate(SETUPS.items()):
    data, info, times = differences(standard, att_block, ign_block)
    adjacency, names = mne.channels.find_ch_adjacency(info, "eeg")
    X = data.transpose(0, 2, 1)                   # observations x times x channels
    t_obs, clusters, pvals, _ = spatio_temporal_cluster_1samp_test(
        X, threshold=None, n_permutations=N_PERM, tail=0, adjacency=adjacency,
        seed=cfg["seed"], n_jobs=1, out_type="mask", verbose=False)
    sig = [c for c, p in zip(clusters, pvals) if p < ALPHA]
    mask = np.any(sig, axis=0) if sig else np.zeros_like(t_obs, dtype=bool)

    for c, p in zip(clusters, pvals):
        if p < ALPHA:
            where = np.where(c.any(axis=1))[0]
            chans = np.where(c.any(axis=0))[0]
            per_channel = np.where(c, np.abs(t_obs), 0).max(axis=0)   # max |t| per channel in cluster
            rows.append({"modality": modality, "p": round(float(p), 4),
                         "start_ms": round(times[where[0]] * 1000),
                         "end_ms": round(times[where[-1]] * 1000),
                         "n_channels": int(len(chans)),
                         "peak_channel": names[int(per_channel.argmax())]})

    ch = names.index(channel)
    ax = axes[row, 0]
    ax.axhline(0, color="grey", lw=0.5); ax.axvline(0, color="grey", lw=0.5)
    ax.plot(times, data.mean(0)[ch] * 1e6, color="black", label="attended - ignored")
    for start, stop in contiguous(mask[:, ch], times):
        ax.axvspan(start, stop, color="tab:red", alpha=0.2)
    ax.set(title=f"{modality} ({standard}) at {channel}", xlabel="time (s)", ylabel="uV")
    ax.legend(fontsize=8)

    ax = axes[row, 1]
    if sig:
        tmap = np.where(mask, t_obs, 0).mean(axis=0)          # mean t over time, in-cluster only
        mne.viz.plot_topomap(tmap, info, axes=ax, show=False)
        ax.set_title(f"{modality}: mean t in cluster")
    else:
        ax.axis("off"); ax.set_title(f"{modality}: no cluster at p<{ALPHA}")

fig.tight_layout()
fig.savefig(figures / "cluster_attention.png", dpi=110)
table = pd.DataFrame(rows)
table.to_csv("results/tables/cluster_results.csv", index=False)
print(table.to_string(index=False) if len(table) else "no significant clusters")
print("saved", figures / "cluster_attention.png")
