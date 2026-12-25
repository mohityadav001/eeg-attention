"""Step 6.1: grand-average attended vs ignored ERP, same stimulus. Exploratory.

For each standard, attended and ignored epochs differ only in whether that
modality was the focus, so the difference isolates attention, not the stimulus.
Usage: python scripts/erp_04.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from eegattn.config import load_config
from eegattn.evaluation.cohort import primary_subjects

mne.set_log_level("ERROR")
cfg = load_config()
root = __import__("pathlib").Path(cfg["paths"]["derivatives"]) / "epochs"
figures = __import__("pathlib").Path("results/figures/erp")
figures.mkdir(parents=True, exist_ok=True)

# modality -> (standard, attended block, ignored block, a channel to plot)
SETUPS = {
    "auditory": (cfg["contrast"]["standards"]["auditory"], "attend_auditory", "attend_visual", "Cz"),
    "visual": (cfg["contrast"]["standards"]["visual"], "attend_visual", "attend_auditory", "Pz"),
}
subjects, dropped = primary_subjects(cfg)
print(f"primary participants: {len(subjects)} | excluded: {len(dropped)}")

counts = []
grand = {}
for modality, (standard, att_block, ign_block, _) in SETUPS.items():
    attended, ignored = [], []
    for subject in subjects:
        epochs = mne.read_epochs(root / f"sub-{subject}_desc-clean_epo.fif")
        meta = epochs.metadata.reset_index(drop=True)
        base = ((meta["event_type"] == standard) & meta["usable"]).to_numpy()
        a = np.where(base & (meta["condition"] == att_block).to_numpy())[0]
        i = np.where(base & (meta["condition"] == ign_block).to_numpy())[0]
        if len(a) < 20 or len(i) < 20:
            continue
        attended.append(epochs[a].average())
        ignored.append(epochs[i].average())
        counts.append({"subject": subject, "modality": modality,
                       "n_attended": len(a), "n_ignored": len(i)})
    grand[modality] = (attended, ignored)

count_table = pd.DataFrame(counts)
count_table.to_csv("results/tables/erp_counts.csv", index=False)
print(count_table.groupby("modality")[["n_attended", "n_ignored"]].median().round().astype(int))

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for row, (modality, (standard, _, _, channel)) in enumerate(SETUPS.items()):
    attended, ignored = grand[modality]
    ga_att = mne.grand_average(attended)
    ga_ign = mne.grand_average(ignored)
    diff = mne.combine_evoked([ga_att, ga_ign], weights=[1, -1])
    times = ga_att.times
    ch = ga_att.ch_names.index(channel)

    ax = axes[row, 0]
    ax.axhline(0, color="grey", lw=0.5); ax.axvline(0, color="grey", lw=0.5)
    ax.plot(times, ga_att.data[ch] * 1e6, label="attended")
    ax.plot(times, ga_ign.data[ch] * 1e6, label="ignored")
    ax.plot(times, diff.data[ch] * 1e6, color="black", lw=1.5, label="difference")
    ax.set(title=f"{modality} standard ({standard}) at {channel}, n={len(attended)}",
           xlabel="time (s)", ylabel="uV")
    ax.legend(fontsize=8)

    # difference topography where the difference is largest
    peak = np.abs(diff.data[mne.pick_types(diff.info, eeg=True)][:, times > 0]).mean(0).argmax()
    t = times[times > 0][peak]
    diff.plot_topomap(times=t, axes=axes[row, 1], show=False, colorbar=False)
    axes[row, 1].set_title(f"{modality}: attended - ignored at {t*1000:.0f} ms")

fig.tight_layout()
fig.savefig(figures / "grand_average_attention.png", dpi=110)
print("saved", figures / "grand_average_attention.png")
