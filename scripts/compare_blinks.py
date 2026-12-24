"""Compare three ways of choosing blink components. Saves no EEG.

Usage: python scripts/compare_blinks.py 001 003 004
A: |r| with the recorded eye channels (current rule)
B: |r| with front-minus-eye channels (cancels what the two share)
C: ICLabel, a trained classifier (ICA refitted on average-referenced data)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne_icalabel import label_components
from scipy.signal import find_peaks

from eegattn.config import load_config
from eegattn.preprocessing.channels import task_mask
from eegattn.preprocessing.ica import pick_eye_components

mne.set_log_level("ERROR")
cfg = load_config()
settings = cfg["ica"]
window_s = cfg["additions_2026_12_23"]["task_window_s"]
root = Path(cfg["paths"]["derivatives"]) / "preproc"
figures = Path("results/figures/blink_comparison")
figures.mkdir(parents=True, exist_ok=True)


def bipolar_choice(ica, hp, mask):
    """Method B: same ICA as A, but compare with (front channel - eye channel)."""
    sfreq = hp.info["sfreq"]
    signals = []
    for eye, fronts in (("LEye", ["Fp1", "Fpz", "Fp2"]), ("REye", ["Fp2", "Fpz", "Fp1"])):
        front = next(c for c in fronts if c in ica.ch_names)
        signals.append(hp.get_data(picks=[front])[0] - hp.get_data(picks=[eye])[0])
    band = settings["eye_band_hz"]
    sources = mne.filter.filter_data(ica.get_sources(hp).get_data(), sfreq, *band)[:, mask]
    signals = mne.filter.filter_data(np.array(signals), sfreq, *band)[:, mask]
    r = np.abs(np.corrcoef(sources, signals)[: len(sources), len(sources):])
    peaks = [ica.ch_names[i] for i in np.abs(ica.get_components()).argmax(axis=0)]
    return pick_eye_components(r.max(axis=1), peaks, settings["eye_r_min"],
                               settings["front_channels"])[0]


def recorded_eye_choice(ica, hp, mask):
    """Method A: compare components with the eye channels as recorded."""
    sfreq, band = hp.info["sfreq"], settings["eye_band_hz"]
    sources = mne.filter.filter_data(ica.get_sources(hp).get_data(), sfreq, *band)[:, mask]
    eyes = mne.filter.filter_data(hp.get_data(picks=settings["eye_channels"]), sfreq, *band)[:, mask]
    r = np.abs(np.corrcoef(sources, eyes)[: len(sources), len(sources):])
    peaks = [ica.ch_names[i] for i in np.abs(ica.get_components()).argmax(axis=0)]
    return pick_eye_components(r.max(axis=1), peaks, settings["eye_r_min"],
                               settings["front_channels"])[0]


def iclabel_method(hp_avg, mask):
    """Method C: refit on average-referenced task data, keep ICLabel's eye class."""
    picks = mne.pick_types(hp_avg.info, eeg=True, exclude="bads")
    data = hp_avg.get_data(picks=picks)[:, mask]
    task = mne.io.RawArray(data, mne.pick_info(hp_avg.info, picks))
    with task.info._unlock():          # record that the average reference is applied
        task.info["custom_ref_applied"] = True
    ica = mne.preprocessing.ICA(
        n_components=len(picks) - 1,   # average referencing removes one dimension
        method="picard", fit_params=dict(ortho=False, extended=True),
        max_iter=1000, random_state=cfg["seed"])
    ica.fit(task, decim=settings["decim"], tstep=1.0,
            reject=dict(eeg=500e-6))  # limit in force when the comparison was run
    labels = label_components(task, ica, method="iclabel")["labels"]
    ica.exclude = [i for i, label in enumerate(labels) if label == "eye blink"]
    return ica


def process(subject):
    folder = root / f"sub-{subject}"
    raw = mne.io.read_raw_fif(folder / f"sub-{subject}_desc-filtered_raw.fif", preload=True)
    sfreq = raw.info["sfreq"]
    hp = raw.copy().filter(1.0, None, picks="all")
    mask = task_mask(raw.annotations.onset, raw.annotations.description,
                     raw.n_times, sfreq, window_s)
    hp_avg = hp.copy().set_eeg_reference("average")

    ica_a = mne.preprocessing.read_ica(folder / f"sub-{subject}-ica.fif")
    chosen_b = bipolar_choice(ica_a, hp, mask)
    ica_c = iclabel_method(hp_avg, mask)

    # Clean with each method, then give all of them the same average reference
    def clean_with(components):
        data = ica_a.apply(hp.copy(), exclude=components) if components else hp.copy()
        return data.set_eeg_reference("average")

    saved, ica_a.exclude = recorded_eye_choice(ica_a, hp, mask), []
    cleaned = {
        "A eye channels": (len(saved), clean_with(saved)),
        "B front-minus-eye": (len(chosen_b), clean_with(chosen_b)),
        "C ICLabel": (len(ica_c.exclude), ica_c.apply(hp_avg.copy())),
    }

    # Blinks: large positive peaks on the front-pole channels (not taken from any method)
    front = [c for c in ["Fp1", "Fpz", "Fp2"] if c in ica_a.ch_names]
    x = mne.filter.filter_data(hp.get_data(picks=front).mean(axis=0), sfreq, 1.0, 10.0)
    spread = 1.4826 * np.median(np.abs(x[mask] - np.median(x[mask])))
    half = int(0.4 * sfreq)

    def peaks_above(k):
        found = find_peaks(x, height=k * spread, distance=int(0.5 * sfreq))[0]
        return found[mask[found] & (found > half) & (found < len(x) - half)]

    blinks = peaks_above(4)
    away = mask.copy()                       # task samples away from anything blink-like
    for p in peaks_above(3):
        away[max(p - int(sfreq), 0): p + int(sfreq)] = False     # 1 s each side

    good = mne.pick_types(hp_avg.info, eeg=True, exclude="bads")
    before = hp_avg.get_data(picks=good)

    def blink_average(data):
        signal = mne.filter.filter_data(data.get_data(picks=front).mean(axis=0), sfreq, 1.0, 10.0)
        average = np.mean([signal[p - half: p + half] for p in blinks], axis=0) * 1e6
        return average - average[: int(0.15 * sfreq)].mean()

    reference = blink_average(hp_avg)
    rows = []
    fig, ax = plt.subplots(figsize=(9, 5))
    time = (np.arange(2 * half) - half) / sfreq
    ax.plot(time, reference, color="black", label="before")
    for method, (removed, data) in cleaned.items():
        after = blink_average(data)
        change = before[:, away] - data.get_data(picks=good)[:, away]
        rows.append({
            "subject": subject, "method": method, "n_blinks": len(blinks),
            "n_removed": removed,
            "blink_left_pct": round(float(100 * abs(after[half]) / abs(reference[half])), 1),
            "other_removed_pct": round(float(100 * np.mean(change.var(axis=1)
                                                           / before[:, away].var(axis=1))), 1),
        })
        ax.plot(time, after, label=method)
    ax.set(title=f"sub-{subject}: average of {len(blinks)} blinks, front-pole channels",
           xlabel="Time from blink peak (s)", ylabel="uV")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / f"sub-{subject}_blinks.png", dpi=100)
    plt.close(fig)
    return rows


subjects = sys.argv[1:] or ["001", "003", "004"]
table = pd.DataFrame([row for s in subjects for row in process(s)])
Path("results/tables").mkdir(parents=True, exist_ok=True)
table.to_csv("results/tables/blink_comparison.csv", index=False)
print(table.to_string(index=False))
