"""ICA on task periods, a fixed rule for eye components, and a blink check."""
import mne
import numpy as np
from scipy.signal import find_peaks

from eegattn.preprocessing.channels import task_mask

FRONT_POLE = ["Fp1", "Fpz", "Fp2"]


def pick_eye_components(r_max, peaks, r_min, front):
    """Remove a component only if it follows an eye signal AND is strongest at the front.

    Returns (remove, review): review = follows an eye signal but peaks elsewhere.
    """
    hits = [i for i, r in enumerate(r_max) if r >= r_min]
    remove = [i for i in hits if peaks[i] in front]
    return remove, [i for i in hits if i not in remove]


def add_matching_maps(maps, remove, peaks, front, min_r):
    """Add front components whose scalp map nearly matches a removed one.

    One eye source can be split over several components; removing only some
    of them can add noise. maps is channels x components.
    """
    if not remove:
        return []
    r = np.abs(np.corrcoef(maps.T))
    twins = [j for j in range(maps.shape[1])
             if j not in remove and peaks[j] in front and any(r[i, j] >= min_r for i in remove)]
    return sorted(remove + twins)


def quiet_pieces(data, step, worst_pct):
    """Cut data into pieces of `step` samples and drop the worst_pct % with the largest swing.

    The limit comes from the recording itself, so it does not depend on its scale.
    """
    n = data.shape[1] // step
    pieces = data[:, : n * step].reshape(len(data), n, step)
    swing = np.ptp(pieces, axis=2).max(axis=0)
    keep = swing <= np.percentile(swing, 100 - worst_pct, method="lower")
    return pieces[:, keep].reshape(len(data), -1)


def fit_ica(raw, settings, window_s, seed):
    """Fit ICA on good scalp channels. Does not change raw."""
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    names = [raw.ch_names[i] for i in picks]
    slow_removed = raw.copy().filter(1.0, None, picks="all")
    mask = task_mask(raw.annotations.onset, raw.annotations.description,
                     raw.n_times, raw.info["sfreq"], window_s)
    data = slow_removed.get_data(picks=names)[:, mask]
    kept = quiet_pieces(data, int(round(raw.info["sfreq"])), settings["reject_worst_pct"])
    task = mne.io.RawArray(kept, mne.pick_info(raw.info, picks), verbose="error")

    ica = mne.preprocessing.ICA(
        n_components=int(np.linalg.matrix_rank(data * 1e6)),
        method="picard", fit_params=dict(ortho=False, extended=True),
        max_iter=1000, random_state=seed)
    ica.fit(task, decim=settings["decim"], verbose="error")
    return ica, slow_removed, mask


def eye_signal_correlations(ica, slow_removed, mask, settings):
    """|r| between every component and each (front channel - eye channel) signal.

    Subtracting cancels what the two share, such as noise on the reference.
    Returns (signal names, array of components x signals).
    """
    names, signals = [], []
    for eye, fronts in settings["eye_pairs"].items():
        front = next(c for c in fronts if c in ica.ch_names)
        names.append(f"{front}-{eye}")
        signals.append(slow_removed.get_data(picks=[front])[0]
                       - slow_removed.get_data(picks=[eye])[0])
    low, high = settings["eye_band_hz"]
    sfreq = slow_removed.info["sfreq"]
    sources = ica.get_sources(slow_removed).get_data()
    sources = mne.filter.filter_data(sources, sfreq, low, high, verbose="error")[:, mask]
    signals = mne.filter.filter_data(np.array(signals), sfreq, low, high, verbose="error")[:, mask]
    n = len(sources)
    return names, np.abs(np.nan_to_num(np.corrcoef(sources, signals)[:n, n:]))


def find_blinks(slow_removed, front, mask):
    """Large positive peaks on the front-pole channels, found without any eye channel.

    Returns (peak samples, mask of task samples at least 1 s from anything blink-like).
    """
    sfreq = slow_removed.info["sfreq"]
    x = mne.filter.filter_data(slow_removed.get_data(picks=front).mean(axis=0),
                               sfreq, 1.0, 10.0, verbose="error")
    spread = 1.4826 * np.median(np.abs(x[mask] - np.median(x[mask])))
    half = int(0.4 * sfreq)

    def peaks_above(k):
        found = find_peaks(x, height=k * spread, distance=int(0.5 * sfreq))[0]
        return found[mask[found] & (found > half) & (found < len(x) - half)]

    away = mask.copy()
    for p in peaks_above(3):
        away[max(p - int(sfreq), 0): p + int(sfreq)] = False
    return peaks_above(4), away


def blink_check(before, after, front, blinks, away):
    """(% of the average blink left, % of variance removed away from blinks).

    before and after must share the same reference.
    """
    sfreq = before.info["sfreq"]
    half = int(0.4 * sfreq)

    def average(raw):
        signal = mne.filter.filter_data(raw.get_data(picks=front).mean(axis=0),
                                        sfreq, 1.0, 10.0, verbose="error")
        mean = np.mean([signal[p - half: p + half] for p in blinks], axis=0)
        return mean - mean[: int(0.15 * sfreq)].mean()

    left = np.nan
    if len(blinks):
        left = 100 * abs(average(after)[half]) / abs(average(before)[half])
    good = mne.pick_types(before.info, eeg=True, exclude="bads")
    original = before.get_data(picks=good)[:, away]
    change = original - after.get_data(picks=good)[:, away]
    other = 100 * np.mean(change.var(axis=1) / original.var(axis=1))
    return float(left), float(other)
