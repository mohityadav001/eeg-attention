"""ICA on task periods, and a fixed rule for picking eye components."""
import mne
import numpy as np

from eegattn.preprocessing.channels import task_mask


def pick_eye_components(r_max, peaks, r_min, front):
    """Remove a component only if it follows an eye channel AND is strongest at the front.

    Returns (remove, review): review = follows an eye channel but peaks elsewhere.
    """
    hits = [i for i, r in enumerate(r_max) if r >= r_min]
    remove = [i for i in hits if peaks[i] in front]
    return remove, [i for i in hits if i not in remove]


def fit_ica(raw, settings, window_s, seed):
    """Fit ICA on good scalp channels. Does not change raw."""
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    names = [raw.ch_names[i] for i in picks]
    slow_removed = raw.copy().filter(1.0, None, picks="all")
    mask = task_mask(raw.annotations.onset, raw.annotations.description,
                     raw.n_times, raw.info["sfreq"], window_s)
    data = slow_removed.get_data(picks=names)[:, mask]
    task = mne.io.RawArray(data, mne.pick_info(raw.info, picks), verbose="error")

    ica = mne.preprocessing.ICA(
        n_components=int(np.linalg.matrix_rank(data * 1e6)),
        method="picard", fit_params=dict(ortho=False, extended=True),
        max_iter=1000, random_state=seed)
    ica.fit(task, decim=settings["decim"], tstep=1.0,
            reject=dict(eeg=settings["reject_uv"] * 1e-6), verbose="error")
    return ica, slow_removed, mask


def eye_correlations(ica, slow_removed, mask, settings):
    """|r| between every component and every eye channel, in the eye band."""
    low, high = settings["eye_band_hz"]
    sfreq = slow_removed.info["sfreq"]
    sources = ica.get_sources(slow_removed).get_data()
    eyes = slow_removed.get_data(picks=settings["eye_channels"])
    sources = mne.filter.filter_data(sources, sfreq, low, high, verbose="error")[:, mask]
    eyes = mne.filter.filter_data(eyes, sfreq, low, high, verbose="error")[:, mask]
    n = len(sources)
    return np.abs(np.nan_to_num(np.corrcoef(sources, eyes)[:n, n:]))
