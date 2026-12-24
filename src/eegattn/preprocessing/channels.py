"""Find bad scalp channels on task periods (criteria from the PREP pipeline)."""
import mne
import numpy as np
from pyprep.find_noisy_channels import NoisyChannels


def task_mask(onsets, labels, n_samples, sfreq, window_s):
    """True for samples within window_s after a tone or square. Attention is not used."""
    mask = np.zeros(n_samples, dtype=bool)
    for onset, label in zip(onsets, labels):
        if str(label).endswith(("_tone", "_bar")):
            start = int(round(onset * sfreq))
            mask[start: start + int(round(window_s * sfreq))] = True
    return mask


def median_reference(data):
    """Subtract the median across channels; the result ignores the original reference."""
    return data - np.median(data, axis=0, keepdims=True)


def decide_bads(flags, frontal):
    """flags: {test: [channels]}. A frontal channel flagged only for amplitude is kept."""
    reasons = {}
    for test, channels in flags.items():
        for channel in channels:
            reasons.setdefault(channel, []).append(test)
    return {c: r for c, r in reasons.items() if not (c in frontal and r == ["deviation"])}


def find_bad_channels(raw, settings, non_scalp, window_s, seed):
    """Return ({channel: [reasons]}, {channel: task SD in uV}). Does not change raw."""
    scalp = raw.copy().drop_channels([c for c in non_scalp if c in raw.ch_names])
    ref = mne.io.RawArray(median_reference(scalp.get_data()), scalp.info, verbose="error")
    ref.filter(settings["detect_highpass_hz"], None, verbose="error")
    mask = task_mask(raw.annotations.onset, raw.annotations.description,
                     raw.n_times, raw.info["sfreq"], window_s)
    task = mne.io.RawArray(ref.get_data()[:, mask], scalp.info, verbose="error")

    noisy = NoisyChannels(task, do_detrend=False, random_state=seed)
    noisy.find_bad_by_nan_flat()
    noisy.find_bad_by_deviation(deviation_threshold=settings["deviation_z"])
    noisy.find_bad_by_hfnoise(HF_zscore_threshold=settings["hf_noise_z"])
    noisy.find_bad_by_correlation(
        correlation_secs=settings["correlation_window_s"],
        correlation_threshold=settings["correlation_min"],
        frac_bad=settings["correlation_bad_fraction"])
    found = noisy.get_bads(as_dict=True)
    flags = {key.replace("bad_by_", ""): list(map(str, value))
             for key, value in found.items() if key != "bad_all"}

    sd = dict(zip(task.ch_names, task.get_data().std(axis=1) * 1e6))
    return decide_bads(flags, settings["frontal_channels"]), sd
