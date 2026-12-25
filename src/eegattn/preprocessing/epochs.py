"""Helpers for Step 5.3: peak-to-peak, robust z and the button-press mask."""
import numpy as np


def peak_to_peak(data):
    """Largest swing on the worst channel, per epoch. data: epochs x channels x times."""
    return (data.max(axis=2) - data.min(axis=2)).max(axis=1)


def robust_z(values):
    """(value - median) / robust SD, using the median absolute deviation.

    The median and MAD are barely moved by the few large epochs we want to catch.
    """
    values = np.asarray(values, dtype=float)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    spread = 1.4826 * mad
    if spread == 0:                       # flat or nearly flat: fall back to the SD
        spread = values.std() or 1.0
    return (values - median) / spread


def near_press_mask(stim_onsets, press_onsets, window):
    """True for stimuli with a button press in [onset+window[0], onset+window[1]]."""
    stim = np.asarray(stim_onsets, dtype=float)
    press = np.asarray(press_onsets, dtype=float)
    low, high = window
    if len(press) == 0:
        return np.zeros(len(stim), dtype=bool)
    return np.array([((press >= o + low) & (press <= o + high)).any() for o in stim])
