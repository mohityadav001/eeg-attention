import mne
import numpy as np

from eegattn.preprocessing.ica import blink_check, pick_eye_components, quiet_pieces

FRONT = ["Fp1", "Fp2"]


def test_front_component_following_eyes_is_removed():
    assert pick_eye_components([0.8, 0.1], ["Fp1", "Pz"], 0.5, FRONT) == ([0], [])


def test_non_front_match_is_only_reviewed():
    assert pick_eye_components([0.7], ["Cz"], 0.5, FRONT) == ([], [0])


def test_front_component_not_following_eyes_is_kept():
    assert pick_eye_components([0.3], ["Fp2"], 0.5, FRONT) == ([], [])


def test_blink_check_tells_kept_from_removed():
    noise = np.random.default_rng(0).normal(0, 1e-6, (2, 5000))
    with_blinks = noise.copy()
    peaks = np.arange(500, 4500, 500)
    for p in peaks:
        with_blinks[0, p - 50: p + 50] += np.hanning(100) * 100e-6
    info = mne.create_info(["Fp1", "Pz"], 250.0, "eeg")
    before = mne.io.RawArray(with_blinks, info, verbose="error")
    cleaned = mne.io.RawArray(noise, info, verbose="error")
    away = np.zeros(5000, dtype=bool)
    away[:200] = True
    assert blink_check(before, before, ["Fp1"], peaks, away)[0] == 100
    assert blink_check(before, cleaned, ["Fp1"], peaks, away)[0] < 5


def test_quiet_pieces_drops_only_the_jump_at_any_scale():
    data = np.random.default_rng(0).normal(0, 1.0, (3, 100 * 250))
    data[1, 5000:5100] += 1000
    for scale in (1, 50):
        assert quiet_pieces(data * scale, 250, 1).shape == (3, 99 * 250)


def test_matching_maps_adds_only_front_copies():
    from eegattn.preprocessing.ica import add_matching_maps

    maps = np.random.default_rng(0).normal(size=(10, 4))
    maps[:, 1] = -2 * maps[:, 0]          # same map, flipped, peaks at the front
    maps[:, 3] = maps[:, 0]               # same map but peaks elsewhere
    peaks = ["Fp1", "Fpz", "Fp1", "Pz"]
    assert add_matching_maps(maps, [0], peaks, FRONT + ["Fpz"], 0.95) == [0, 1]
    assert add_matching_maps(maps, [], peaks, FRONT, 0.95) == []
