from eegattn.preprocessing.ica import pick_eye_components

FRONT = ["Fp1", "Fp2"]


def test_front_component_following_eyes_is_removed():
    assert pick_eye_components([0.8, 0.1], ["Fp1", "Pz"], 0.5, FRONT) == ([0], [])


def test_non_front_match_is_only_reviewed():
    assert pick_eye_components([0.7], ["Cz"], 0.5, FRONT) == ([], [0])


def test_front_component_not_following_eyes_is_kept():
    assert pick_eye_components([0.3], ["Fp2"], 0.5, FRONT) == ([], [])
