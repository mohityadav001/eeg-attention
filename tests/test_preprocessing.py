import numpy as np

from eegattn.preprocessing.channels import decide_bads, median_reference, task_mask


def test_median_reference_ignores_original_reference():
    data = np.random.default_rng(0).normal(size=(5, 100))
    shift = np.random.default_rng(1).normal(size=100)
    assert np.allclose(median_reference(data), median_reference(data - shift))


def test_task_mask_uses_only_stimuli():
    mask = task_mask([1.0, 5.0], ["low_tone", "button_press"], 100, 10, 1.0)
    assert mask[10:20].all() and mask.sum() == 10


def test_frontal_amplitude_flag_is_not_enough():
    flags = {"deviation": ["Fp1", "Cz"], "correlation": ["Fp2"]}
    assert set(decide_bads(flags, ["Fp1", "Fp2"])) == {"Cz", "Fp2"}
