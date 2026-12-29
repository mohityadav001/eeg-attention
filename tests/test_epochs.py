import numpy as np

from eegattn.preprocessing.epochs import near_press_mask, peak_to_peak, robust_z


def test_peak_to_peak_takes_the_worst_channel():
    data = np.zeros((2, 3, 10))
    data[0, 1] = [0, 5, 0, 0, 0, 0, 0, 0, 0, -3]     # swing 8 on channel 1
    data[1, 2] = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]      # swing 1
    assert list(peak_to_peak(data)) == [8.0, 1.0]


def test_robust_z_ignores_a_few_huge_values():
    rng = np.random.default_rng(0)
    values = list(rng.normal(100, 10, 200)) + [100000.0]
    z = robust_z(values)
    assert abs(z[0]) < 5           # a typical epoch stays modest
    assert z[-1] > 100            # the outlier is far out


def test_robust_z_handles_a_flat_input():
    assert np.all(np.isfinite(robust_z([5.0] * 10)))


def test_near_press_uses_an_asymmetric_window():
    # press 0.3 s after the stimulus is inside [-0.5, 0.8]; 1 s after is outside
    assert list(near_press_mask([10.0, 20.0], [10.3, 21.0], (-0.5, 0.8))) == [True, False]


def test_near_press_with_no_presses():
    assert list(near_press_mask([1.0, 2.0], [], (-0.5, 0.8))) == [False, False]
