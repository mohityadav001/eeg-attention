import numpy as np

from eegattn.evaluation.decoding import loso_scores, make_features

SET = {"voltage_resample_hz": 50, "time_bins_s": [[0.0, 0.2], [0.2, 0.4]],
       "c_grid": [0.1, 1.0], "inner_folds": 3}


def test_voltage_feature_shape_downsamples():
    data = np.zeros((5, 3, 200))              # 200 samples at 250 Hz
    times = np.linspace(-0.2, 0.6, 200)
    X = make_features(data, times, 250.0, "voltage", SET)
    assert X.shape[0] == 5 and X.shape[1] == 3 * len(range(0, 200, 5))


def test_binmean_feature_shape():
    data = np.zeros((5, 3, 200))
    times = np.linspace(-0.2, 0.6, 200)
    X = make_features(data, times, 250.0, "binmean", SET)
    assert X.shape == (5, 3 * 2)             # 3 channels x 2 bins


def test_loso_recovers_a_planted_effect():
    rng = np.random.default_rng(0)
    X, y, groups = [], [], []
    for s in range(4):
        n = 60
        label = rng.integers(0, 2, n)
        feat = rng.normal(0, 1, (n, 5))
        feat[:, 0] += label * 1.5            # one feature carries the label
        X.append(feat); y.append(label); groups.append([f"s{s}"] * n)
    scores = loso_scores(np.vstack(X), np.concatenate(y),
                         np.concatenate(groups), SET)
    assert np.mean(list(scores.values())) > 0.8
