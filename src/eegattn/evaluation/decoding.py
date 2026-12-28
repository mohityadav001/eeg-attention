"""Features and the leave-one-subject-out baseline for H1."""
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_features(data, times, sfreq, kind, settings):
    """data: epochs x channels x samples. Returns epochs x features.

    'voltage': every n-th sample, flattened (the raw time course, downsampled).
    'binmean': per-channel mean amplitude in each fixed time window.
    """
    if kind == "voltage":
        step = max(int(round(sfreq / settings["voltage_resample_hz"])), 1)
        return data[:, :, ::step].reshape(len(data), -1)
    if kind == "binmean":
        cols = []
        for lo, hi in settings["time_bins_s"]:
            window = (times >= lo) & (times < hi)
            cols.append(data[:, :, window].mean(axis=2))
        return np.concatenate(cols, axis=1)        # epochs x (channels*bins)
    raise ValueError(kind)


def baseline_pipeline():
    return Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(class_weight="balanced", max_iter=2000))])


def loso_scores(X, y, groups, settings):
    """Nested leave-one-subject-out. Returns {subject: balanced accuracy}.

    Inner GroupKFold tunes C on the training subjects only, so the held-out
    person never touches tuning. Groups keep each person wholly in one fold.
    """
    outer = LeaveOneGroupOut()
    grid = {"lr__C": settings["c_grid"]}
    scores = {}
    for train, test in outer.split(X, y, groups):
        inner = GroupKFold(min(settings["inner_folds"], len(np.unique(groups[train]))))
        search = GridSearchCV(baseline_pipeline(), grid, scoring="balanced_accuracy",
                              cv=inner, n_jobs=-1)
        search.fit(X[train], y[train], groups=groups[train])
        pred = search.predict(X[test])
        scores[groups[test][0]] = balanced_accuracy_score(y[test], pred)
    return scores
