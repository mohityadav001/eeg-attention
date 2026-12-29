import numpy as np
import torch

from eegattn.models.eegnet import EEGNet
from eegattn.models.training import as_tensor, channel_stats, predict, train_model


def test_forward_shape():
    model = EEGNet(33, 200)
    out = model(torch.zeros(4, 1, 33, 200))
    assert out.shape == (4, 2)
    assert model.embed(torch.zeros(4, 1, 33, 200)).shape[0] == 4


def test_can_learn_a_separable_set():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (120, 1, 8, 64)).astype(np.float32)
    y = rng.integers(0, 2, 120)
    X[y == 1, 0, 0, :] += 3.0                       # class 1 has a clear bump on one channel
    mean, std = channel_stats(X)
    settings = dict(lr=0.01, batch_size=32, max_epochs=60, patience=60, val_subjects=1)
    model = EEGNet(8, 64, kernel_length=32)
    model, _ = train_model(model, as_tensor(X, mean, std), y,
                           as_tensor(X, mean, std), y, settings, "cpu", 0)
    acc = (predict(model, as_tensor(X, mean, std), "cpu") == y).mean()
    assert acc > 0.9
