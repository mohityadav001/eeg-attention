import numpy as np
import torch

from eegattn.models.contrastive import augment, supcon_loss, train_contrastive, linear_eval
from eegattn.models.eegnet import EEGNet
from eegattn.models.training import channel_stats


def test_augment_keeps_shape():
    x = torch.zeros(4, 1, 8, 64)
    assert augment(x, 0.1, 5).shape == x.shape


def test_supcon_loss_lower_when_classes_separate():
    torch.manual_seed(0)
    labels = torch.tensor([0, 0, 1, 1])
    good = torch.tensor([[1.0, 0], [1.0, 0.01], [0, 1.0], [0.01, 1.0]])   # same-class aligned
    bad = torch.tensor([[1.0, 0], [0, 1.0], [1.0, 0.01], [0.01, 1.0]])    # scrambled
    assert supcon_loss(good, labels, 0.1) < supcon_loss(bad, labels, 0.1)


def test_contrastive_then_linear_learns_separable_set():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (160, 1, 8, 64)).astype(np.float32)
    y = rng.integers(0, 2, 160)
    X[y == 1, 0, 0, :] += 3.0
    mean, std = channel_stats(X)
    Xt = torch.tensor((X - mean) / std, dtype=torch.float32)
    settings = dict(lr=0.01, batch_size=32, proj_dim=32, temperature=0.1,
                    contrastive_epochs=15, noise_std=0.1, max_time_shift=4)
    enc = EEGNet(8, 64, kernel_length=32)
    enc = train_contrastive(enc, Xt, y, settings, "cpu", 0)
    pred = linear_eval(enc, Xt, y, Xt, "cpu")
    assert (pred == y).mean() > 0.9
