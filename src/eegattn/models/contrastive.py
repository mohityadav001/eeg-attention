"""Supervised contrastive training for the EEGNet encoder (Khosla et al., 2020)."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, proj_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.ReLU(),
                                 nn.Linear(proj_dim, proj_dim))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def augment(x, noise_std, max_shift):
    """One augmented view: additive noise plus a small circular time shift."""
    x = x + torch.randn_like(x) * noise_std
    shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
    return torch.roll(x, shifts=shift, dims=3)


def supcon_loss(z, labels, temperature):
    """Supervised contrastive loss. z: (N, d) L2-normalized; labels: (N,)."""
    n = z.shape[0]
    sim = z @ z.T / temperature
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    exp_sim = torch.exp(sim).masked_fill(self_mask, 0.0)
    log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True) + 1e-12)
    positive = (labels[:, None] == labels[None, :]) & ~self_mask
    counts = positive.sum(1)
    loss = -(positive * log_prob).sum(1) / counts.clamp(min=1)
    return loss[counts > 0].mean()


def train_contrastive(encoder, Xtr, ytr, settings, device, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    encoder = encoder.to(device)
    head = ProjectionHead(encoder.embed_dim, settings["proj_dim"]).to(device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=settings["lr"])
    loader = DataLoader(TensorDataset(Xtr, torch.tensor(ytr)), batch_size=settings["batch_size"],
                        shuffle=True, drop_last=True)
    for _ in range(settings["contrastive_epochs"]):
        encoder.train(); head.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            v1 = augment(xb, settings["noise_std"], settings["max_time_shift"])
            v2 = augment(xb, settings["noise_std"], settings["max_time_shift"])
            z = torch.cat([head(encoder.embed(v1)), head(encoder.embed(v2))])
            opt.zero_grad()
            supcon_loss(z, torch.cat([yb, yb]), settings["temperature"]).backward()
            opt.step()
    return encoder


def embed(encoder, X, device, batch=512):
    encoder.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(encoder.embed(X[i:i + batch].to(device)).cpu().numpy())
    return np.concatenate(out)


def linear_eval(encoder, Xtr, ytr, Xte, device):
    """Freeze the encoder, fit a linear classifier on its embeddings, predict the test set."""
    scaler = StandardScaler().fit(embed(encoder, Xtr, device))
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(scaler.transform(embed(encoder, Xtr, device)), ytr)
    return clf.predict(scaler.transform(embed(encoder, Xte, device)))
