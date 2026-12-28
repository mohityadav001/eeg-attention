"""Training utilities: per-channel standardisation, and a train loop with early stopping."""
import copy

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, TensorDataset


def channel_stats(X):
    """Mean and std per channel over (trials, samples). X: trials x 1 x channels x samples."""
    mean = X.mean(axis=(0, 1, 3), keepdims=True)
    std = X.std(axis=(0, 1, 3), keepdims=True)
    std[std == 0] = 1.0
    return mean, std


def as_tensor(X, mean, std):
    return torch.tensor((X - mean) / std, dtype=torch.float32)


def set_torch_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_model(model, Xtr, ytr, Xval, yval, settings, device, seed):
    set_torch_seed(seed)
    model = model.to(device)
    counts = np.bincount(ytr, minlength=2)
    weight = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    loader = DataLoader(TensorDataset(Xtr, torch.tensor(ytr)), batch_size=settings["batch_size"],
                        shuffle=True, drop_last=False)
    Xval = Xval.to(device)
    best_state, best_score, waited = copy.deepcopy(model.state_dict()), -1.0, 0
    for _ in range(settings["max_epochs"]):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb.to(device)), yb.to(device)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xval).argmax(1).cpu().numpy()
        score = balanced_accuracy_score(yval, pred)
        if score > best_score:
            best_state, best_score, waited = copy.deepcopy(model.state_dict()), score, 0
        else:
            waited += 1
            if waited >= settings["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best_score


def predict(model, X, device):
    model.eval()
    with torch.no_grad():
        return model(X.to(device)).argmax(1).cpu().numpy()
