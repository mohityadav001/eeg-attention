"""EEGNet-8,2 (Lawhern et al., 2018), a compact convolutional net for EEG."""
import torch
import torch.nn as nn


class EEGNet(nn.Module):
    def __init__(self, n_chan, n_samples, n_classes=2, F1=8, D=2, F2=16,
                 kernel_length=125, dropout=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_chan, 1), groups=F1, bias=False),   # depthwise over channels
            nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),  # separable
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout))
        with torch.no_grad():
            dim = self.embed(torch.zeros(1, 1, n_chan, n_samples)).shape[1]
        self.classifier = nn.Linear(dim, n_classes)
        self.embed_dim = dim

    def embed(self, x):
        """Feature vector before the classifier (used by the contrastive variant in 7.3b)."""
        return torch.flatten(self.block2(self.block1(x)), 1)

    def forward(self, x):
        return self.classifier(self.embed(x))
