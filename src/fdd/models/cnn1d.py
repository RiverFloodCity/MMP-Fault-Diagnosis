from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from src.fdd.models.registry import register_model


@register_model("cnn1d")
def build_cnn1d(n_channels: int, n_classes: int) -> "nn.Module":
    if nn is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required to build models.")

    class CNN1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(n_channels, 64, kernel_size=7, padding=3),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2),
                nn.Conv1d(64, 128, kernel_size=5, padding=2),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2),
                nn.Conv1d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
            )
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Dropout(p=0.5),
                nn.Linear(256, n_classes),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            z = self.net(x)
            return self.head(z)

    return CNN1D()

