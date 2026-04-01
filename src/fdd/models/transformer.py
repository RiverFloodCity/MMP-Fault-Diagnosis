from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from src.fdd.models.registry import register_model


@register_model("transformer")
def build_transformer(
    n_channels: int,
    n_classes: int,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 4,
    dim_feedforward: int = 256,
    dropout: float = 0.1,
) -> "nn.Module":
    if nn is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required to build models.")

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 4096):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, T, D)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return x + self.pe[:, : x.size(1)]

    import math

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(n_channels, d_model)
            self.pos = PositionalEncoding(d_model)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x = x.transpose(1, 2)  # (B, T, C)
            z = self.proj(x)
            z = self.pos(z)
            z = self.enc(z)
            z = z.mean(dim=1)
            return self.head(z)

    return Model()

