from __future__ import annotations

import math

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from src.fdd.models.registry import register_model


def _require_torch() -> None:
    if torch is None or nn is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required to build models.")


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return x + self.pe[:, : x.size(1)]


@register_model("conv_patch_transformer")
def build_conv_patch_transformer(
    n_channels: int,
    n_classes: int,
    stem_channels: int = 32,
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 2,
    dim_feedforward: int = 128,
    conv_kernel_size: int = 7,
    patch_len: int = 16,
    patch_stride: int | None = None,
    stem_pool: int = 2,
    dropout: float = 0.3,
    input_dropout: float = 0.1,
) -> "nn.Module":
    """
    Transformer variant with a convolutional stem and patch tokens for time-series classification.

    Design choices emphasize stable inductive bias for industrial time-series classification:
    - a small temporal convolution stem adds local inductive bias;
    - patch tokens reduce sequence length and parameter usage;
    - CLS-token pooling is more selective than mean pooling;
    - GroupNorm is used in the stem to avoid batch-stat instability on tiny batches.
    """
    _require_torch()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            kernel = max(3, int(conv_kernel_size))
            if kernel % 2 == 0:
                kernel += 1
            pool = max(1, int(stem_pool))
            patch = max(1, int(patch_len))
            stride = patch if patch_stride is None else max(1, int(patch_stride))
            if int(d_model) % int(nhead) != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

            self.patch_len = patch
            self.patch_stride = stride
            self.input_dropout = nn.Dropout(p=float(input_dropout))
            self.stem = nn.Sequential(
                nn.Conv1d(int(n_channels), int(stem_channels), kernel_size=kernel, padding=kernel // 2),
                nn.GroupNorm(1, int(stem_channels)),
                nn.GELU(),
                nn.Conv1d(int(stem_channels), int(stem_channels), kernel_size=5, padding=2),
                nn.GroupNorm(1, int(stem_channels)),
                nn.GELU(),
                nn.MaxPool1d(kernel_size=pool, stride=pool) if pool > 1 else nn.Identity(),
                nn.Dropout(p=float(dropout)),
            )
            self.patch_embed = nn.Conv1d(
                int(stem_channels),
                int(d_model),
                kernel_size=patch,
                stride=stride,
            )
            self.cls_token = nn.Parameter(torch.zeros(1, 1, int(d_model)))
            self.pos = _PositionalEncoding(int(d_model))
            self.embed_dropout = nn.Dropout(p=float(dropout))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=int(d_model),
                nhead=int(nhead),
                dim_feedforward=int(dim_feedforward),
                dropout=float(dropout),
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.enc = nn.TransformerEncoder(enc_layer, num_layers=int(num_layers))
            self.head = nn.Sequential(
                nn.LayerNorm(int(d_model)),
                nn.Dropout(p=float(dropout)),
                nn.Linear(int(d_model), int(n_classes)),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            z = self.input_dropout(x)
            z = self.stem(z)
            if int(z.shape[-1]) < self.patch_len:
                pad = self.patch_len - int(z.shape[-1])
                z = nn.functional.pad(z, (0, pad), mode="replicate")
            else:
                remainder = (int(z.shape[-1]) - self.patch_len) % self.patch_stride
                pad = 0 if remainder == 0 else self.patch_stride - remainder
                if pad > 0:
                    z = nn.functional.pad(z, (0, pad), mode="replicate")
            z = self.patch_embed(z).transpose(1, 2)
            cls = self.cls_token.expand(z.size(0), -1, -1)
            z = torch.cat([cls, z], dim=1)
            z = self.pos(z)
            z = self.embed_dropout(z)
            z = self.enc(z)
            return self.head(z[:, 0])

    return Model()
