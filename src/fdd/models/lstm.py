from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from src.fdd.models.registry import register_model


@register_model("lstm")
def build_lstm(
    n_channels: int,
    n_classes: int,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    bidirectional: bool = True,
) -> "nn.Module":
    if nn is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required to build models.")

    class LSTMClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            lstm_dropout = float(dropout) if int(num_layers) > 1 else 0.0
            self.lstm = nn.LSTM(
                input_size=n_channels,
                hidden_size=int(hidden_size),
                num_layers=int(num_layers),
                dropout=lstm_dropout,
                bidirectional=bool(bidirectional),
                batch_first=True,
            )
            out_dim = int(hidden_size) * (2 if bidirectional else 1)
            self.head = nn.Sequential(
                nn.Dropout(p=float(dropout)),
                nn.Linear(out_dim, n_classes),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (B, C, T) -> (B, T, C)
            x = x.transpose(1, 2)
            _, (h_n, _) = self.lstm(x)
            if self.lstm.bidirectional:
                # Last layer's forward and backward hidden states.
                h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)
            else:
                h_last = h_n[-1]
            return self.head(h_last)

    return LSTMClassifier()

