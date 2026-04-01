from __future__ import annotations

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


def _build_local_adjacency(n_nodes: int) -> "torch.Tensor":
    adj = torch.eye(n_nodes, dtype=torch.float32)
    for i in range(n_nodes - 1):
        adj[i, i + 1] = 1.0
        adj[i + 1, i] = 1.0
    return adj


def _connect_clique(adj: "torch.Tensor", nodes: list[int]) -> None:
    valid = [i for i in nodes if 0 <= i < adj.shape[0]]
    for i in valid:
        for j in valid:
            adj[i, j] = 1.0


def _build_fcu_prior_adjacency(n_nodes: int) -> "torch.Tensor":
    adj = _build_local_adjacency(n_nodes)
    if n_nodes != 29:
        return adj

    groups = [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 18, 19],
        [8, 9, 10, 11, 12],
        [13, 14, 15, 16, 17],
        [20, 21, 22, 23],
        [24, 25, 26, 27, 28],
    ]
    for nodes in groups:
        _connect_clique(adj, nodes)

    bridge_edges = [
        (0, 20), (0, 21), (1, 18), (1, 24),
        (2, 3), (2, 4), (2, 7),
        (5, 20), (5, 7), (6, 7), (6, 18),
        (8, 6), (9, 8), (10, 8), (11, 12), (12, 6),
        (13, 6), (14, 13), (15, 13), (16, 17), (17, 6),
        (18, 24), (19, 20), (20, 21), (21, 23),
        (22, 23), (23, 19), (24, 25), (25, 26), (26, 27), (27, 28),
    ]
    for i, j in bridge_edges:
        if i < n_nodes and j < n_nodes:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    return adj


def _normalize_adjacency(adj: "torch.Tensor") -> "torch.Tensor":
    adj = adj + torch.eye(adj.shape[0], dtype=adj.dtype, device=adj.device)
    deg = adj.sum(dim=1)
    inv_sqrt = deg.clamp_min(1e-6).pow(-0.5)
    return inv_sqrt[:, None] * adj * inv_sqrt[None, :]


class _NodeTemporalEncoder(nn.Module):
    def __init__(self, out_dim: int, dropout: float):
        super().__init__()
        hidden = max(32, out_dim // 2)
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2, ceil_mode=True),
            nn.Conv1d(hidden, out_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(p=float(dropout)),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        batch, nodes, steps = x.shape
        z = self.net(x.reshape(batch * nodes, 1, steps))
        return z.reshape(batch, nodes, -1)


class _NodeFrequencyEncoder(nn.Module):
    def __init__(self, out_dim: int, dropout: float):
        super().__init__()
        hidden = max(32, out_dim // 2)
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Conv1d(hidden, out_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(p=float(dropout)),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        batch, nodes, _ = x.shape
        spec = torch.fft.rfft(x, dim=-1)
        mag = torch.log1p(spec.abs())
        z = self.net(mag.reshape(batch * nodes, 1, mag.shape[-1]))
        return z.reshape(batch, nodes, -1)


class _FusionBlock(nn.Module):
    def __init__(self, feat_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, feat_dim),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
        )

    def forward(self, temporal: "torch.Tensor", frequency: "torch.Tensor") -> "torch.Tensor":
        fused = torch.cat([temporal, frequency], dim=-1)
        gate = self.gate(fused)
        mixed = gate * temporal + (1.0 - gate) * frequency
        return self.proj(torch.cat([mixed, temporal + frequency], dim=-1))


class _GraphConvBlock(nn.Module):
    def __init__(self, feat_dim: int, dropout: float):
        super().__init__()
        self.msg = nn.Linear(feat_dim, feat_dim)
        self.skip = nn.Linear(feat_dim, feat_dim)
        self.norm = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(p=float(dropout))

    def forward(self, x: "torch.Tensor", adj: "torch.Tensor") -> "torch.Tensor":
        agg = torch.einsum("ij,bjd->bid", adj, x)
        out = self.msg(agg) + self.skip(x)
        out = self.norm(out)
        out = torch.nn.functional.gelu(out)
        return self.dropout(out)


@register_model("temporal_frequency_gcn")
@register_model("tfgcn")
def build_temporal_frequency_gcn(
    n_channels: int,
    n_classes: int,
    node_dim: int = 128,
    num_gcn_layers: int = 2,
    dropout: float = 0.2,
    adjacency: str = "auto",
) -> "nn.Module":
    _require_torch()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal = _NodeTemporalEncoder(out_dim=int(node_dim), dropout=float(dropout))
            self.frequency = _NodeFrequencyEncoder(out_dim=int(node_dim), dropout=float(dropout))
            self.fusion = _FusionBlock(feat_dim=int(node_dim))

            adj_mode = str(adjacency).lower()
            if adj_mode == "auto":
                adj_mode = "fcu_prior" if int(n_channels) == 29 else "local"
            if adj_mode == "fcu_prior":
                adj = _build_fcu_prior_adjacency(int(n_channels))
            elif adj_mode == "local":
                adj = _build_local_adjacency(int(n_channels))
            else:
                raise ValueError("adjacency must be one of {'auto', 'fcu_prior', 'local'}")
            self.register_buffer("adj", _normalize_adjacency(adj), persistent=False)

            self.gcn_layers = nn.ModuleList(
                [_GraphConvBlock(feat_dim=int(node_dim), dropout=float(dropout)) for _ in range(max(1, int(num_gcn_layers)))]
            )
            self.node_score = nn.Linear(int(node_dim), 1)
            self.head = nn.Sequential(
                nn.LayerNorm(int(node_dim) * 2),
                nn.Linear(int(node_dim) * 2, int(node_dim)),
                nn.GELU(),
                nn.Dropout(p=float(dropout)),
                nn.Linear(int(node_dim), int(n_classes)),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            temporal = self.temporal(x)
            frequency = self.frequency(x)
            z = self.fusion(temporal, frequency)
            for layer in self.gcn_layers:
                z = layer(z, self.adj)

            score = torch.softmax(self.node_score(z).squeeze(-1), dim=1)
            attn_pool = torch.einsum("bn,bnd->bd", score, z)
            mean_pool = z.mean(dim=1)
            graph_feat = torch.cat([attn_pool, mean_pool], dim=1)
            return self.head(graph_feat)

    return Model()
