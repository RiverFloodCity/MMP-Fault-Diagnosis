from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from src.fdd.utils import load_json


Split = Literal["train", "val", "test"]


@dataclass(frozen=True)
class ProcessedDataset:
    root: Path
    meta: dict
    label_map: dict
    mean: np.ndarray
    std: np.ndarray
    feature_names: list[str]


def load_processed_dataset(root: Path) -> ProcessedDataset:
    root = root.resolve()
    meta = load_json(root / "meta.json")
    label_map = load_json(root / "label_map.json")
    scaler = np.load(root / "scaler.npz", allow_pickle=True)
    mean = scaler["mean"].astype(np.float32)
    std = scaler["std"].astype(np.float32)
    feature_names = list(scaler["feature_names"].tolist())
    return ProcessedDataset(root=root, meta=meta, label_map=label_map, mean=mean, std=std, feature_names=feature_names)


def load_split_arrays(root: Path, split: Split, mmap_mode: str = "r") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.load(root / f"X_{split}.npy", mmap_mode=mmap_mode)
    y = np.load(root / f"y_{split}.npy", mmap_mode=mmap_mode)
    fid = np.load(root / f"file_id_{split}.npy", mmap_mode=mmap_mode)
    return X, y, fid


def make_torch_dataloader(
    root: Path,
    split: Split,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    persistent_workers: bool = False,
    prefetch_factor: int = 2,
) -> tuple["torch.utils.data.DataLoader", int, int]:
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
    except Exception as e:  # pragma: no cover
        raise RuntimeError("PyTorch is required for training/inference. Install torch first.") from e

    # Use copy-on-write memmap so torch.from_numpy can avoid an extra per-sample copy.
    X, y, _ = load_split_arrays(root, split, mmap_mode="c")
    n_classes = int(np.max(y)) + 1 if len(y) else 0

    class NpyDataset(Dataset):
        def __len__(self) -> int:
            return int(X.shape[0])

        def __getitem__(self, idx: int):
            x_np = X[idx]
            if x_np.dtype != np.float32:
                x_np = x_np.astype(np.float32, copy=False)
            elif not x_np.flags.writeable:
                x_np = np.array(x_np, copy=True)
            x = torch.from_numpy(x_np)
            t = torch.tensor(int(y[idx]), dtype=torch.long)
            return x, t

    ds = NpyDataset()
    dl_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": bool(persistent_workers and num_workers > 0),
    }
    if num_workers > 0:
        dl_kwargs["prefetch_factor"] = int(prefetch_factor)
    dl = DataLoader(ds, **dl_kwargs)
    return dl, int(X.shape[1]), n_classes
