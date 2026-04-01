from __future__ import annotations

import json
import os
import random
import subprocess
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def dump_json(path: Path, obj: Any) -> None:
    def default(o: Any) -> Any:
        if is_dataclass(o):
            return asdict(o)
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o).__name__)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=default) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def now_compact() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def get_git_hash(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def resolve_device(device: str) -> str:
    if device == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return device


def query_nvidia_smi() -> dict[str, float] | None:
    cmd = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,temperature.gpu,fan.speed,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None
    if not out:
        return None
    parts = [p.strip() for p in out.split(",")]
    if len(parts) < 5:
        return None
    keys = ["gpu_util", "gpu_temp_c", "gpu_fan_pct", "gpu_mem_used_mb", "gpu_mem_total_mb"]
    vals = []
    for p in parts[:5]:
        try:
            vals.append(float(p))
        except Exception:
            vals.append(float("nan"))
    return dict(zip(keys, vals))


def apply_wandb_env(mode: str | None) -> None:
    if mode:
        os.environ["WANDB_MODE"] = mode
