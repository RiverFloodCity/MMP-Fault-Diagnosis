from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ModelSpec:
    name: str
    builder: Callable[..., "torch.nn.Module"]


_REGISTRY: dict[str, ModelSpec] = {}


def register_model(name: str):
    def deco(fn: Callable[..., "torch.nn.Module"]):
        _REGISTRY[name] = ModelSpec(name=name, builder=fn)
        return fn

    return deco


def build_model(name: str, **kwargs):
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name].builder(**kwargs)


def list_models() -> list[str]:
    return sorted(_REGISTRY.keys())

