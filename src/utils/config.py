"""Config loading, path resolution, device selection and seeding."""

from __future__ import annotations

import copy
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

LOG = logging.getLogger("cricket")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")


def load_yaml(path: str | os.PathLike) -> dict[str, Any]:
    """Load a YAML config. A top-level `_base_: other.yaml` key (relative to this file) is loaded
    first and deep-merged with this file's values."""
    p = resolve(path)
    with open(p, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = deep_update(load_yaml(p.parent / base), cfg)
    return cfg


def deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_overrides(items: list[str]) -> dict:
    """["a.b=3", "name=x"] -> {"a": {"b": 3}, "name": "x"} (values parsed as YAML)."""
    out: dict = {}
    for kv in items or []:
        key, val = kv.split("=", 1)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out


def resolve(path: str | os.PathLike, base: str | os.PathLike | None = None) -> Path:
    """Resolve a path relative to `base` (default: repository root)."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(base) if base else REPO_ROOT) / p


def select_device(name: str = "auto") -> str:
    import torch

    if name and name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
