"""Configuration loading: a base YAML file, optional override files, and key=value overrides."""

from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

BASE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a copy of ``base`` with ``override`` merged in recursively."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _parse_value(text: str) -> Any:
    """Parse a command-line override value with YAML rules (numbers, lists, booleans)."""
    value = yaml.safe_load(text)
    if isinstance(value, str):  # YAML 1.1 reads "5e-5" (no dot) as a string
        try:
            return float(value)
        except ValueError:
            pass
    return value


def load_config(config_paths: list[str] | None = None, sets: list[str] | None = None) -> dict:
    """Load configs/base.yaml, merge each file in ``config_paths``, then apply ``sets``.

    ``sets`` holds dotted overrides such as ``train.lr=5e-5``.
    """
    with open(BASE_CONFIG) as f:
        cfg = yaml.safe_load(f)
    for path in config_paths or []:
        if Path(path).resolve() == BASE_CONFIG:
            continue
        with open(path) as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    for item in sets or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        node = cfg
        keys = dotted.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = _parse_value(raw)
    return cfg


def add_config_args(parser) -> None:
    """Add the shared --config and --set options to an argparse parser."""
    parser.add_argument("--config", action="append", default=[],
                        help="Override YAML file(s) merged on top of configs/base.yaml.")
    parser.add_argument("--set", action="append", default=[], dest="sets",
                        help="Dotted override, e.g. --set train.lr=5e-5 (repeatable).")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (all devices)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def load_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)
