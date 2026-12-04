"""Loading results and the shared statistics (paired bootstrap, Holm correction)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_json
from ..corrupt import load_masks
from ..grid import grid_from_meta, resolve
from ..train import RunSpec

N_BOOT = 10_000
ALPHA = 0.05


@dataclass
class Results:
    cfg: dict
    etas: list[float]
    metrics: dict[str, dict]
    drift: dict[str, np.ndarray]     # run_id -> d_j per generation prompt (aligned by prompt idx)
    margin: dict[str, np.ndarray]    # run_id -> m per held-out pair (aligned by pair idx)
    runs: list
    extra_etas: list = ()

    def has(self, spec: RunSpec) -> bool:
        return resolve(spec.run_id, self.runs) in self.metrics

    def d(self, spec: RunSpec) -> np.ndarray:
        return self.drift[resolve(spec.run_id, self.runs)]

    def m(self, spec: RunSpec) -> np.ndarray:
        return self.margin[resolve(spec.run_id, self.runs)]

    def metric(self, spec: RunSpec, key: str) -> float:
        return self.metrics[resolve(spec.run_id, self.runs)][key]


def load_results(cfg: dict) -> Results:
    meta = load_masks(cfg)[1]
    etas = meta["etas"]
    root = Path(cfg["paths"]["results"])
    metrics, drift, margin = {}, {}, {}
    for d in sorted(root.glob("*/metrics.json")):
        run_id = d.parent.name
        if run_id == "reference":
            continue
        metrics[run_id] = load_json(d)
        drift[run_id] = pd.read_parquet(d.parent / "gen.parquet").sort_values("idx")["d"].to_numpy()
        margin[run_id] = pd.read_parquet(d.parent / "test_margins.parquet").sort_values("idx")["margin"].to_numpy()
    return Results(cfg, etas, metrics, drift, margin, grid_from_meta(meta), meta.get("extra_etas", []))


def boot_indices(n: int, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Shared resampling indices so that every statistic uses the same bootstrap draws."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def paired_bootstrap(x: np.ndarray, idx: np.ndarray) -> dict:
    """Mean of per-unit paired differences ``x`` with a percentile CI and two-sided p-value."""
    boot = x[idx].mean(axis=1)
    return summarize(float(x.mean()), boot)


def summarize(point: float, boot: np.ndarray) -> dict:
    lo, hi = np.percentile(boot, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi), "p_value": float(p)}


def holm(pvals: list[float], alpha: float = ALPHA) -> list[bool]:
    """Holm step-down: which hypotheses are rejected at family-wise level ``alpha``."""
    order = np.argsort(pvals)
    reject = [False] * len(pvals)
    for k, i in enumerate(order):
        if pvals[i] <= alpha / (len(pvals) - k):
            reject[i] = True
        else:
            break
    return reject
