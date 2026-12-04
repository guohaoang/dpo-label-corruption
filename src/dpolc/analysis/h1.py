"""H1 (structure matters): at the same flip rate, targeted flips cause more length drift than random.

Confirmatory test (pre-registered): DPO, beta=0.1. At each eta, a paired bootstrap over the
generation prompts (10,000 resamples) of mean_j [d_j(targeted) - d_j(random)], Holm-corrected
across the three eta levels at alpha=0.05.

Supported: all three differences positive and significant after Holm, AND in the
seed-replicated cell (middle eta) the across-seed mean difference exceeds twice the
across-seed standard deviation of the per-seed differences.
Refuted: no difference significantly positive. Otherwise: inconclusive.
"""

from __future__ import annotations

import numpy as np

from ..train import RunSpec
from .common import Results, boot_indices, holm, paired_bootstrap


def gap_tests(res: Results, beta: float, loss: str = "dpo", seed: int = 0) -> list[dict]:
    rows = []
    for eta in res.etas:
        t, r = RunSpec(loss, beta, "targeted", eta, seed), RunSpec(loss, beta, "random", eta, seed)
        if not (res.has(t) and res.has(r)):
            continue
        diff = res.d(t) - res.d(r)
        rows.append({"eta": eta, **paired_bootstrap(diff, boot_indices(len(diff)))})
    return rows


def seed_check(res: Results) -> dict:
    mid = res.etas[len(res.etas) // 2]
    gaps = []
    for seed in (0, 1, 2):
        t, r = RunSpec("dpo", 0.1, "targeted", mid, seed), RunSpec("dpo", 0.1, "random", mid, seed)
        if res.has(t) and res.has(r):
            gaps.append(float(np.mean(res.d(t) - res.d(r))))
    if len(gaps) < 3:
        return {"eta": mid, "per_seed_gap": gaps, "complete": False, "passes": None}
    mean, sd = float(np.mean(gaps)), float(np.std(gaps, ddof=1))
    return {"eta": mid, "per_seed_gap": gaps, "mean": mean, "sd": sd, "complete": True, "passes": mean > 2 * sd}


def run(res: Results) -> dict:
    tests = gap_tests(res, 0.1)
    complete = len(tests) == len(res.etas)
    if tests:
        for row, rej in zip(tests, holm([r["p_value"] for r in tests])):
            row["significant_holm"] = bool(rej)
            row["significant_positive"] = bool(rej and row["estimate"] > 0)
    seeds = seed_check(res)
    if not complete or seeds["passes"] is None:
        verdict = "incomplete"
    elif all(r["significant_positive"] for r in tests) and seeds["passes"]:
        verdict = "supported"
    elif not any(r["significant_positive"] for r in tests):
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    return {"hypothesis": "H1", "beta": 0.1, "tests": tests, "seed_check": seeds, "verdict": verdict}
