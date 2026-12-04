"""H2 (regularisation is not selective): raising beta reduces drift in both arms, but the
targeted-minus-random gap persists at the largest beta.

Pre-registered test: least squares of excess drift Delta on arm, eta, log10(beta) and
arm x log10(beta) over the 18 corrupted cells of block A (DPO), with bootstrap intervals
(prompts resampled; every cell's Delta and the fit recomputed per draw).
Delta(cell) = mean d(cell) - mean d(clean run at the same beta).

Supported: the log10(beta) coefficient's interval lies below zero AND the targeted-minus-random
gap at beta=1 (averaged over the eta levels, paired bootstrap as in H1) is significantly positive.
Refuted: the coefficient's interval includes zero or lies above it, or the gap's interval at
beta=1 includes zero. (The two rules, as pre-registered, leave no inconclusive region.)
Coding: arm = 1 for targeted, 0 for random, so the log10(beta) coefficient is the slope in the
random arm and the interaction is the extra slope in the targeted arm.
"""

from __future__ import annotations

import numpy as np

from ..grid import BETAS
from ..train import RunSpec
from .common import ALPHA, Results, boot_indices, paired_bootstrap, summarize

TERMS = ["intercept", "arm_targeted", "eta", "log10_beta", "arm_x_log10_beta"]


def _cells(res: Results):
    cells = []
    for beta in BETAS:
        clean = RunSpec("dpo", beta, "clean", 0.0)
        for arm in ("random", "targeted"):
            for eta in res.etas:
                spec = RunSpec("dpo", beta, arm, eta)
                if res.has(spec) and res.has(clean):
                    cells.append((beta, arm, eta, res.d(spec) - res.d(clean)))
    return cells


def _design(cells) -> np.ndarray:
    X = []
    for beta, arm, eta, _ in cells:
        a, lb = float(arm == "targeted"), float(np.log10(beta))
        X.append([1.0, a, eta, lb, a * lb])
    return np.array(X)


def run(res: Results) -> dict:
    cells = _cells(res)
    expected = len(BETAS) * 2 * len(res.etas)
    out = {"hypothesis": "H2", "n_cells": len(cells), "expected_cells": expected}
    if len(cells) < expected:
        out["verdict"] = "incomplete"
        return out
    X = _design(cells)
    D = np.stack([c[3] for c in cells])               # cells x prompts: Delta_j per prompt
    idx = boot_indices(D.shape[1])
    pinv = np.linalg.pinv(X)
    coef = pinv @ D.mean(axis=1)
    boot = np.stack([pinv @ D[:, b].mean(axis=1) for b in idx])  # n_boot x terms
    out["coefficients"] = {t: summarize(float(coef[k]), boot[:, k]) for k, t in enumerate(TERMS)}
    out["cells"] = [{"beta": b, "arm": a, "eta": e, "Delta": float(x.mean())} for b, a, e, x in cells]

    gaps = [res.d(RunSpec("dpo", 1.0, "targeted", e)) - res.d(RunSpec("dpo", 1.0, "random", e)) for e in res.etas]
    gap = np.mean(gaps, axis=0)
    out["gap_beta1"] = paired_bootstrap(gap, idx)
    lb = out["coefficients"]["log10_beta"]
    coef_ok = lb["ci_high"] < 0
    gap_ok = out["gap_beta1"]["ci_low"] > 0
    out["verdict"] = "supported" if (coef_ok and gap_ok) else "refuted"
    out["alpha"] = ALPHA
    return out
