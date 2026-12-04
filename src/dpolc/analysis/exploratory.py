"""Exploratory tier-5 controls, added after the confirmatory results (not pre-registered).

(1) cDPO on clean data with eps in {0.2, 0.4}: does label smoothing shorten outputs even without
    any flipped labels? Compared with clean DPO (same data order and initialisation).
    Also: the targeted-minus-random drift gap under cDPO versus under DPO at each eta.
(2) rDPO at the top eta with the learning rate divided by 5 (cancelling the 1/(1-2 eps) = 5
    scaling at eps = 0.4): is the divergence intrinsic or an artefact of the DPO-tuned rate?

Differences use the same paired bootstrap as the confirmatory tests.
"""

from __future__ import annotations

import numpy as np

from ..train import RunSpec
from .common import Results, boot_indices, paired_bootstrap


def _cell(res: Results, s: RunSpec, dc: float, div: dict) -> dict:
    m = lambda k: res.metric(s, k)  # noqa: E731
    out = {"run_id": s.run_id, "loss": s.loss, "arm": s.arm, "eta": s.eta, "eps": s.eps, "lr_scale": s.lr_scale,
           "delta": float(np.mean(res.d(s))) - dc, "mean_length": m("mean_length"), "S1": m("S1_accuracy"),
           "S3": m("S3_spearman_margin_vs_length"), "S5": m("S5_cap_share")}
    out.update({k: v for k, v in div.get(s.run_id, {}).items()})
    return out


def run(res: Results, div: dict) -> dict:
    clean = RunSpec("dpo", 0.1, "clean", 0.0)
    if not res.has(clean):
        return {"complete": False}
    dc = float(np.mean(res.d(clean)))
    out: dict = {"complete": True, "cdpo_clean": [], "rdpo_lowlr": [], "cells": []}

    out["cells"].append(_cell(res, clean, dc, div))
    for eps in (0.2, 0.4):
        s = RunSpec("cdpo", 0.1, "clean", 0.0, eps_set=eps)
        if not res.has(s):
            out["complete"] = False
            continue
        out["cells"].append(_cell(res, s, dc, div))
        x = res.d(s) - res.d(clean)
        r = paired_bootstrap(x, boot_indices(len(x)))
        a = (res.m(s) > 0).astype(float) - (res.m(clean) > 0).astype(float)
        ra = paired_bootstrap(a, boot_indices(len(a)))
        out["cdpo_clean"].append({"eps": eps, "drift_vs_dpo_clean": r, "S1_vs_dpo_clean": ra})

    # Is cDPO's drift reduction under targeted flips more than its uniform shortening? Compare the
    # targeted-minus-random gap under cDPO with the same gap under DPO (difference in differences).
    out["cdpo_gap_vs_dpo"] = []
    for eta in sorted(set(res.etas) | set(res.extra_etas)):
        sp = {(l, a): RunSpec(l, 0.1, a, eta) for l in ("cdpo", "dpo") for a in ("random", "targeted")}
        if all(res.has(v) for v in sp.values()):
            gc = res.d(sp["cdpo", "targeted"]) - res.d(sp["cdpo", "random"])
            gd = res.d(sp["dpo", "targeted"]) - res.d(sp["dpo", "random"])
            idx = boot_indices(len(gc))
            out["cdpo_gap_vs_dpo"].append({"eta": eta, "cdpo_gap": paired_bootstrap(gc, idx),
                                           "dpo_gap": paired_bootstrap(gd, idx),
                                           "difference": paired_bootstrap(gc - gd, idx)})

    top = max(res.etas)
    for arm in ("random", "targeted"):
        lo, hi = RunSpec("rdpo", 0.1, arm, top, lr_scale=0.2), RunSpec("rdpo", 0.1, arm, top)
        dpo = RunSpec("dpo", 0.1, arm, top)
        if not res.has(lo):
            out["complete"] = False
            continue
        for s in (hi, lo):
            if res.has(s):
                out["cells"].append(_cell(res, s, dc, div))
        x = res.d(lo) - res.d(dpo)
        out["rdpo_lowlr"].append({"arm": arm, "drift_vs_dpo": paired_bootstrap(x, boot_indices(len(x)))})
    lo_t, lo_r = (RunSpec("rdpo", 0.1, a, top, lr_scale=0.2) for a in ("targeted", "random"))
    if res.has(lo_t) and res.has(lo_r):
        x = res.d(lo_t) - res.d(lo_r)
        out["rdpo_lowlr_gap"] = paired_bootstrap(x, boot_indices(len(x)))
    return out


def table(ex: dict, path) -> None:
    from .tables import _write
    names = {"dpo": "DPO", "cdpo": "cDPO", "rdpo": "rDPO"}
    rows = [r"\begin{tabular}{@{}llrrr rrrrr@{}}", r"\toprule",
            r"Loss & arm & $\eta$ & $\varepsilon$ & lr & $\Delta$ & mean length & S1 & S5 & max $|\bar m|$ \\",
            r"\midrule"]
    for c in ex.get("cells", []):
        lr = "1" if c["lr_scale"] == 1 else f"{c['lr_scale']:g}"
        rows.append(f"{names[c['loss']]} & {c['arm']} & {c['eta']:.2f} & {c['eps']:.2f} & $\\times${lr} & "
                    f"{c['delta']:+.3f} & {c['mean_length']:.0f} & {c['S1']:.3f} & {100 * c['S5']:.1f}\\% & "
                    f"{c.get('max_abs_margin', float('nan')):.1f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    _write(path, rows)
