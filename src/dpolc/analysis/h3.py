"""H3 (random-noise losses do not transfer): with eps = eta, cDPO and rDPO keep clean accuracy
at or above DPO under random flips, but do not reduce drift under targeted flips.

Pre-registered test: paired bootstrap differences against DPO (beta=0.1, seed 0) in block B.
  (a) S1(loss) - S1(DPO) under random flips, resampling held-out pairs.
  (b) Delta(loss) - Delta(DPO) under targeted flips, resampling generation prompts. All three
      losses share the same clean control (eps = 0), so this equals the difference in mean d.
A difference is significant when its 95% percentile interval excludes zero.

For each part: supported if neither loss is significantly lower than DPO at any eta;
refuted if either loss is significantly lower at two or more eta levels; otherwise inconclusive.
"""

from __future__ import annotations

import numpy as np

from ..train import RunSpec
from .common import Results, boot_indices, paired_bootstrap


def _part(res: Results, arm: str, kind: str, etas: list[float]) -> dict:
    rows = []
    for loss in ("cdpo", "rdpo"):
        for eta in etas:
            s, base = RunSpec(loss, 0.1, arm, eta), RunSpec("dpo", 0.1, arm, eta)
            if not (res.has(s) and res.has(base)):
                continue
            if kind == "accuracy":
                x = (res.m(s) > 0).astype(float) - (res.m(base) > 0).astype(float)
            else:
                x = res.d(s) - res.d(base)
            r = paired_bootstrap(x, boot_indices(len(x)))
            r.update({"loss": loss, "eta": eta, "significantly_lower": r["ci_high"] < 0})
            rows.append(r)
    expected = 2 * len(etas)
    if len(rows) < expected:
        verdict = "incomplete"
    else:
        lower = {loss: sum(r["significantly_lower"] for r in rows if r["loss"] == loss) for loss in ("cdpo", "rdpo")}
        if all(v == 0 for v in lower.values()):
            verdict = "supported"
        elif any(v >= 2 for v in lower.values()):
            verdict = "refuted"
        else:
            verdict = "inconclusive"
    return {"arm": arm, "outcome": kind, "tests": rows, "verdict": verdict}


def run(res: Results, etas: list[float] | None = None) -> dict:
    """``etas`` defaults to the pre-registered levels; the supplementary analysis passes the
    levels with eta = 0.3 in place of the top level where rDPO diverged."""
    etas = list(res.etas) if etas is None else etas
    a = _part(res, "random", "accuracy", etas)
    b = _part(res, "targeted", "drift", etas)
    verdicts = {a["verdict"], b["verdict"]}
    if "incomplete" in verdicts:
        verdict = "incomplete"
    elif verdicts == {"supported"}:
        verdict = "supported"
    elif "refuted" in verdicts:
        verdict = "refuted (part " + ",".join(p for p, v in (("a", a), ("b", b)) if v["verdict"] == "refuted") + ")"
    else:
        verdict = "inconclusive"
    return {"hypothesis": "H3", "etas": etas, "part_a": a, "part_b": b, "verdict": verdict}
