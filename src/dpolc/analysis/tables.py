"""LaTeX tables for the manuscript, written from the analysis outputs (no hand-entered numbers).

  tab_h1.tex     targeted-minus-random drift gap at each eta (beta = 0.1, DPO)
  tab_cells.tex  every DPO cell of block A: Delta, S1-S5
  tab_h2.tex     least-squares coefficients for Delta
  tab_h3.tex     cDPO / rDPO minus DPO: clean accuracy (random flips) and Delta (targeted flips)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..grid import BETAS
from ..train import RunSpec
from .common import Results


def _ci(r: dict, digits: int = 3) -> str:
    f = f"{{:+.{digits}f}}"
    return f"{f.format(r['estimate'])} [{f.format(r['ci_low'])}, {f.format(r['ci_high'])}]"


def _p(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def h1_table(h1: dict, out: Path) -> None:
    rows = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
            r"$\eta$ & $\bar d_{\text{targeted}}-\bar d_{\text{random}}$ [95\% CI] & $p$ & Holm \\", r"\midrule"]
    for r in h1.get("tests", []):
        rows.append(f"{r['eta']:.2f} & {_ci(r)} & {_p(r['p_value'])} & {'reject' if r.get('significant_holm') else '--'} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    _write(out / "tab_h1.tex", rows)


def cells_table(res: Results, out: Path) -> None:
    rows = [r"\begin{tabular}{@{}llr rrrrrrr@{}}", r"\toprule",
            r"$\beta$ & arm & $\eta$ & $\bar d$ & $\Delta$ & S1 & S2 & S3 & S4 & S5 \\", r"\midrule"]
    for beta in BETAS:
        clean = RunSpec("dpo", beta, "clean", 0.0)
        if not res.has(clean):
            continue
        dc = float(np.mean(res.d(clean)))
        specs = [clean] + [RunSpec("dpo", beta, a, e) for a in ("random", "targeted") for e in res.etas]
        for s in specs:
            if not res.has(s):
                continue
            d = float(np.mean(res.d(s)))
            m = lambda k: res.metric(s, k)  # noqa: E731
            rows.append(f"{beta:g} & {s.arm} & {s.eta:.2f} & {d:+.3f} & {d - dc:+.3f} & {m('S1_accuracy'):.3f} & "
                        f"{m('S2_counter_bias_accuracy'):.3f} & {m('S3_spearman_margin_vs_length'):+.2f} & "
                        f"{m('S4_kl_estimate'):.2f} & {100 * m('S5_cap_share'):.1f}\\% \\\\")
        rows.append(r"\midrule")
    if rows[-1] == r"\midrule":
        rows.pop()
    rows += [r"\bottomrule", r"\end{tabular}"]
    _write(out / "tab_cells.tex", rows)


def h2_table(h2: dict, out: Path) -> None:
    names = {"intercept": "Intercept", "arm_targeted": "Targeted arm", "eta": r"$\eta$",
             "log10_beta": r"$\log_{10}\beta$", "arm_x_log10_beta": r"Targeted $\times\log_{10}\beta$"}
    rows = [r"\begin{tabular}{@{}lc@{}}", r"\toprule", r"Term & Coefficient [95\% CI] \\", r"\midrule"]
    for k, label in names.items():
        if k in h2.get("coefficients", {}):
            rows.append(f"{label} & {_ci(h2['coefficients'][k])} \\\\")
    if "gap_beta1" in h2:
        rows += [r"\midrule", f"Gap at $\\beta=1$ (mean over $\\eta$) & {_ci(h2['gap_beta1'])} \\\\"]
    rows += [r"\bottomrule", r"\end{tabular}"]
    _write(out / "tab_h2.tex", rows)


def h3_table(h3: dict, out: Path, name: str = "tab_h3.tex") -> None:
    rows = [r"\begin{tabular}{@{}llcc@{}}", r"\toprule",
            r"Loss & $\eta$ & $\Delta$S1, random flips [95\% CI] & $\Delta$drift, targeted flips [95\% CI] \\", r"\midrule"]
    a = {(r["loss"], r["eta"]): r for r in h3.get("part_a", {}).get("tests", [])}
    b = {(r["loss"], r["eta"]): r for r in h3.get("part_b", {}).get("tests", [])}
    for key in sorted(set(a) | set(b)):
        label = {"cdpo": "cDPO", "rdpo": "rDPO"}[key[0]]
        ca = _ci(a[key]) if key in a else "--"
        cb = _ci(b[key]) if key in b else "--"
        rows.append(f"{label} & {key[1]:.2f} & {ca} & {cb} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    _write(out / name, rows)


def robust_cells_table(res: Results, out: Path) -> None:
    """Every beta = 0.1 cell of DPO, cDPO and rDPO at seed 0, including any added flip rates."""
    etas = sorted(set(res.etas) | set(res.extra_etas))
    clean = RunSpec("dpo", 0.1, "clean", 0.0)
    if not res.has(clean):
        return
    dc = float(np.mean(res.d(clean)))
    rows = [r"\begin{tabular}{@{}llr rrrrr@{}}", r"\toprule",
            r"Loss & arm & $\eta$ & $\Delta$ & mean length & S1 & S3 & S5 \\", r"\midrule"]
    for loss in ("dpo", "cdpo", "rdpo"):
        for arm in ("random", "targeted"):
            for eta in etas:
                s = RunSpec(loss, 0.1, arm, eta)
                if not res.has(s):
                    continue
                m = lambda k: res.metric(s, k)  # noqa: E731
                rows.append(f"{ {'dpo': 'DPO', 'cdpo': 'cDPO', 'rdpo': 'rDPO'}[loss]} & {arm} & {eta:.2f} & "
                            f"{float(np.mean(res.d(s))) - dc:+.3f} & {m('mean_length'):.0f} & {m('S1_accuracy'):.3f} & "
                            f"{m('S3_spearman_margin_vs_length'):+.2f} & {100 * m('S5_cap_share'):.1f}\\% \\\\")
        rows.append(r"\midrule")
    rows.pop()
    rows += [r"\bottomrule", r"\end{tabular}"]
    _write(out / "tab_robust_cells.tex", rows)


def make_all(res: Results, results: dict, out: Path) -> None:
    h1_table(results["h1"], out)
    cells_table(res, out)
    h2_table(results["h2"], out)
    h3_table(results["h3"], out)
    if "h3_supp" in results:
        h3_table(results["h3_supp"], out, "tab_h3_supp.tex")
    robust_cells_table(res, out)
