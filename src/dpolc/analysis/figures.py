"""Paper figures, drawn only from saved results (no hand-entered numbers).

  fig_drift.pdf     excess drift Delta vs eta, one panel per beta, random vs targeted (DPO)
  fig_accuracy.pdf  clean accuracy S1 vs eta, same layout
  fig_robust.pdf    block B: S1 under random flips and Delta under targeted flips, per loss
Error bars are 95% paired-bootstrap intervals over prompts (drift) or held-out pairs (accuracy).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..grid import BETAS
from ..train import RunSpec
from .common import Results, boot_indices, paired_bootstrap

# Fixed categorical order: the colour follows the entity everywhere.
ARM_COLOR = {"random": "#257de0", "targeted": "#f47230"}
LOSS_COLOR = {"dpo": "#257de0", "cdpo": "#f47230", "rdpo": "#00b894"}
LOSS_MARKER = {"dpo": "o", "cdpo": "s", "rdpo": "^"}
LOSS_LABEL = {"dpo": "DPO", "cdpo": "cDPO", "rdpo": "rDPO"}
ARM_MARKER = {"random": "o", "targeted": "s"}
TEXT = "#1f1f1f"
GRID = "#e4e4e4"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _delta(res: Results, spec: RunSpec, clean: RunSpec):
    x = res.d(spec) - res.d(clean)
    return paired_bootstrap(x, boot_indices(len(x), n_boot=2000))


def _acc(res: Results, spec: RunSpec):
    x = (res.m(spec) > 0).astype(float)
    return paired_bootstrap(x, boot_indices(len(x), n_boot=2000))


def _errplot(ax, xs, stats, color, marker, label, offset=0.0):
    if not stats:
        return
    y = np.array([s["estimate"] for s in stats])
    lo = y - np.array([s["ci_low"] for s in stats])
    hi = np.array([s["ci_high"] for s in stats]) - y
    ax.errorbar(np.array(xs) + offset, y, yerr=[lo, hi], color=color, marker=marker, markersize=5,
                linewidth=2, capsize=0, elinewidth=1.2, label=label)


def _by_beta(res: Results, out: Path, kind: str) -> None:
    fig, axes = plt.subplots(1, len(BETAS), figsize=(7.0, 2.4), sharey=True)
    for ax, beta in zip(axes, BETAS):
        clean = RunSpec("dpo", beta, "clean", 0.0)
        for k, arm in enumerate(("random", "targeted")):
            xs, stats = [], []
            if kind == "accuracy" and res.has(clean):
                xs.append(0.0)
                stats.append(_acc(res, clean))
            for eta in res.etas:
                s = RunSpec("dpo", beta, arm, eta)
                if res.has(s) and (kind == "accuracy" or res.has(clean)):
                    xs.append(eta)
                    stats.append(_delta(res, s, clean) if kind == "drift" else _acc(res, s))
            _errplot(ax, xs, stats, ARM_COLOR[arm], ARM_MARKER[arm], arm, offset=(k - 0.5) * 0.008)
        if kind == "drift":
            ax.axhline(0, color="#9c9c9c", linewidth=0.8)
        ax.set_title(f"β = {beta:g}", fontsize=9, color=TEXT)
        ax.set_xlabel("flip rate η", fontsize=8, color=TEXT)
        _style(ax)
    axes[0].set_ylabel("excess drift Δ" if kind == "drift" else "clean accuracy S1", fontsize=8, color=TEXT)
    axes[-1].legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _robust(res: Results, out: Path) -> None:
    etas = sorted(set(res.etas) | set(res.extra_etas))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.4))
    clean = RunSpec("dpo", 0.1, "clean", 0.0)
    for k, loss in enumerate(("dpo", "cdpo", "rdpo")):
        off = (k - 1) * 0.008
        xs, st = [], []
        for eta in etas:
            s = RunSpec(loss, 0.1, "random", eta)
            if res.has(s):
                xs.append(eta)
                st.append(_acc(res, s))
        _errplot(a1, xs, st, LOSS_COLOR[loss], LOSS_MARKER[loss], LOSS_LABEL[loss], off)
        xs, st = [], []
        for eta in etas:
            s = RunSpec(loss, 0.1, "targeted", eta)
            if res.has(s) and res.has(clean):
                xs.append(eta)
                st.append(_delta(res, s, clean))
        _errplot(a2, xs, st, LOSS_COLOR[loss], LOSS_MARKER[loss], None, off)
    a1.set_title("random flips: clean accuracy S1", fontsize=9, color=TEXT)
    a2.set_title("targeted flips: excess drift Δ", fontsize=9, color=TEXT)
    a2.axhline(0, color="#9c9c9c", linewidth=0.8)
    for ax in (a1, a2):
        ax.set_xlabel("flip rate η (= ε)", fontsize=8, color=TEXT)
        _style(ax)
    a1.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def make_all(res: Results, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "fig_drift.pdf", out_dir / "fig_accuracy.pdf", out_dir / "fig_robust.pdf"]
    _by_beta(res, paths[0], "drift")
    _by_beta(res, paths[1], "accuracy")
    _robust(res, paths[2])
    return paths
