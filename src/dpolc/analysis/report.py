"""Run all confirmatory analyses and write tables and figures.

  python -m dpolc.analysis.report --config configs/base.yaml

Outputs under ``paths.results/analysis/``: h1.json, h2.json, h3.json, runs.csv (one row per
run with every metric) and the figures. Missing runs make a hypothesis "incomplete"
rather than failing, so this can be run on a partial grid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..config import add_config_args, load_config, load_json, save_json
from . import exploratory, figures, h1, h2, h3, tables
from .common import load_results


def divergence(cfg: dict) -> dict:
    """Largest |mean margin| and gradient norm in each run's training log. Gradient clipping keeps
    values finite, so behavioural divergence shows up as runaway margins rather than NaNs."""
    import json

    out = {}
    for f in sorted(Path(cfg["paths"]["runs"]).glob("*/train_log.jsonl")):
        logs = [json.loads(line) for line in open(f)]
        out[f.parent.name] = {"max_abs_margin": max(abs(x["margin"]) for x in logs),
                              "max_grad_norm": max(x["grad_norm"] for x in logs),
                              "final_loss": logs[-1]["loss"]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.sets)
    res = load_results(cfg)
    out = Path(cfg["paths"]["results"]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for run_id, m in res.metrics.items():
        rows.append({"run_id": run_id, **m["spec"], **{k: v for k, v in m.items() if not isinstance(v, dict)}})
    ref = Path(cfg["paths"]["results"]) / "reference" / "metrics.json"
    if ref.exists():
        rows.append({"run_id": "reference", **load_json(ref)})
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    print(f"{len(res.metrics)} evaluated runs -> {out / 'runs.csv'}")

    verdicts = {}
    for mod, name in ((h1, "h1"), (h2, "h2"), (h3, "h3")):
        r = mod.run(res)
        verdicts[name] = r
        save_json(r, out / f"{name}.json")
        print(f"{r['hypothesis']}: {r['verdict']}")
    if res.extra_etas:
        etas = sorted(set(res.etas[:-1]) | set(res.extra_etas))
        r = h3.run(res, etas)
        r["hypothesis"] = "H3 (supplementary, eta=0.3 replaces the diverged top level)"
        verdicts["h3_supp"] = r
        save_json(r, out / "h3_supplementary.json")
        print(f"{r['hypothesis']}: {r['verdict']}")
    verdicts["divergence"] = divergence(cfg)
    save_json(verdicts["divergence"], out / "divergence.json")
    ex = exploratory.run(res, verdicts["divergence"])
    if any(ex.get(k) for k in ("cdpo_clean", "rdpo_lowlr")):
        save_json(ex, out / "exploratory.json")
        exploratory.table(ex, out / "tab_exploratory.tex")
        print(f"exploratory controls: {'complete' if ex['complete'] else 'partial'}")
    tables.make_all(res, verdicts, out)
    if not args.no_figures:
        for p in figures.make_all(res, out):
            print(f"figure: {p}")


if __name__ == "__main__":
    main()
