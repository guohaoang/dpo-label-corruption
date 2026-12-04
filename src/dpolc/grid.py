"""The pre-registered run grid, in tiers that each test one hypothesis.

  python -m dpolc.grid --config configs/base.yaml --tier 1 --dry-run   # list runs
  python -m dpolc.grid --config configs/base.yaml --tier 1             # prepare data if needed, then run
  python -m dpolc.grid --config configs/base.yaml --tier 1 2 3         # everything

Tier 1 (H1): DPO, beta=0.1, clean + 2 arms x 3 etas, plus seeds 1-2 at the middle eta.  11 runs
Tier 2 (H2): DPO, beta in {0.01, 1}, clean + 2 arms x 3 etas each.                    14 runs
Tier 3 (H3): cDPO and rDPO block B at beta=0.1, plus their seed replicates.           22 runs
Tier 5 (exploratory, added after the results): cDPO on clean data with eps in {0.2, 0.4},
  and rDPO at the top eta with the learning rate divided by 5 (both arms).              4 runs

With eps = eta = 0, the two cDPO/rDPO clean controls are the same objective as the DPO clean
run at beta=0.1 and seed 0 (identical data order and initialisation), so they are recorded as
aliases of that run rather than retrained. Runs that already have results are skipped.
"""

from __future__ import annotations

import argparse
import fnmatch
from dataclasses import dataclass
from pathlib import Path

from .config import add_config_args, load_config
from .train import RunSpec, run_dir

ARMS = ("random", "targeted")
BETAS = (0.01, 0.1, 1.0)
SEEDS_EXTRA = (1, 2)


@dataclass(frozen=True)
class GridRun:
    tier: int
    block: str
    spec: RunSpec
    alias_of: str | None = None


def grid(etas: list[float], extra_etas: list[float] = ()) -> list[GridRun]:
    """The pre-registered grid; ``extra_etas`` adds tier 4 (block B at extra flip rates, as the
    plan prescribes if rDPO diverges at the top rate, plus DPO at the same rates for comparison)."""
    mid = etas[len(etas) // 2]
    runs: list[GridRun] = []
    for beta in BETAS:                                   # Block A
        tier = 1 if beta == 0.1 else 2
        runs.append(GridRun(tier, "A", RunSpec("dpo", beta, "clean", 0.0)))
        runs += [GridRun(tier, "A", RunSpec("dpo", beta, arm, eta)) for arm in ARMS for eta in etas]
    dpo_clean = RunSpec("dpo", 0.1, "clean", 0.0).run_id
    for loss in ("cdpo", "rdpo"):                        # Block B
        runs.append(GridRun(3, "B", RunSpec(loss, 0.1, "clean", 0.0), alias_of=dpo_clean))
        runs += [GridRun(3, "B", RunSpec(loss, 0.1, arm, eta)) for arm in ARMS for eta in etas]
    for loss in ("dpo", "cdpo", "rdpo"):                 # Block C
        for seed in SEEDS_EXTRA:
            runs += [GridRun(1 if loss == "dpo" else 3, "C", RunSpec(loss, 0.1, arm, mid, seed)) for arm in ARMS]
    for eta in extra_etas:                               # Tier 4: added flip rates for block B
        runs += [GridRun(4, "B+", RunSpec(loss, 0.1, arm, eta)) for loss in ("cdpo", "rdpo", "dpo") for arm in ARMS]
    top = max(etas)
    runs += [GridRun(5, "X", RunSpec("cdpo", 0.1, "clean", 0.0, eps_set=e)) for e in (0.2, 0.4)]
    runs += [GridRun(5, "X", RunSpec("rdpo", 0.1, arm, top, lr_scale=0.2)) for arm in ARMS]
    return runs


def grid_from_meta(meta: dict) -> list[GridRun]:
    return grid(meta["etas"], meta.get("extra_etas", []))


def resolve(run_id: str, runs: list[GridRun]) -> str:
    """Map an aliased run id to the run whose results stand in for it."""
    for r in runs:
        if r.spec.run_id == run_id and r.alias_of:
            return r.alias_of
    return run_id


def parse_shard(text: str) -> tuple[int, int]:
    """Parse ``i/n`` (1-based) into (i, n)."""
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise ValueError(f"--shard must look like i/n, e.g. 2/4; got {text!r}") from None
    if not 1 <= i <= n:
        raise ValueError(f"--shard {text}: need 1 <= i <= n")
    return i, n


def shard(runs: list[GridRun], i: int, n: int) -> list[GridRun]:
    """Round-robin split of the trainable runs (aliases dropped), keeping grid order.

    Round-robin keeps each shard's mix of tiers and run lengths similar. Every machine must
    use the same --tier and --match options so that all shards split the same list.
    """
    trainable = [r for r in runs if not r.alias_of]
    return trainable[i - 1::n]


def ensure_prepared(cfg: dict) -> None:
    """Data, masks, reference cache and reference evaluation, each only if missing."""
    from . import corrupt, data, evaluate, ref_cache

    d = Path(cfg["paths"]["data"])
    if not (d / "train.parquet").exists():
        print("preparing data ...", flush=True)
        data.prepare(cfg)
    if not (d / "masks.npz").exists():
        import numpy as np

        from .config import save_json
        train = data.load_split(cfg, "train")
        masks, meta = corrupt.build_masks(train["len_chosen"].to_numpy(), train["len_rejected"].to_numpy(),
                                          cfg["corruption"]["etas"], cfg["corruption"]["seed"])
        np.savez_compressed(d / "masks.npz", **masks)
        save_json(meta, d / "masks.json")
        print(f"masks: |E|/N={meta['frac_E']:.3f} etas={meta['etas']}", flush=True)
    print("reference cache ...", flush=True)
    ref_cache.build(cfg)
    ref_metrics = Path(cfg["paths"]["results"]) / "reference" / "metrics.json"
    from .config import load_json
    if not ref_metrics.exists() or load_json(ref_metrics).get("max_new_tokens") != cfg["gen"]["max_new_tokens"]:
        evaluate.evaluate_reference(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--tier", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--match", nargs="+", default=None, help="Only run ids matching these glob patterns.")
    parser.add_argument("--shard", default=None,
                        help="Run only part i of n of the selected runs, e.g. --shard 2/4. "
                             "Use the same --tier/--match on every machine.")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Build data, masks, reference cache and reference metrics, then stop.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.sets)
    if args.prepare_only:
        ensure_prepared(cfg)
        return

    from .corrupt import load_masks
    try:
        meta = load_masks(cfg)[1]
    except FileNotFoundError:
        meta = {"etas": sorted(cfg["corruption"]["etas"])}
        if not args.dry_run:
            ensure_prepared(cfg)
            meta = load_masks(cfg)[1]
    runs = [r for r in grid_from_meta(meta) if r.tier in args.tier]
    if args.match:
        runs = [r for r in runs if any(fnmatch.fnmatch(r.spec.run_id, p) for p in args.match)]
    if args.shard:
        i, n = parse_shard(args.shard)
        runs = shard(runs, i, n)
        print(f"shard {i}/{n}: {len(runs)} runs")

    from .evaluate import results_dir
    for r in runs:
        done = (results_dir(cfg, r.spec.run_id) / "metrics.json").exists()
        status = f"alias of {r.alias_of}" if r.alias_of else ("done" if done else "todo")
        print(f"tier {r.tier} block {r.block}  {r.spec.run_id:32s} {status}")
    todo = [r for r in runs if not r.alias_of]
    print(f"{len(runs)} runs listed, {len(todo)} to train (aliases excluded)")
    if args.dry_run:
        return

    ensure_prepared(cfg)
    from .evaluate import evaluate
    from .train import train
    for r in todo:
        if (results_dir(cfg, r.spec.run_id) / "metrics.json").exists():
            continue
        if not (run_dir(cfg, r.spec) / "train_summary.json").exists():
            train(cfg, r.spec)
        m = evaluate(cfg, r.spec)
        print(f"[{r.spec.run_id}] S1={m['S1_accuracy']:.3f} drift={m['mean_drift_d']:+.3f} "
              f"KL={m['S4_kl_estimate']:.2f} cap={m['S5_cap_share']:.2%}", flush=True)
        if m["S5_cap_share"] > 0.2:
            print("WARNING: more than 20% of generations hit the cap. The plan says to raise "
                  "gen.max_new_tokens to 1024 for all runs.", flush=True)


if __name__ == "__main__":
    main()
