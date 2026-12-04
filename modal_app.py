"""Run the experiment on Modal (one GPU type for every run, by default H100).

All state lives on the Modal volume ``dpolc``: prepared data, reference cache, LoRA adapters,
results and the Hugging Face model cache. Every relative ``paths.*`` setting is placed under
``/vol``, so local and Modal outputs have the same layout.

  modal run modal_app.py::smoke                                   # tiny end-to-end check (~$1)
  modal run modal_app.py::prepare                                 # data, masks, reference cache
  modal run modal_app.py::grid --tiers 1 --match "dpo_b0.1_clean_*"  # one timed clean run
  modal run modal_app.py::pilot                                   # learning-rate pilot, 3 GPUs
  modal run modal_app.py::grid --tiers 1,2,3                      # the full grid, 10 GPUs at a time
  modal run --detach modal_app.py::launch --tiers 1,2,3           # same, but survives this machine disconnecting
  modal run modal_app.py::status                                  # progress of a launched grid
  modal volume get dpolc results ./results                        # results back to this machine

Options for ``prepare`` and ``grid``:
  --config  extra config files, comma-separated, merged after configs/modal.yaml
  --sets    dotted overrides separated by ";" e.g. "train.lr=5e-5;paths.runs=pilot/runs"
Runs are idempotent: finished stages are skipped, so a preempted or re-submitted run resumes.
"""

from __future__ import annotations

from pathlib import Path

import modal

GPU = "H100"
MAX_GPUS = 10                      # Modal Starter plan limit
VOL_ROOT = "/vol"
PROJECT = "/root/project"
HERE = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers>=4.45", "peft>=0.13", "datasets", "accelerate", "pandas",
                 "pyarrow", "numpy", "scipy", "pyyaml", "matplotlib", "tqdm")
    .env({"HF_HOME": f"{VOL_ROOT}/hf", "PYTHONPATH": f"{PROJECT}/src", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(HERE / "configs", f"{PROJECT}/configs")
    .add_local_dir(HERE / "src", f"{PROJECT}/src")
)
vol = modal.Volume.from_name("dpolc", create_if_missing=True)
app = modal.App("dpo-label-corruption", image=image)
common = dict(gpu=GPU, volumes={VOL_ROOT: vol})


def _reload() -> None:
    """Refresh the volume view. A reused container can hold open files (memory-mapped weights),
    which makes reload fail; the mount is already current at container start, so carry on."""
    try:
        vol.reload()
    except RuntimeError as err:
        print(f"volume reload skipped: {err}")


def _cfg(config: str, sets: str) -> dict:
    """configs/base.yaml + configs/modal.yaml + extra files + overrides, with paths on the volume."""
    from dpolc.config import load_config

    files = [f"{PROJECT}/configs/modal.yaml"] + [f"{PROJECT}/{c.strip()}" for c in config.split(",") if c.strip()]
    cfg = load_config(files, [s.strip() for s in sets.split(";") if s.strip()])
    cfg["paths"] = {k: v if v.startswith("/") else f"{VOL_ROOT}/{v}" for k, v in cfg["paths"].items()}
    return cfg


@app.function(**common, timeout=3 * 3600, retries=2)
def prepare_remote(config: str = "", sets: str = "") -> dict:
    from dpolc.config import load_json
    from dpolc.grid import ensure_prepared

    vol.reload()
    cfg = _cfg(config, sets)
    ensure_prepared(cfg)
    vol.commit()
    return {"masks": load_json(Path(cfg["paths"]["data"]) / "masks.json"),
            "reference": load_json(Path(cfg["paths"]["results"]) / "reference" / "metrics.json")}


@app.function(volumes={VOL_ROOT: vol}, timeout=600)
def list_runs(config: str, sets: str, tiers: str, match: str) -> list[dict]:
    import fnmatch

    from dpolc.corrupt import load_masks
    from dpolc.evaluate import results_dir
    from dpolc.grid import grid_from_meta

    _reload()
    cfg = _cfg(config, sets)
    wanted = {int(t) for t in tiers.split(",") if t.strip()}
    patterns = [p.strip() for p in match.split(",") if p.strip()]
    out = []
    for r in grid_from_meta(load_masks(cfg)[1]):
        if r.tier not in wanted or r.alias_of:
            continue
        if patterns and not any(fnmatch.fnmatch(r.spec.run_id, p) for p in patterns):
            continue
        out.append({"run_id": r.spec.run_id, "tier": r.tier,
                    "done": (results_dir(cfg, r.spec.run_id) / "metrics.json").exists()})
    return sorted(out, key=lambda r: r["tier"])


@app.function(**common, timeout=4 * 3600, retries=2, max_containers=MAX_GPUS, single_use_containers=True)
def run_one(run_id: str, config: str = "", sets: str = "") -> dict:
    """Train and evaluate one run, skipping stages that already finished."""
    from dpolc.config import load_json
    from dpolc.corrupt import load_masks
    from dpolc.evaluate import evaluate, results_dir
    from dpolc.grid import grid_from_meta
    from dpolc.train import run_dir, train

    _reload()
    cfg = _cfg(config, sets)
    spec = next(r.spec for r in grid_from_meta(load_masks(cfg)[1]) if r.spec.run_id == run_id)
    metrics_path = results_dir(cfg, run_id) / "metrics.json"
    if metrics_path.exists():
        return load_json(metrics_path)
    if not (run_dir(cfg, spec) / "train_summary.json").exists():
        train(cfg, spec)
        vol.commit()
    metrics = evaluate(cfg, spec)
    summary = load_json(run_dir(cfg, spec) / "train_summary.json")
    metrics["train_seconds"] = summary["train_seconds"]
    metrics["peak_mem_gb"] = summary.get("peak_mem_gb")
    metrics["diverged"] = summary["diverged"]
    vol.commit()
    return metrics


@app.function(volumes={VOL_ROOT: vol}, timeout=24 * 3600, retries=1)
def orchestrate(tiers: str = "1,2,3", match: str = "", config: str = "", sets: str = "") -> dict:
    """Run a whole grid from inside Modal, so it does not depend on the launching machine.

    Started by ``launch`` with ``modal run --detach``. Writes a status file to
    ``<results>/grid_status.json`` on the volume when every run has finished or failed.
    """
    import datetime
    import json

    prepare_remote.remote(config, sets)
    runs = list_runs.remote(config, sets, tiers, match)
    todo = [r["run_id"] for r in runs if not r["done"]]
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    out = list(run_one.map(todo, kwargs={"config": config, "sets": sets}, return_exceptions=True))
    status = {"tiers": tiers, "match": match, "config": config, "sets": sets, "started": started,
              "finished": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "ok": [m["run_id"] for m in out if not isinstance(m, BaseException)],
              "failed": [{"run_id": r, "error": repr(m)} for r, m in zip(todo, out) if isinstance(m, BaseException)]}
    vol.reload()
    path = Path(_cfg(config, sets)["paths"]["results"]) / "grid_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2))
    vol.commit()
    return status


def _report(results: list) -> None:
    for m in results:
        if isinstance(m, BaseException):
            print(f"FAILED: {m!r}")
            continue
        extra = f" train {m['train_seconds'] / 60:.1f} min" if m.get("train_seconds") else ""
        print(f"{m['run_id']:32s} S1={m['S1_accuracy']:.3f} drift={m['mean_drift_d']:+.3f} "
              f"KL={m['S4_kl_estimate']:.2f} cap={m['S5_cap_share']:.1%}{extra}")
        if m["S5_cap_share"] > 0.2:
            print("  WARNING: over 20% of generations hit the cap; the plan says to raise it to 1,024 for all runs.")


def _prepare(config: str, sets: str) -> None:
    info = prepare_remote.remote(config, sets)
    m, r = info["masks"], info["reference"]
    print(f"N={m['n']}  |E|/N={m['frac_E']:.3f}  p0={m['p0_longer_wins']:.3f}  etas={m['etas']}")
    print(f"reference: S1(log-prob)={r['S1_accuracy']:.3f}  mean length={r['mean_length']:.0f}  "
          f"cap share={r['S5_cap_share']:.1%}")


def _grid(tiers: str, match: str, config: str, sets: str, dry_run: bool) -> None:
    if not dry_run:
        _prepare(config, sets)
    runs = list_runs.remote(config, sets, tiers, match)
    todo = [r["run_id"] for r in runs if not r["done"]]
    for r in runs:
        print(f"tier {r['tier']}  {r['run_id']:32s} {'done' if r['done'] else 'todo'}")
    print(f"{len(runs)} runs selected, {len(todo)} to run on up to {MAX_GPUS} x {GPU}")
    if dry_run or not todo:
        return
    _report(list(run_one.map(todo, kwargs={"config": config, "sets": sets}, return_exceptions=True)))


@app.local_entrypoint()
def prepare(config: str = "", sets: str = ""):
    _prepare(config, sets)


@app.local_entrypoint()
def grid(tiers: str = "1,2,3", match: str = "", config: str = "", sets: str = "", dry_run: bool = False):
    _grid(tiers, match, config, sets, dry_run)


@app.local_entrypoint()
def smoke():
    """Quickstart config end to end on Modal: 0.5B model, 200 pairs, 3 runs."""
    _grid("1", "dpo_b0.1_clean_*_s0,dpo_b0.1_*_e0.20_s0", "configs/quickstart.yaml", "", False)


@app.local_entrypoint()
def pilot(lrs: str = "5e-5,1e-4,2e-4"):
    """Learning-rate pilot: clean DPO at beta=0.1 on 2,000 pairs, one GPU per rate, in parallel."""
    config = "configs/pilot.yaml"
    _prepare(config, "")
    rates = [x.strip() for x in lrs.split(",") if x.strip()]
    sets = [f"train.lr={lr};paths.runs=pilot/lr{lr}/runs;paths.results=pilot/lr{lr}/results" for lr in rates]
    results = list(run_one.map(["dpo_b0.1_clean_e0.00_s0"] * len(rates), [config] * len(rates), sets,
                               return_exceptions=True))
    for lr, m in zip(rates, results):
        print(f"lr={lr}: ", end="")
        _report([m])


@app.local_entrypoint()
def launch(tiers: str = "1,2,3", match: str = "", config: str = "", sets: str = ""):
    """Start a grid that keeps running after this machine disconnects. Use with --detach:
    modal run --detach modal_app.py::launch --tiers 1,2,3"""
    call = orchestrate.spawn(tiers, match, config, sets)
    print(f"grid started on Modal (call {call.object_id}); check with: modal run modal_app.py::status")


@app.local_entrypoint()
def status(tiers: str = "1,2,3", match: str = "", config: str = "", sets: str = ""):
    """Which runs are done, and the last grid status file if there is one."""
    import json

    runs = list_runs.remote(config, sets, tiers, match)
    done = [r for r in runs if r["done"]]
    print(f"{len(done)}/{len(runs)} runs finished")
    for r in runs:
        print(f"tier {r['tier']}  {r['run_id']:32s} {'done' if r['done'] else 'todo'}")
    txt = read_status.remote(config, sets)
    if txt:
        st = json.loads(txt)
        print(f"last grid: started {st['started']}, finished {st['finished']}, "
              f"{len(st['ok'])} ok, {len(st['failed'])} failed")
        for f in st["failed"]:
            print(f"  FAILED {f['run_id']}: {f['error'][:200]}")


@app.function(volumes={VOL_ROOT: vol}, timeout=300)
def read_status(config: str = "", sets: str = "") -> str:
    vol.reload()
    path = Path(_cfg(config, sets)["paths"]["results"]) / "grid_status.json"
    return path.read_text() if path.exists() else ""
