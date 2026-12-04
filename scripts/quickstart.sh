#!/usr/bin/env bash
# End-to-end check on a laptop: Qwen2.5-0.5B-Instruct, 200 training pairs, 3 short runs
# (clean, random and targeted at eta=0.2), then the analysis. Outputs go to quickstart/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
CFG="--config configs/quickstart.yaml"
$PY -m dpolc.grid $CFG --tier 1 --match 'dpo_b0.1_clean_*_s0' 'dpo_b0.1_*_e0.20_s0'
$PY -m dpolc.analysis.report $CFG
$PY - <<'PY'
import json, glob
for f in sorted(glob.glob("quickstart/runs/*/train_summary.json")):
    s = json.load(open(f))
    print(f"{s['run_id']}: init log-prob gap {s['init_logprob_gap']:.2e}, {s['train_seconds']:.0f}s, diverged={s['diverged']}")
PY
