#!/usr/bin/env bash
# Learning-rate pilot: clean DPO at beta=0.1 on 2,000 pairs for each candidate rate.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
for lr in 5e-5 1e-4 2e-4; do
  CFG="--config configs/pilot.yaml --set train.lr=$lr --set paths.runs=pilot/lr$lr/runs --set paths.results=pilot/lr$lr/results"
  $PY -m dpolc.grid $CFG --tier 1 --match 'dpo_b0.1_clean_*_s0'
  echo "lr=$lr: $(cat pilot/lr$lr/results/dpo_b0.1_clean_e0.00_s0/metrics.json | $PY -c 'import json,sys; m=json.load(sys.stdin); print("S1", round(m["S1_accuracy"],4), "drift", round(m["mean_drift_d"],3))')"
done
