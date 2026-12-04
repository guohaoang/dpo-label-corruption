#!/usr/bin/env bash
# Full grid on the GPU machine, tier by tier, so each finished tier tests one hypothesis.
# Usage: scripts/run_grid.sh [tiers...]   (default: 1 2 3). Safe to re-run: finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
TIERS=${*:-1 2 3}
mkdir -p logs
for t in $TIERS; do
  $PY -m dpolc.grid --config configs/base.yaml --tier "$t" 2>&1 | tee -a "logs/tier$t.log"
  $PY -m dpolc.analysis.report --config configs/base.yaml 2>&1 | tee -a logs/analysis.log
done
