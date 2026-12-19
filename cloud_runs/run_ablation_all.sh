#!/usr/bin/env bash
set -euo pipefail

# Run Plan B ablation sequentially on a single cloud GPU (~25 min total on 4090/A100):
#   1) +Push      (pert_config.enable=true, velocity_kick=[0.0, 5.0])
#   2) +Push +DR  (+ --domain_randomization)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT_BASE="${OUT_BASE:-/workspace/go1_ablation_runs}"
TIMESTAMP="${TIMESTAMP:-$(date +%Y%m%d-%H%M%S)}"

PUSH_ROOT="${OUT_BASE}/go1-push-only-${TIMESTAMP}"
DR_ROOT="${OUT_BASE}/go1-push-dr-${TIMESTAMP}"

echo "[1/2] Starting +Push training -> ${PUSH_ROOT}"
RUN_ROOT="$PUSH_ROOT" TIMESTAMP="$TIMESTAMP" bash "${SCRIPT_DIR}/run_push_only.sh"

echo "[2/2] Starting +Push+DR training -> ${DR_ROOT}"
RUN_ROOT="$DR_ROOT" TIMESTAMP="$TIMESTAMP" bash "${SCRIPT_DIR}/run_push_dr.sh"

echo "Both Plan B ablation runs finished cleanly."
echo "  +Push    : ${PUSH_ROOT}"
echo "  +Push+DR : ${DR_ROOT}"
