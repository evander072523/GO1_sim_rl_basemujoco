#!/usr/bin/env bash
set -euo pipefail

# Experiment 1 (+Push): strictly paired with baseline (200M steps, seed=0),
# enabling training-time external velocity kicks [0.0, 5.0] (~0-1.59 m/s impulse).

PLAYGROUND_DIR="${PLAYGROUND_DIR:-/workspace/mujoco_playground}"
TIMESTAMP="${TIMESTAMP:-$(date +%Y%m%d-%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-$(pwd)/go1-push-only-${TIMESTAMP}}"
SEED="${SEED:-0}"
NUM_TIMESTEPS="${NUM_TIMESTEPS:-200000000}"
NUM_ENVS="${NUM_ENVS:-8192}"
BATCH_SIZE="${BATCH_SIZE:-256}"
EPISODE_LENGTH="${EPISODE_LENGTH:-1000}"
NUM_EVALS="${NUM_EVALS:-10}"
NUM_EVAL_ENVS="${NUM_EVAL_ENVS:-128}"
PERT_OVERRIDES='{"pert_config.enable": true, "pert_config.velocity_kick": [0.0, 5.0]}'

mkdir -p "$RUN_ROOT"
cd "$PLAYGROUND_DIR"

export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}"
export JAX_DEFAULT_MATMUL_PRECISION="${JAX_DEFAULT_MATMUL_PRECISION:-highest}"
export PYTHONUNBUFFERED=1

{
  echo "experiment=push_only"
  echo "timestamp=${TIMESTAMP}"
  echo "playground_dir=${PLAYGROUND_DIR}"
  echo "git_head=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "pert_overrides=${PERT_OVERRIDES}"
  echo "domain_randomization=false"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
} > "$RUN_ROOT/run_meta.txt"

set +e
.venv/bin/train-jax-ppo \
  --env_name=Go1JoystickFlatTerrain \
  --impl=jax \
  --seed="$SEED" \
  --suffix=push_only \
  --num_timesteps="$NUM_TIMESTEPS" \
  --num_envs="$NUM_ENVS" \
  --batch_size="$BATCH_SIZE" \
  --episode_length="$EPISODE_LENGTH" \
  --num_evals="$NUM_EVALS" \
  --num_eval_envs="$NUM_EVAL_ENVS" \
  --playground_config_overrides="$PERT_OVERRIDES" \
  --num_videos=0 \
  --use_tb \
  --logdir="$RUN_ROOT" \
  2>&1 | tee "$RUN_ROOT/train.log"
status=${PIPESTATUS[0]}
set -e

printf '%s\n' "$status" > "$RUN_ROOT/exit-code.txt"
exit "$status"
