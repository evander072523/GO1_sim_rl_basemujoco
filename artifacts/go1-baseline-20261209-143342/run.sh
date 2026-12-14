#!/usr/bin/env bash
set -u
cd /workspace/mujoco_playground || exit 1
run_root="$(cd -- "$(dirname -- "$0")" && pwd)"
export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest PYTHONUNBUFFERED=1
.venv/bin/train-jax-ppo \
    --env_name=Go1JoystickFlatTerrain --impl=jax --seed=0 --suffix=baseline \
    --num_timesteps=200000000 --num_envs=8192 --batch_size=256 --episode_length=1000 \
    --num_evals=10 --num_eval_envs=128 --use_tb \
    --logdir="$run_root"
status=$?
printf '%s\n' "$status" > "$run_root/exit-code.txt"
exit "$status"
