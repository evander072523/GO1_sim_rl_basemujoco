#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime_dir="$HOME/.local/share/go1-locomotion-repro"
upstream="$runtime_dir/mujoco_playground"
menagerie="$upstream/mujoco_playground/external_deps/mujoco_menagerie"

mkdir -p "$runtime_dir"
if [[ ! -d "$upstream/.git" ]]; then
    git clone --branch v0.2.0 --depth 1 https://github.com/google-deepmind/mujoco_playground.git "$upstream"
fi
git -C "$upstream" rev-parse HEAD

if [[ ! -x "$runtime_dir/bootstrap/bin/uv" ]]; then
    python3 -m pip --isolated install --target "$runtime_dir/bootstrap" --no-cache-dir --disable-pip-version-check uv
fi
uv="$runtime_dir/bootstrap/bin/uv"
"$uv" --no-config sync --project "$upstream" --frozen --python /usr/bin/python3

# Match the upstream asset pin and fetch only the robot used in this project.
asset_revision=1b86ece576591213e2b666ebf59508454200ca97
if [[ ! -d "$menagerie/unitree_go1/assets" ]]; then
    git init -q "$menagerie"
    if ! git -C "$menagerie" remote get-url origin >/dev/null 2>&1; then
        git -C "$menagerie" remote add origin https://github.com/google-deepmind/mujoco_menagerie.git
    fi
    git -C "$menagerie" sparse-checkout set unitree_go1
    git -C "$menagerie" fetch --depth 1 --filter=blob:none origin "$asset_revision"
    git -C "$menagerie" checkout --detach FETCH_HEAD
fi
git -C "$menagerie" rev-parse HEAD

JAX_PLATFORMS=cpu "$upstream/.venv/bin/python" -Bu "$project_dir/smoke_local.py"
