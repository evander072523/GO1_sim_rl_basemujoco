"""Replay one Go1 checkpoint with the original environment."""

import argparse
import json
from pathlib import Path
import time

from brax.training import checkpoint as brax_checkpoint
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint, networks
import jax
from ml_collections import ConfigDict
from mujoco_playground import registry
import numpy as np


def load_policy(checkpoint_dir):
    path = checkpoint_dir / "ppo_network_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    kwargs = config["network_factory_kwargs"]
    if "activation" in kwargs:
        kwargs["activation"] = brax_networks.ACTIVATION[kwargs["activation"]]
    for name in tuple(kwargs):
        # Brax 0.14.2 writes null for optional initializers, then looks up null on load.
        if name.endswith("kernel_init_fn"):
            if kwargs[name] is None:
                del kwargs[name]
            else:
                kwargs[name] = brax_networks.KERNEL_INITIALIZER[kwargs[name]]
    model = brax_checkpoint.get_network(ConfigDict(config), networks.make_ppo_networks)
    return networks.make_inference_fn(model)(checkpoint.load(checkpoint_dir), deterministic=True)


def replay(env, state, policy, steps, seed, on_step=None):
    policy = jax.jit(policy)
    step = jax.jit(env.step)
    errors = []
    rng = jax.random.PRNGKey(seed)

    for _ in range(steps):
        rng, action_rng = jax.random.split(rng)
        command = np.asarray(state.info["command"])
        action, _ = policy(state.obs, action_rng)
        state = step(state, action)
        velocity = np.asarray(env.get_local_linvel(state.data))[:2]
        yaw_rate = float(env.get_gyro(state.data)[2])
        errors.append(command - np.r_[velocity, yaw_rate])
        if on_step is not None:
            on_step(state.data)
        if bool(state.done):
            break

    errors = np.asarray(errors)
    if not np.isfinite(errors).all():
        raise RuntimeError("Non-finite tracking error during replay")
    return {
        "steps": len(errors),
        "terminated": bool(state.done),
        "vx_rmse_mps": float(np.sqrt(np.mean(errors[:, 0] ** 2))),
        "vy_rmse_mps": float(np.sqrt(np.mean(errors[:, 1] ** 2))),
        "yaw_rate_rmse_radps": float(np.sqrt(np.mean(errors[:, 2] ** 2))),
    }


def show_trajectory(model, trajectory, dt):
    import mujoco
    import mujoco.viewer

    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            # Go1's first joint is the free joint of its floating base.
            viewer.cam.trackbodyid = int(model.jnt_bodyid[0])
            viewer.cam.distance = 1.55
            viewer.cam.azimuth = 125
            viewer.cam.elevation = -22

        while viewer.is_running():
            for qpos, qvel, sim_time in trajectory:
                if not viewer.is_running():
                    return
                start = time.monotonic()
                with viewer.lock():
                    data.qpos[:] = qpos
                    data.qvel[:] = qvel
                    data.time = sim_time
                    mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(max(0.0, dt - (time.monotonic() - start)))
            time.sleep(1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Numbered Brax checkpoint directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--viewer", action="store_true", help="Loop the rollout in the MuJoCo viewer")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    checkpoint_dir = args.checkpoint.resolve()
    config_file = checkpoint_dir.parent / "config.json"
    if not config_file.is_file():
        parser.error(f"missing training environment config: {config_file}")
    config = ConfigDict(json.loads(config_file.read_text(encoding="utf-8")))
    env = registry.load("Go1JoystickFlatTerrain", config=config, config_overrides={"impl": "jax"})
    if args.viewer:
        print("Computing rollout on the selected JAX device. First-time compilation may take a moment.", flush=True)
    state = jax.jit(env.reset)(jax.random.PRNGKey(args.seed))
    policy = load_policy(checkpoint_dir)
    trajectory = []

    def capture(data):
        trajectory.append((np.asarray(data.qpos), np.asarray(data.qvel), float(data.time)))

    if args.viewer:
        capture(state.data)
    metrics = replay(env, state, policy, args.steps, args.seed + 1, capture if args.viewer else None)
    print(json.dumps({"seed": args.seed, **metrics}, indent=2), flush=True)
    if args.viewer:
        show_trajectory(env.mj_model, trajectory, env.dt)


if __name__ == "__main__":
    main()
