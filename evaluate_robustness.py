"""Run reproducible push and floor-friction robustness tests for Go1."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import jax
import jax.numpy as jnp
from ml_collections import ConfigDict
from mujoco_playground import registry
import numpy as np

from evaluate_fixed_commands import COMMANDS, DEFAULT_CHECKPOINT, set_fixed_command
from replay_local import load_policy


PUSH_COMMANDS = ["stand", "forward", "lateral", "combined"]
FRICTION_COMMANDS = ["forward", "lateral", "combined"]
SEEDS = [0, 1, 2]
DELTA_VS = [0.5, 1.0, 1.5, 2.0, 2.5]
FRICTIONS = [0.15, 0.25, 0.4, 0.6, 1.0]
PUSH_START_STEP = 150
PUSH_STEPS = 10
WINDOW = 15
HOLD_STEPS = 15
TOLERANCE = np.array([0.15, 0.15, 0.15])
DEFAULT_RESULTS = Path(__file__).resolve().parent / "eval_results/baseline_robustness"


def load_environment(checkpoint):
    config_path = checkpoint.parent / "config.json"
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    trained_perturbation_enabled = bool(
        raw_config.get("pert_config", {}).get("enable", False)
    )
    config = ConfigDict(raw_config)
    env = registry.load(
        "Go1JoystickFlatTerrain",
        config=config,
        config_overrides={"impl": "jax", "pert_config.enable": False},
    )
    if bool(env._config.pert_config.enable):
        raise RuntimeError("评测要求 eval pert_config.enable == False")
    return env, trained_perturbation_enabled


def horizontal_left_direction(env, state):
    rotation = np.asarray(state.data.xmat[env._torso_body_id]).reshape(3, 3)
    direction = rotation[:, 1].copy()
    direction[2] = 0.0
    norm = np.linalg.norm(direction)
    if norm < 1e-8:
        raise RuntimeError("机身 +y 方向投影到水平面后长度过小")
    return direction / norm


def pulse_forces(mass, delta_v, dt):
    duration = PUSH_STEPS * dt
    forces = np.array([
        0.5 * np.pi * np.sin(np.pi * (k + 0.5) / PUSH_STEPS)
        * mass * delta_v / duration
        for k in range(PUSH_STEPS)
    ])
    return forces


def smooth_errors(errors, window=WINDOW):
    """Causal moving average with truncated, renormalized episode-start windows."""
    errors = np.asarray(errors, dtype=np.float64)
    result = np.empty_like(errors)
    for index in range(len(errors)):
        start = max(0, index - window + 1)
        result[index] = np.mean(errors[start:index + 1], axis=0)
    return result


def push_recovery_time(rows, dt, terminated):
    if terminated:
        return None
    errors = np.array([[r["error_vx"], r["error_vy"], r["error_yaw"]] for r in rows])
    averaged = smooth_errors(errors)
    first_full_post_push_window = PUSH_START_STEP + PUSH_STEPS + WINDOW - 1
    for start in range(first_full_post_push_window, len(rows) - HOLD_STEPS + 1):
        if np.all(np.abs(averaged[start:start + HOLD_STEPS]) <= TOLERANCE):
            return (start - (PUSH_START_STEP + PUSH_STEPS)) * dt
    return None


def run_push_episode(env, policy, command_name, delta_v, seed, steps, reset_fn, step_fn):
    dt = float(env.dt)
    state = set_fixed_command(env, reset_fn(jax.random.PRNGKey(seed)), COMMANDS[command_name])
    rng = jax.random.PRNGKey(seed + 1)
    direction = None
    forces = pulse_forces(float(env._torso_mass), delta_v, dt)
    rows = []
    previous_action = None
    zero_verified = False

    for step_index in range(steps):
        if step_index == PUSH_START_STEP:
            direction = horizontal_left_direction(env, state)
        applied = np.zeros((env.mjx_model.nbody, 6), dtype=np.float32)
        if PUSH_START_STEP <= step_index < PUSH_START_STEP + PUSH_STEPS:
            k = step_index - PUSH_START_STEP
            applied[env._torso_body_id, :3] = direction * forces[k]
        state = state.replace(data=state.data.replace(xfrc_applied=jnp.asarray(applied)))
        if step_index >= PUSH_START_STEP + PUSH_STEPS:
            if np.any(np.asarray(state.data.xfrc_applied) != 0):
                raise AssertionError(f"xfrc_applied 未在 step={step_index} 清零")
            zero_verified = True

        rng, action_rng = jax.random.split(rng)
        action, _ = policy(state.obs, action_rng)
        action = np.asarray(action, dtype=np.float32)
        state = step_fn(state, action)
        local_velocity = np.asarray(env.get_local_linvel(state.data), dtype=np.float32)
        actual = np.array([local_velocity[0], local_velocity[1], np.asarray(env.get_gyro(state.data))[2]])
        command = COMMANDS[command_name]
        torque = np.asarray(state.data.actuator_force)
        action_rate = 0.0 if previous_action is None else float(np.sqrt(np.mean((action - previous_action) ** 2)))
        tilt = float(np.degrees(np.arccos(np.clip(np.asarray(env.get_upvector(state.data))[2], -1.0, 1.0))))
        rows.append({
            "command_name": command_name, "seed": seed, "delta_v_mps": delta_v,
            "step": step_index, "time_s": (step_index + 1) * dt,
            "command_vx": float(command[0]), "command_vy": float(command[1]), "command_yaw": float(command[2]),
            "actual_vx": float(actual[0]), "actual_vy": float(actual[1]), "actual_yaw": float(actual[2]),
            "error_vx": float(actual[0] - command[0]), "error_vy": float(actual[1] - command[1]), "error_yaw": float(actual[2] - command[2]),
            "tilt_deg": tilt, "push_force_x_n": float(applied[env._torso_body_id, 0]), "push_force_y_n": float(applied[env._torso_body_id, 1]),
            "terminated": bool(state.done),
        })
        previous_action = action
        if bool(state.done):
            break
        state = set_fixed_command(env, state, command)

    post_push = [row for row in rows if row["step"] >= PUSH_START_STEP]
    recovery = push_recovery_time(rows, dt, bool(state.done))
    return rows, {
        "command_name": command_name, "delta_v_mps": delta_v, "seed": seed,
        "steps": len(rows), "survived": not bool(state.done), "survival_time_s": len(rows) * dt,
        "recovered": recovery is not None, "recovery_time_s": recovery,
        "peak_tilt_after_push_deg": None if not post_push else max(row["tilt_deg"] for row in post_push),
        "peak_vy_error_mps": None if not post_push else max(abs(row["error_vy"]) for row in post_push),
        "push_direction_world_xy": None if direction is None else direction.tolist(),
        "xfrc_zero_verified_after_step_160": zero_verified,
    }


def run_friction_episode(env, policy, command_name, friction, seed, steps, reset_fn, step_fn):
    state = set_fixed_command(env, reset_fn(jax.random.PRNGKey(seed)), COMMANDS[command_name])
    rng = jax.random.PRNGKey(seed + 1)
    rows = []
    previous_action = None
    for step_index in range(steps):
        rng, action_rng = jax.random.split(rng)
        action, _ = policy(state.obs, action_rng)
        action = np.asarray(action, dtype=np.float32)
        state = step_fn(state, action)
        local = np.asarray(env.get_local_linvel(state.data))
        actual = [float(local[0]), float(local[1]), float(np.asarray(env.get_gyro(state.data))[2])]
        command = COMMANDS[command_name]
        action_rate = 0.0 if previous_action is None else float(np.sqrt(np.mean((action - previous_action) ** 2)))
        tilt = float(np.degrees(np.arccos(np.clip(np.asarray(env.get_upvector(state.data))[2], -1.0, 1.0))))
        contact_data = state.data._impl.contact
        contact_geom = np.asarray(contact_data.geom)
        if contact_geom.size and contact_geom.ndim == 2:
            floor_contacts = np.any(contact_geom == env._floor_geom_id, axis=1)
            active_friction = np.asarray(contact_data.friction)[floor_contacts, 0]
            contact_friction = float(np.min(active_friction)) if active_friction.size else float(env.mjx_model.geom_friction[env._floor_geom_id, 0])
        else:
            contact_friction = float(env.mjx_model.geom_friction[env._floor_geom_id, 0])
        feet_velocity = np.asarray(state.data.sensordata[env._foot_linvel_sensor_adr])
        feet_speed = np.linalg.norm(feet_velocity[..., :2], axis=-1)
        foot_contact = np.asarray([state.data.sensordata[env._mj_model.sensor_adr[sensor_id]] > 0 for sensor_id in env._feet_floor_found_sensor])
        foot_speed = float(np.max(feet_speed[foot_contact])) if np.any(foot_contact) else 0.0
        rows.append({"command_name": command_name, "seed": seed, "friction": friction,
                     "step": step_index, "time_s": (step_index + 1) * float(env.dt),
                     "command_vx": float(command[0]), "command_vy": float(command[1]), "command_yaw": float(command[2]),
                     "actual_vx": actual[0], "actual_vy": actual[1], "actual_yaw": actual[2],
                     "error_vx": actual[0] - float(command[0]), "error_vy": actual[1] - float(command[1]), "error_yaw": actual[2] - float(command[2]),
                     "tilt_deg": tilt, "action_rate_rms": action_rate,
                     "max_contact_horizontal_speed_mps": foot_speed,
                     "min_active_contact_friction": contact_friction, "terminated": bool(state.done)})
        previous_action = action
        if bool(state.done):
            break
        state = set_fixed_command(env, state, command)
    warmup_start = min(25, len(rows) - 1)
    measured = np.array([[r["error_vx"], r["error_vy"], r["error_yaw"]] for r in rows[warmup_start:]])
    summary = {"command_name": command_name, "friction": friction, "seed": seed,
               "steps": len(rows), "survived": not bool(state.done), "survival_time_s": len(rows) * float(env.dt),
               "vx_rmse_mps": float(np.sqrt(np.mean(measured[:, 0] ** 2))),
               "vy_rmse_mps": float(np.sqrt(np.mean(measured[:, 1] ** 2))),
               "yaw_rmse_radps": float(np.sqrt(np.mean(measured[:, 2] ** 2))),
               "max_tilt_deg": max(r["tilt_deg"] for r in rows),
               "max_contact_horizontal_speed_mps": max(r["max_contact_horizontal_speed_mps"] for r in rows),
               "min_active_contact_friction": min(r["min_active_contact_friction"] for r in rows),
               "action_rate_rms": float(np.sqrt(np.mean([r["action_rate_rms"] ** 2 for r in rows])))}
    return rows, summary


def aggregate(items, parameter_name):
    groups = defaultdict(list)
    for item in items:
        groups[(item[parameter_name], item["command_name"])].append(item)
    results = []
    for (parameter, command), episodes in sorted(groups.items()):
        row = {parameter_name: parameter, "command_name": command, "num_episodes": len(episodes),
               "survival_rate": float(np.mean([ep["survived"] for ep in episodes]))}
        if parameter_name == "delta_v_mps":
            recovered = [ep["recovery_time_s"] for ep in episodes if ep["recovery_time_s"] is not None]
            tilts = [ep["peak_tilt_after_push_deg"] for ep in episodes if ep["peak_tilt_after_push_deg"] is not None]
            vy_errs = [ep["peak_vy_error_mps"] for ep in episodes if ep["peak_vy_error_mps"] is not None]
            row.update(recovered_rate=len(recovered) / len(episodes), unrecovered_count=len(episodes) - len(recovered),
                       recovery_time_mean_s=None if not recovered else float(np.mean(recovered)),
                       recovery_time_std_s=None if not recovered else float(np.std(recovered)),
                       peak_tilt_after_push_deg_mean=None if not tilts else float(np.mean(tilts)),
                       peak_vy_error_mps_mean=None if not vy_errs else float(np.mean(vy_errs)))
        else:
            for key in ("vx_rmse_mps", "vy_rmse_mps", "yaw_rmse_radps", "max_tilt_deg", "action_rate_rms"):
                row[key + "_mean"] = float(np.mean([ep[key] for ep in episodes]))
                row[key + "_std"] = float(np.std([ep[key] for ep in episodes]))
        results.append(row)
    return results


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--experiment", choices=["both", "push", "friction"], default="both")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--push-commands", nargs="+", choices=sorted(COMMANDS), default=PUSH_COMMANDS)
    parser.add_argument("--friction-commands", nargs="+", choices=sorted(COMMANDS), default=FRICTION_COMMANDS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--delta-vs", nargs="+", type=float, default=DELTA_VS)
    parser.add_argument("--frictions", nargs="+", type=float, default=FRICTIONS)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    env, trained_perturbation_enabled = load_environment(checkpoint)
    policy = jax.jit(load_policy(checkpoint))
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_metadata = {
        "checkpoint": str(checkpoint),
        "dt_s": float(env.dt),
        "steps_per_episode": args.steps,
        "seeds": args.seeds,
        "trained_perturbation_enabled": trained_perturbation_enabled,
        "eval_perturbation_enabled": bool(env._config.pert_config.enable),
        "perturbation_enabled": bool(env._config.pert_config.enable),
        "torso_mass_kg": float(env._torso_mass),
    }

    if args.experiment in ("both", "push"):
        episodes, trace_rows = [], []
        for delta_v in args.delta_vs:
            for command_name in args.push_commands:
                for seed in args.seeds:
                    rows, summary = run_push_episode(env, policy, command_name, delta_v, seed, args.steps, reset_fn, step_fn)
                    episodes.append(summary)
                    if seed == args.seeds[0]:
                        trace_rows.extend(rows)
        dt = float(env.dt)
        force_metadata = {str(dv): {"impulse_ns": float(env._torso_mass * dv),
                                    "discrete_pulse_impulse_ns": float(np.sum(pulse_forces(float(env._torso_mass), dv, dt)) * dt),
                                    "peak_force_n": float(np.max(pulse_forces(float(env._torso_mass), dv, dt)))}
                          for dv in args.delta_vs}
        push_data = {**base_metadata, "commands": args.push_commands, "delta_v_mps": args.delta_vs,
                     "push_start_step": PUSH_START_STEP, "push_steps": PUSH_STEPS, "push_duration_s": PUSH_STEPS * dt,
                     "recovery_smoothing": {"window_steps": WINDOW, "window_s": WINDOW * dt,
                     "definition": "causal trailing moving average, truncated and renormalized at episode start"},
                     "hold_steps": HOLD_STEPS, "recovery_tolerances": TOLERANCE.tolist(),
                     "theoretical_push_by_delta_v": force_metadata, "episodes": episodes,
                     "aggregate": aggregate(episodes, "delta_v_mps"),
                     "force_zero_assertion": "xfrc_applied verified zero from step 160 onward before each step"}
        (args.output_dir / "push_summary.json").write_text(json.dumps(push_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_csv(args.output_dir / "push_trace_seed0.csv", trace_rows)

    if args.experiment in ("both", "friction"):
        original = float(np.asarray(env.mj_model.geom_friction[env._floor_geom_id, 0]))
        episodes = []
        for friction in args.frictions:
            env.mj_model.geom_friction[env._floor_geom_id, 0] = friction
            from mujoco import mjx
            env._mjx_model = mjx.put_model(env.mj_model, impl=env._config.impl)
            actual_friction = float(np.asarray(env.mjx_model.geom_friction[env._floor_geom_id, 0]))
            if not np.isclose(actual_friction, friction):
                raise AssertionError(f"friction {friction} 未生效，读回 {actual_friction}")
            print(f"摩擦系数配置 {friction:.2f}，MJX 读回 {actual_friction:.2f}", flush=True)
            reset_fn, step_fn = jax.jit(env.reset), jax.jit(env.step)
            for command_name in args.friction_commands:
                for seed in args.seeds:
                    _, summary = run_friction_episode(env, policy, command_name, friction, seed, args.steps, reset_fn, step_fn)
                    episodes.append(summary)
        friction_data = {**base_metadata, "commands": args.friction_commands, "friction_levels": args.frictions,
                         "xml_default_floor_friction": original, "episodes": episodes,
                         "contact_friction_verified": all(np.isclose(ep["min_active_contact_friction"], ep["friction"]) for ep in episodes),
                         "aggregate": aggregate(episodes, "friction")}
        (args.output_dir / "friction_summary.json").write_text(json.dumps(friction_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
