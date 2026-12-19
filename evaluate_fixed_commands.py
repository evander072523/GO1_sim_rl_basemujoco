"""固定速度指令评测 Go1 策略，并计算可解释的控制指标。

这个脚本只负责评测，不会更新 checkpoint。默认测试五类固定指令。
每个控制步都会保存目标速度、实际速度、动作变化、姿态倾角和力矩，
最后计算跟踪、稳定性、平滑性和能耗代理指标。
"""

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

from replay_local import load_policy


# 速度指令在 Go1 机身坐标系中表达。
# 顺序是 [前向速度 vx (m/s), 横向速度 vy (m/s), 偏航角速度 (rad/s)]。
COMMANDS = {
    "stand": np.array([0.0, 0.0, 0.0], dtype=np.float32),
    "forward": np.array([0.8, 0.0, 0.0], dtype=np.float32),
    "lateral": np.array([0.0, 0.4, 0.0], dtype=np.float32),
    "turn": np.array([0.0, 0.0, 0.6], dtype=np.float32),
    "combined": np.array([0.8, -0.3, 0.4], dtype=np.float32),
}

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent
    / "artifacts/go1-baseline-20261209-143342"
    / "Go1JoystickFlatTerrain-20261209-143348-baseline"
    / "checkpoints/000206438400"
)


def set_fixed_command(env, state, command):
    """同时修改奖励状态和 Actor 观测中的 command。

    Go1 环境会在 step() 末尾随机更新 command。每次 step() 返回后
    都调用本函数，保证下一步仍然使用同一个固定目标。
    """
    info = dict(state.info)
    info["command"] = jnp.asarray(command, dtype=jnp.float32)

    # 设成很大的正数，阻止环境在评测期间自动切换 command。
    info["steps_until_next_cmd"] = jnp.asarray(
        np.iinfo(np.int32).max,
        dtype=jnp.int32,
    )

    # _get_obs() 会把 command 写进 Actor 的 48 维 state，
    # 同时更新训练时 Critic 使用的 privileged_state。
    obs = env._get_obs(state.data, info)
    return state.replace(info=info, obs=obs)


def scalar(value):
    """把 NumPy 标量转换成可以写入 JSON 的 Python float。"""
    return float(value)


def compute_settling_time(
    errors,
    dt,
    velocity_tolerance,
    yaw_tolerance,
    hold_steps,
):
    """寻找首次连续满足各方向误差阈值的时间。

    vx、vy 的单位是 m/s，使用 velocity_tolerance。
    yaw 的单位是 rad/s，使用 yaw_tolerance。
    """
    if len(errors) < hold_steps:
        return None

    tolerance = np.array(
        [velocity_tolerance, velocity_tolerance, yaw_tolerance],
        dtype=np.float64,
    )
    within_tolerance = np.all(np.abs(errors) <= tolerance, axis=1)
    last_start = len(within_tolerance) - hold_steps + 1
    for start in range(last_start):
        if np.all(within_tolerance[start : start + hold_steps]):
            return scalar(start * dt)
    return None


def summarize_episode(
    rows,
    dt,
    warmup_steps,
    velocity_tolerance,
    yaw_tolerance,
    hold_steps,
    terminated,
):
    """从逐控制步数据计算一个 command/seed 的指标。"""
    if not rows:
        raise RuntimeError("episode 没有产生任何控制步")

    # 启动后的前 warmup_steps 是过渡过程。
    # 稳态 RMSE、MAE 和 bias 使用过渡后的数据。
    start = min(warmup_steps, len(rows) - 1)
    evaluation_rows = rows[start:] or rows

    command = np.array(
        [
            [row["command_vx"], row["command_vy"], row["command_yaw"]]
            for row in evaluation_rows
        ],
        dtype=np.float64,
    )
    actual = np.array(
        [
            [row["actual_vx"], row["actual_vy"], row["actual_yaw"]]
            for row in evaluation_rows
        ],
        dtype=np.float64,
    )
    errors = actual - command

    # settling time 从第一个控制步开始计算，保留响应过程。
    all_errors = np.array(
        [
            [row["error_vx"], row["error_vy"], row["error_yaw"]]
            for row in rows
        ],
        dtype=np.float64,
    )

    def rmse(column):
        return scalar(np.sqrt(np.mean(errors[:, column] ** 2)))

    def mae(column):
        return scalar(np.mean(np.abs(errors[:, column])))

    def bias(column):
        # bias = 实际速度 - 目标速度。负值表示长期偏慢。
        return scalar(np.mean(errors[:, column]))

    return {
        "steps": len(rows),
        "success": not terminated,
        "survival_time_s": scalar(len(rows) * dt),
        "vx_rmse_mps": rmse(0),
        "vy_rmse_mps": rmse(1),
        "yaw_rmse_radps": rmse(2),
        "vx_mae_mps": mae(0),
        "vy_mae_mps": mae(1),
        "yaw_mae_radps": mae(2),
        "vx_bias_mps": bias(0),
        "vy_bias_mps": bias(1),
        "yaw_bias_radps": bias(2),
        "settling_time_s": compute_settling_time(
            all_errors,
            dt,
            velocity_tolerance,
            yaw_tolerance,
            hold_steps,
        ),
        "max_tilt_deg": scalar(max(row["tilt_deg"] for row in rows)),
        "tilt_rms_deg": scalar(
            np.sqrt(np.mean([row["tilt_deg"] ** 2 for row in rows]))
        ),
        "torque_rms": scalar(
            np.sqrt(np.mean([row["torque_rms"] ** 2 for row in rows]))
        ),
        "action_rate_rms": scalar(
            np.sqrt(np.mean([row["action_rate_rms"] ** 2 for row in rows]))
        ),
        # 这是 |关节速度 × 执行器力| 的瞬时近似，不是电池实测功率。
        "power_proxy_mean": scalar(
            np.mean([row["power_proxy"] for row in rows])
        ),
        "energy_proxy_integral": scalar(
            np.sum([row["power_proxy"] for row in rows]) * dt
        ),
    }


def run_episode(env, policy, command_name, command, seed, steps, reset_fn, step_fn):
    """运行一个固定 command 的单回合并返回逐步数据。"""
    state = reset_fn(jax.random.PRNGKey(seed))
    state = set_fixed_command(env, state, command)
    rng = jax.random.PRNGKey(seed + 1)

    rows = []
    previous_action = None

    for step_index in range(steps):
        # 这是 Actor 读取、奖励函数也使用的本控制步目标。
        command_from_state = np.asarray(
            state.info["command"],
            dtype=np.float32,
        )

        rng, action_rng = jax.random.split(rng)
        action, _ = policy(state.obs, action_rng)
        action = np.asarray(action, dtype=np.float32)

        # env.step() 内部会执行：
        # 12 维 action -> motor_targets -> MJX 推进五个 4 ms 物理子步。
        state = step_fn(state, action)

        # 从推进后的状态读取机身坐标系速度和姿态。
        local_velocity = np.asarray(
            env.get_local_linvel(state.data),
            dtype=np.float32,
        )
        gyro = np.asarray(env.get_gyro(state.data), dtype=np.float32)
        upvector = np.asarray(env.get_upvector(state.data), dtype=np.float32)

        actual_vx, actual_vy = local_velocity[:2]
        actual_yaw = gyro[2]

        # upvector 的 z 分量为 1 时表示完全直立。
        tilt_rad = np.arccos(np.clip(upvector[2], -1.0, 1.0))

        torque = np.asarray(state.data.actuator_force, dtype=np.float32)
        joint_velocity = np.asarray(state.data.qvel[6:], dtype=np.float32)

        if previous_action is None:
            action_rate_rms = 0.0
        else:
            action_rate_rms = scalar(
                np.sqrt(np.mean((action - previous_action) ** 2))
            )

        power_proxy = scalar(
            np.sum(np.abs(joint_velocity) * np.abs(torque))
        )

        rows.append(
            {
                "command_name": command_name,
                "seed": seed,
                "step": step_index,
                "time_s": scalar((step_index + 1) * env.dt),
                "command_vx": scalar(command_from_state[0]),
                "command_vy": scalar(command_from_state[1]),
                "command_yaw": scalar(command_from_state[2]),
                "actual_vx": scalar(actual_vx),
                "actual_vy": scalar(actual_vy),
                "actual_yaw": scalar(actual_yaw),
                "error_vx": scalar(actual_vx - command_from_state[0]),
                "error_vy": scalar(actual_vy - command_from_state[1]),
                "error_yaw": scalar(actual_yaw - command_from_state[2]),
                "tilt_deg": scalar(np.degrees(tilt_rad)),
                "torque_rms": scalar(np.sqrt(np.mean(torque**2))),
                "action_rate_rms": action_rate_rms,
                "power_proxy": power_proxy,
                "terminated": bool(state.done),
            }
        )
        previous_action = action

        if bool(state.done):
            break

        # step() 末尾可能已经采样了新 command。
        # 立刻覆盖它，保证下一步仍然使用固定目标。
        state = set_fixed_command(env, state, command)

    return rows, bool(state.done)


def write_trace(path, rows):
    """把每个控制步的原始量写成 CSV，方便画图和二次分析。"""
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(episodes):
    """按 command 汇总多 seed 的均值、标准差和成功率。"""
    grouped = defaultdict(list)
    for episode in episodes:
        grouped[episode["command_name"]].append(episode)

    metric_names = [
        "survival_time_s",
        "vx_rmse_mps",
        "vy_rmse_mps",
        "yaw_rmse_radps",
        "vx_mae_mps",
        "vy_mae_mps",
        "yaw_mae_radps",
        "vx_bias_mps",
        "vy_bias_mps",
        "yaw_bias_radps",
        "settling_time_s",
        "max_tilt_deg",
        "tilt_rms_deg",
        "torque_rms",
        "action_rate_rms",
        "power_proxy_mean",
        "energy_proxy_integral",
    ]

    def optional_mean(values):
        values = [value for value in values if value is not None]
        return None if not values else scalar(np.mean(values))

    def optional_std(values):
        values = [value for value in values if value is not None]
        return None if not values else scalar(np.std(values))

    result = {}
    for command_name, items in grouped.items():
        result[command_name] = {
            "num_episodes": len(items),
            "success_rate": scalar(
                np.mean([item["success"] for item in items])
            ),
            "metrics_mean": {
                name: optional_mean([item[name] for item in items])
                for name in metric_names
            },
            "metrics_std": {
                name: optional_std([item[name] for item in items])
                for name in metric_names
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="数字命名的 Brax checkpoint 目录",
    )
    parser.add_argument(
        "--commands",
        nargs="+",
        choices=sorted(COMMANDS),
        default=["stand", "forward", "lateral", "turn", "combined"],
        help="要评测的固定指令名称",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
        help="reset seed，可一次传入多个",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="每个 command/seed 最多运行的控制步数，默认 10 秒",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=25,
        help="计算稳态误差时跳过的过渡步数，默认 0.5 秒",
    )
    parser.add_argument(
        "--velocity-tolerance",
        type=float,
        default=0.1,
        help="vx、vy 的 settling time 绝对误差阈值，单位 m/s",
    )
    parser.add_argument(
        "--yaw-tolerance",
        type=float,
        default=0.1,
        help="yaw 的 settling time 绝对误差阈值，单位 rad/s",
    )
    parser.add_argument(
        "--hold-steps",
        type=int,
        default=25,
        help="误差连续满足阈值多少步才算稳定",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="保存汇总 JSON 的路径，不填则打印到终端",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        help="保存逐控制步 CSV 的路径",
    )
    args = parser.parse_args()

    if args.steps < 1 or args.warmup_steps < 0 or args.hold_steps < 1:
        parser.error("steps、hold-steps 必须为正，warmup-steps 不能为负")

    checkpoint = args.checkpoint.resolve()
    config_path = checkpoint.parent / "config.json"
    if not (checkpoint / "ppo_network_config.json").is_file():
        parser.error(f"找不到 checkpoint 网络配置：{checkpoint}")
    if not config_path.is_file():
        parser.error(f"找不到环境配置：{config_path}")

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
        raise RuntimeError("评测期未能关闭内置随机推扰 pert_config.enable")
    policy = jax.jit(load_policy(checkpoint))
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    episodes = []
    all_trace_rows = []

    for command_name in args.commands:
        command = COMMANDS[command_name]
        for seed in args.seeds:
            rows, terminated = run_episode(
                env,
                policy,
                command_name,
                command,
                seed,
                args.steps,
                reset_fn,
                step_fn,
            )
            summary = summarize_episode(
                rows,
                env.dt,
                args.warmup_steps,
                args.velocity_tolerance,
                args.yaw_tolerance,
                args.hold_steps,
                terminated,
            )
            summary.update(
                {
                    "command_name": command_name,
                    "command": command.tolist(),
                    "seed": seed,
                }
            )
            episodes.append(summary)
            all_trace_rows.extend(rows)

    result = {
        "checkpoint": str(checkpoint),
        "dt_s": scalar(env.dt),
        "trained_perturbation_enabled": trained_perturbation_enabled,
        "eval_perturbation_enabled": bool(env._config.pert_config.enable),
        "steps_per_episode": args.steps,
        "warmup_steps": args.warmup_steps,
        "velocity_tolerance": args.velocity_tolerance,
        "yaw_tolerance": args.yaw_tolerance,
        "settling_hold_steps": args.hold_steps,
        "episodes": episodes,
        "aggregate": aggregate(episodes),
    }

    if args.trace:
        write_trace(args.trace.resolve(), all_trace_rows)
        result["trace_csv"] = str(args.trace.resolve())

    serialized = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized + "\n", encoding="utf-8")
        print(f"汇总 JSON 已写入：{output}")
    else:
        print(serialized)


if __name__ == "__main__":
    main()
