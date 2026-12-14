"""按指令分段，查看 Go1 的目标速度和实际跟踪结果。"""

import argparse
import json
from pathlib import Path

import jax
from ml_collections import ConfigDict
from mujoco_playground import registry
import numpy as np

from replay_local import load_policy


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent
    / "artifacts/go1-baseline-20261209-143342"
    / "Go1JoystickFlatTerrain-20261209-143348-baseline/checkpoints/000206438400"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, default=DEFAULT_CHECKPOINT,
                        help="数字命名的 Brax checkpoint 目录，默认使用最终基线权重")
    parser.add_argument("--seed", type=int, default=0, help="仿真重置的随机种子")
    parser.add_argument("--steps", type=int, default=1000, help="最多运行多少个控制步")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 必须大于 0")

    # 训练时的环境配置在 checkpoint 的上一级，网络参数由 load_policy() 恢复。
    checkpoint = args.checkpoint.resolve()
    config_path = checkpoint.parent / "config.json"
    if not (checkpoint / "ppo_network_config.json").is_file():
        parser.error(f"找不到 checkpoint 的网络配置：{checkpoint}")
    if not config_path.is_file():
        parser.error(f"找不到训练环境配置：{config_path}")
    config = ConfigDict(json.loads(config_path.read_text(encoding="utf-8")))
    env = registry.load("Go1JoystickFlatTerrain", config=config,
                        config_overrides={"impl": "jax"})

    # 沿用本地回放的种子规则。首次调用时，JAX 会编译对应的函数。
    state = jax.jit(env.reset)(jax.random.PRNGKey(args.seed))
    step = jax.jit(env.step)
    policy = jax.jit(load_policy(checkpoint))
    rng = jax.random.PRNGKey(args.seed + 1)

    segments = []
    for step_index in range(args.steps):
        # 在 step() 前记下本控制步用于算奖励的目标。
        # 环境可能在 step() 末尾换指令。读晚了就可能错配到下一条目标。
        command = np.asarray(state.info["command"])
        if not segments or not np.array_equal(command, segments[-1][1]):
            segments.append((step_index, command, []))

        # Actor 从当前观测得到 12 维动作。环境执行动作后返回新的仿真状态。
        rng, action_rng = jax.random.split(rng)
        action, _ = policy(state.obs, action_rng)
        state = step(state, action)

        # 从新状态读机身坐标系的前向、横向速度，以及偏航角速度。
        vx, vy = np.asarray(env.get_local_linvel(state.data))[:2]
        yaw_rate = float(env.get_gyro(state.data)[2])
        segments[-1][2].append([vx, vy, yaw_rate])
        if bool(state.done):
            break

    print("顺序为 [前向 m/s, 横向 m/s, 偏航 rad/s]")
    for start, command, measured in segments:
        count = len(measured)
        # 换指令后最多跳过 0.5 秒。短段最多跳过一半，保留足够的样本。
        skip = min(round(0.5 / env.dt), count // 2)
        mean = np.mean(measured[skip:], axis=0)
        print(f"{start * env.dt:.2f}–{(start + count) * env.dt:.2f} s  "
              f"目标 {command.round(3)}  实际均值 {mean.round(3)}")

    print(f"steps={step_index + 1}, terminated={bool(state.done)}")


if __name__ == "__main__":
    main()
