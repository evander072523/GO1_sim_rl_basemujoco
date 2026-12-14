# Unitree Go1 速度跟踪复现

复现 MuJoCo Playground 的 `Go1JoystickFlatTerrain`。策略接收机身坐标系下的前向速度、横向速度和偏航角速度指令，输出 12 个关节的目标位置偏移。云端运行 Brax PPO，本地 WSL 使用 MJX-JAX CPU 恢复策略并评测。上游固定为 `v0.2.0`（`124a73fa3303f75a62f8fe04d329b829ed0ebdfb`），通过上游锁文件安装依赖。 [上游版本](https://github.com/google-deepmind/mujoco_playground/tree/v0.2.0) · [Go1 环境实现](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/mujoco_playground/_src/locomotion/go1/joystick.py)

## 本地 WSL

在 Ubuntu24 终端中运行。

```bash
bash ~/.local/share/go1-locomotion-repro/project/setup-local.sh
```

脚本把上游源码、Go1 模型和虚拟环境放在 WSL 的 `~/.local/share/go1-locomotion-repro` 下。第一次测试会编译仿真函数。打印的 48 维 `state`、123 维 `privileged_state` 和 12 维动作对应策略输入、训练时价值网络输入和关节控制输出。每个动作保持 20 ms，期间仿真以 4 ms 步长推进五次。

已在 Ubuntu24、Python 3.12.3、MuJoCo 3.6.0、JAX 0.6.2 上通过 10 步仿真测试和临时 PPO checkpoint 的保存、恢复及 3 步闭环推理。临时 checkpoint 使用初始化权重。回放脚本处理 Brax 0.14.2 将可选初始化器写成 `null` 后无法直接恢复的问题。

从云端复制整个 `checkpoints/` 目录，保留其中的 `config.json` 和数字命名的 checkpoint 子目录。进入 Ubuntu24 的 Bash 后，运行以下命令，将路径末尾换成实际子目录。

```bash
cd ~/.local/share/go1-locomotion-repro/project
JAX_PLATFORMS=cpu ~/.local/share/go1-locomotion-repro/mujoco_playground/.venv/bin/python \
  replay_local.py /path/to/checkpoints/000000204800 --seed 0 --steps 1000
```

回放以确定性策略运行单回合，输出三个方向的跟踪 RMSE 及提前终止标记。提前终止时，RMSE 只覆盖已执行步，比较策略时应同时报告终止率与平均有效控制时长。

在本地 Ubuntu24 执行同一条回放命令时，加上 `--viewer` 即可打开 MuJoCo 窗口。脚本先生成一条轨迹，再在窗口里循环展示。第一次运行要等 JAX 编译完成。关闭窗口即可退出。如需显示窗口，请从支持 WSLg 的 Ubuntu24 本地终端运行。

## 云端第一次训练

以下是待在云端验证的 Linux 命令，假定已安装 `uv`，主机支持 CUDA 12。短跑把 PPO 并行度和评估长度调小，以检查 GPU、训练日志和 checkpoint。正式基线的预算根据短跑吞吐量确定。 [上游训练入口](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/learning/train_jax_ppo.py) · [上游 PPO 配置](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/mujoco_playground/config/locomotion_params.py)

```bash
git clone --branch v0.2.0 --depth 1 https://github.com/google-deepmind/mujoco_playground.git
cd mujoco_playground
git rev-parse HEAD
nvidia-smi
uv --no-config sync --frozen --python 3.12 --extra cuda
uv --no-config run --no-sync python -c 'import jax; print(jax.devices("gpu"))'

JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest \
  uv --no-config run --no-sync train-jax-ppo \
  --env_name=Go1JoystickFlatTerrain --impl=jax --seed=0 --suffix=smoke \
  --num_envs=1024 --batch_size=32 --num_timesteps=204800 \
  --num_eval_envs=8 --num_evals=2 --episode_length=100 --use_tb
```

第一次加载模型时，上游会获取 MuJoCo Menagerie 资源。训练输出在 `logs/`，终端会打印具体路径。数字 checkpoint 目录生成后即可拷回本地。上游脚本最后一步使用 EGL 渲染视频，回放脚本可在本地无窗口执行。

## 正式实验与面试材料

1. 先固定 PPO 训练步数、并行度、seed、动作缩放和选择 checkpoint 的规则。你来沿着 `reset → obs → policy → action → motor_targets → step` 跟一遍，并解释 actor 和 critic 为何看到不同观测。
2. 用固定命令序列评估站立、前进、横移和转向，再在相同初始条件下测侧向推扰。分别记录平面线速度和偏航跟踪误差、提前终止率及扰动恢复时间。恢复时间同时记录测量阈值和持续时间阈值，未恢复回合单列。
3. 基线评测后先做一次单因素实验。如果主要问题是抗扰，比较相同训练预算下有无训练期侧向推扰，其他条件配对。用开发场景选择设置，再用预先保留的扰动强度和评估种子测试，资源允许时每组至少三个训练 seed。
4. 最终材料保留环境与命令、配置、日志、固定脚本和评估 CSV，绘制指令与实际速度曲线，并制作对照视频。简历数字取自保留评测集，同时保留正常工况的跟踪误差，方便说明优化代价和失败案例。
