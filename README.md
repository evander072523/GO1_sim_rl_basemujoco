# Unitree Go1 MuJoCo 运控强化学习：评测基准、抗扰消融与 50 Hz 轻量部署

基于 [MuJoCo Playground `v0.2.0`](https://github.com/google-deepmind/mujoco_playground/tree/v0.2.0)（`124a73fa3303f75a62f8fe04d329b829ed0ebdfb`）复现 `Go1JoystickFlatTerrain` 四足速度跟踪控制，围绕**结构化定量评测 → 失效边界压力测试 → 控制变量消融实验 → 无框架轻量导出与 50 Hz 推理延迟验证**搭建完整仿真工程闭环。

- **控制接口**：非对称 Actor-Critic（Actor 48 维本体观测 / Critic 123 维特权观测 / 12 维关节目标偏移，50 Hz 控制频率 `ctrl_dt=0.02 s`，`sim_dt=0.004 s`）。
- **算力与环境**：云端单卡（Colab NVIDIA L4）运行 Brax PPO（2.06 亿步，`num_envs=8192`, `batch_size=256`, `seed=0`），本地 WSL CPU 运行确定性回放、压测与无头离线渲染。

---

## 1. 演示对比（Baseline vs. `+Push+DR`）

> 左侧为无外力推扰/无域随机化的 Baseline，右侧为 `+Push+DR`（2 亿步同预算）。场景 1 为站立受 1.5 m/s（148 N 峰值）侧向推扰；场景 2 为 0.8 m/s 前进中受 **2.0 m/s（198 N 峰值，超出训练上界 1.59 m/s 的分布外 OOD 冲击）** 侧向推扰。

![Baseline vs +Push+DR 侧向推扰对比动画](eval_results/demo_baseline_vs_push_dr.gif)

![关键帧对比总览](eval_results/demo_storyboard.png)

---

## 2. 三方消融实验结果（控制变量，相同 2.06 亿步预算）

所有策略在**评测期统一强制关闭环境内置随机推扰**（`eval_perturbation_enabled=False`），在同一批固定指令、推扰脉冲与摩擦档位下公平对比：

- **Baseline**：上游默认配置（`pert_config.enable=false`, `domain_randomization=false`）。
- **`+Push`**：仅开启训练期随机外力推扰（`pert_config.enable=true`, `velocity_kick=[0.0, 5.0]`，等效物理冲量 `0–1.59 m/s`）。
- **`+Push+DR`**：在 `+Push` 基础上叠加原生域随机化（`--domain_randomization`：地板摩擦 `U(0.4, 1.0)`、机身质量/质心、连杆质量、关节摩擦与电枢随机化）。

![三方消融对比图](eval_results/ablation_comparison.png)

### 2.1 侧向推扰抗性（4 类指令 × 3 seed = 12 回合/档，持续 0.20 s 半正弦侧推）

| 模型 | Δv=0.5 m/s | Δv=1.0 m/s | **Δv=1.5 m/s** | **Δv=2.0 m/s (OOD)** | **Δv=2.5 m/s (强 OOD)** | 1.5 m/s 恢复耗时 | 2.0 m/s 恢复耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | 100.0% | 91.7% | 33.3% | 16.7% | 0.0% | 0.510 s | 0.680 s |
| **`+Push`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.398 s** | 0.478 s |
| **`+Push+DR`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 0.407 s | **0.417 s** |

### 2.2 平地无扰动性能与代价（5 类固定指令 × 3 seed）

| 模型 | 5 指令存活 | `forward` vx_rmse | `turn` yaw_rmse | `combined` vx_rmse | 平均 `action_rate` | 平均 `power_proxy` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | 100.0% | 0.042 | **0.098** | 0.041 | **0.158** | **54.3** |
| **`+Push`** | 100.0% | 0.042 | 0.119 | 0.044 | 0.172 | 63.4 |
| **`+Push+DR`** | 100.0% | 0.042 | 0.133 | **0.037** | 0.163 | 58.1 |

### 2.3 地面摩擦偏移泛化（`forward / lateral / combined` × 3 seed）

| 模型 | `μ=0.40` comb_vx | `μ=0.60` comb_vx | `μ=1.00` comb_vx | `μ=0.25` comb_vx | `μ=0.15` comb_vx | `μ=0.15` 平均足端滑移 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | 0.055 | 0.042 | 0.045 | 0.059 | 0.080 | 3.48 m/s |
| **`+Push`** | 0.045 | 0.044 | 0.041 | **0.049** | **0.069** | 3.73 m/s |
| **`+Push+DR`** | **0.045** | **0.038** | **0.041** | 0.057 | 0.094 | 4.01 m/s |

### 2.4 关键工程观察与局限性复盘

1. **抗扰提升的代价（Trade-off）**：`+Push` 在平地直行精度几乎无损（`0.042`）的前提下，平均能耗代理上升 `+16.8%`（`54.3 → 63.4`），站立时策略保持更高警觉度以准备迈出恢复步；`+Push+DR` 的动作更柔顺省力（`power_proxy` 降回 `58.1`），但在标称转向任务上存在一定保守偏慢（`turn yaw_rmse = 0.133`）。
2. **评测指标避坑（步态纹波与恢复判据）**：四足小跑步态天然存在 2–3 Hz 周期性速度纹波，使用严格瞬时阈值计算 `settling_time` 会误杀稳态回合；在推扰恢复评测中改用 **15 步（0.30 s）因果滑动平均误差 + 跳过推扰后前 14 步窗口** 判定恢复，并将未恢复回合单列统计，不混入均值。
3. **极端低摩擦（`μ=0.15`）反直觉退化原因**：上游 `randomize.py` 的地板摩擦随机范围仅为 `U(0.4, 1.0)`，且当前 Actor 仅接收单帧本体观测（`history_len=1`）。在缺乏观测历史或在线动力学辨识（如 RMA）的情况下，叠加多维动力学随机化会使策略在固定预算下偏向平均保守解，无法自动外推至未见过的 `0.15` 冰面。后续若面向真机湿滑地面部署，需将 DR 摩擦下界扩至 `0.15–0.20` 并引入观测历史窗口。

---

## 3. 轻量导出与 50 Hz CPU 推理延迟验证

通过 [export_and_benchmark_policy.py](export_and_benchmark_policy.py) 将 `+Push+DR` Actor（`48 → 512 → 256 → 128 → 12` SiLU MLP + 观测归一化参数，共 `192,408` 参数）导出为无 JAX/Brax 依赖的纯 NumPy 权重文件 `eval_results/deployment_benchmark/go1_push_dr_actor.npz`（`700.75 KB`）：

- **数值等价性校验**（100 组随机状态对比原 JAX 策略）：`max_abs_diff = 1.67e-6`
- **单步 CPU 推理延迟（2,000 次测量，目标 50 Hz = `20.0 ms` 预算）**：
  - JAX JIT CPU：均值 **`0.112 ms`**（P99 `0.172 ms`，~8,949 Hz）
  - 导出纯 NumPy CPU：均值 **`0.028 ms`**（P99 **`0.057 ms`**，~35,700 Hz，满足 50 Hz 控制需求且余量 > 350×）

---

## 4. 目录结构与一键复现

```text
GO1_sim_rl_basemujoco/
├── setup-local.sh                  # 安装本地 WSL MJX-JAX CPU 评测环境
├── replay_local.py                 # 单回合确定性回放与 MuJoCo Viewer 可视化
├── evaluate_fixed_commands.py      # 5 类固定指令多 seed 量化评测
├── summarize_eval.py               # 固定指令汇总表与速度跟踪曲线绘图
├── evaluate_robustness.py          # 侧向半正弦推扰 + 地板摩擦偏移压力测试
├── plot_robustness.py              # 鲁棒性压测汇总表与 2×2 曲线绘图
├── compare_models.py               # 多策略三方消融总表与对比图生成
├── export_and_benchmark_policy.py  # 导出无框架依赖 .npz 权重并测 CPU 50 Hz 延迟
├── render_comparison_video.py      # 无头 EGL 离线渲染同屏对比 GIF 与关键帧图
├── cloud_runs/                     # 云端单卡训练脚本 & Colab Notebook (.ipynb)
├── artifacts/                      # Baseline / +Push / +Push+DR 训练日志与 checkpoints
└── eval_results/                   # 所有评测 JSON/CSV、消融对比图、延迟报告与演示 GIF
```

### 本地复现常用命令

```bash
# 1. 初始化本地 WSL 环境
bash ~/learning_ws/GO1_sim_rl_basemujoco/setup-local.sh

# 2. 固定指令与鲁棒性评测（以 +Push+DR 为例）
PY=~/.local/share/go1-locomotion-repro/mujoco_playground/.venv/bin/python
CKPT=artifacts/go1-push-dr-20261216-062255/Go1JoystickFlatTerrain-20261216-062302-push_dr/checkpoints/000206438400

JAX_PLATFORMS=cpu $PY evaluate_fixed_commands.py "$CKPT" \
  --commands stand forward lateral turn combined --seeds 0 1 2 --steps 500 \
  --output eval_results/push_dr_fixed_commands/summary.json \
  --trace eval_results/push_dr_fixed_commands/trace.csv

JAX_PLATFORMS=cpu $PY evaluate_robustness.py "$CKPT" \
  --experiment both --output-dir eval_results/push_dr_robustness

# 3. 导出轻量权重与 50 Hz 延迟压测
JAX_PLATFORMS=cpu $PY export_and_benchmark_policy.py "$CKPT"

# 4. 离线渲染同屏对比动画
MUJOCO_GL=egl JAX_PLATFORMS=cpu $PY render_comparison_video.py
```

---

## 5. 简历提炼要点与面试深挖速查

> **项目定位建议**：作为具身智能/机器人算法岗简历中的**工程实践副项目（项目 #2）**，客观呈现“MuJoCo 仿真闭环 + 定量评测与压测设计 + 控制变量消融 + 轻量导出部署”的工程基本功，不夸大为算法创新；重点通过**指标避坑、Trade-off 量化与失败根因分析**体现算法工程师的严谨思维。

### 5.1 简历可直接改写的 3 条亮点（STAR 量化版）

- **仿真训练与评测闭环**：基于 MuJoCo Playground（MJX）与 Brax PPO 复现 Unitree Go1 50 Hz 四足速度跟踪策略（非对称 Actor-Critic：Actor 48 维本体观测 / Critic 123 维特权观测，单卡 L4 并行 8192 环境完成 2.06 亿步训练）；构建采集与分析解耦的定量评测管线，覆盖 5 类固定指令的跟踪 RMSE/bias、倾角、力矩、动作平滑度及能耗代理指标。
- **抗扰压测与控制变量消融**：设计机身坐标系对齐的半正弦冲量侧推（`0.5–2.5 m/s`）与地板摩擦偏移（`0.15–1.0`）压测套件，并用 15 步因果滑动平均恢复判据规避四足步态 2–3 Hz 周期纹波误判；同预算三方消融（Baseline vs. `+Push` vs. `+Push+DR`）将 `1.5 / 2.0 / 2.5 m/s` 侧推存活率由 `33.3% / 16.7% / 0%` 提升至 `100% / 100% / 100%`（含超出训练上界 `1.59 m/s` 的 OOD 冲击，`2.0 m/s` 恢复耗时 `0.417 s`），同时量化了平地能耗代价（`+Push` 功率代理 `+16.8%`）与 DR 在 `0.4–1.0` 摩擦区间的跟踪收益。
- **无框架轻量导出与部署验证**：剥离 JAX/Brax 训练框架依赖，将 192K 参数 MLP Actor 与观测归一化统计量导出为纯 NumPy 权重（`700.8 KB`，100 组随机状态最大数值误差 `1.67e-6`），纯 CPU 单步推理均值 `0.028 ms`（P99 `0.057 ms`，满足 50 Hz / `20 ms` 实时控制预算）；并完成无头 EGL 离线同屏对比渲染。

### 5.2 面试官高频追问与回答要点

1. **Q：开启推扰训练后再测推扰，是不是“教什么考什么”？**
   - 坦诚说明本项目聚焦工程评测与受控消融而非网络结构创新，但强调三个非平凡设计：① 训练期仅采用上游 360° 随机推力（等效冲量上限 `1.59 m/s`），评测专门保留了 **`2.0 / 2.5 m/s` 分布外（OOD）强冲击**并验证了 100% 恢复泛化；② 评测加载时统一强制关闭内置随机推扰，保证三组模型在完全同标尺下对比；③ 同步报告了正常平地的能耗与转向偏差代价（Trade-off），而非只展示单向收益。
2. **Q：为什么 Actor 看 48 维状态而 Critic 看 123 维特权状态？**
   - 非对称 Actor-Critic（Asymmetric Actor-Critic）范式：部署时机器人无法直接获取精确接触力、足端全局速度、外力扰动与无噪真值，因此 Actor 受限于本体观测以对齐 Sim2Real；训练期 Critic 利用仿真器特权信息提供更低方差的价值估计，显著提升 PPO 收敛稳定性。
3. **Q：为什么 `+Push+DR` 在极端低摩擦 `μ=0.15` 上误差反而略高于 `+Push`？**
   - 两个核心机理：① 上游 DR 的地板摩擦下界仅覆盖 `U(0.4, 1.0)`，`0.15` 属于未见过的强 OOD 冰面；② Actor 当前为单帧无历史观测（`history_len=1`），叠加质量/质心/电枢多维随机化后只能学出偏保守的“平均解”，缺乏通过历史帧隐式辨识地面打滑的能力。明确改进方案：将 DR 摩擦下界扩展至 `0.15–0.20`，并引入短期观测历史窗口或 Teacher-Student / RMA 在线动力学估计。
4. **Q：若迁移到真实 Unitree Go1，还存在哪些主要 Sim2Real Gap？**
   - ① **状态估计差异**：当前 48 维 Actor 观测包含机身局部线速度 `linvel`，真机上无法仅靠单一传感器无漂移获取，实机落地需接入里程计/融合估计器或训练无 `linvel` 策略；② **通信与执行延迟**：仿真尚未注入观测与控制延迟随机化；③ **执行器与接触动力学**：真实电机力矩饱和、热衰减、关节背隙与非刚性地面接触仍需在真机联调中补齐。

