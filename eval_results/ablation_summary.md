### 表 1：平地无扰动性能与代价（Fixed Commands）

| model | 5cmd_survival | forward_vx_rmse | turn_yaw_rmse | combined_vx_rmse | mean_action_rate | mean_power_proxy |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 100.0% | 0.042 | 0.098 | 0.041 | 0.158 | 54.3 |
| push_only | 100.0% | 0.042 | 0.119 | 0.044 | 0.172 | 63.4 |
| push_dr | 100.0% | 0.042 | 0.133 | 0.037 | 0.163 | 58.1 |

### 表 2：侧向推扰抗性对比（Lateral Push，12 回合/档）

| model | Δv=0.5 surv | Δv=1 surv | Δv=1.5 surv | Δv=2 surv | Δv=2.5 surv | 1.5m/s rec_t(s) | 2.0m/s rec_t(s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 100.0% | 91.7% | 33.3% | 16.7% | 0.0% | 0.510 | 0.680 |
| push_only | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.398 | 0.478 |
| push_dr | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.407 | 0.417 |

### 表 3：低摩擦泛化对比（Floor Friction Shift）

| model | μ=0.15 surv | μ=0.15 comb_vx | μ=0.15 comb_yaw | μ=0.15 slip(m/s) | μ=0.25 comb_vx | μ=0.25 slip(m/s) |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 100.0% | 0.080 | 0.144 | 3.48 | 0.059 | 2.41 |
| push_only | 100.0% | 0.069 | 0.151 | 3.73 | 0.049 | 2.27 |
| push_dr | 100.0% | 0.094 | 0.196 | 4.01 | 0.057 | 2.46 |
