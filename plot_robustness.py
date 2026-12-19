"""Summarize robustness evaluation JSON and generate comparison plots."""

import argparse
import csv
import json
from pathlib import Path

DEFAULT_RESULTS = Path(__file__).resolve().parent / "eval_results/baseline_robustness"

def display(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"

def print_push_table(data):
    print("\n### 侧向推扰压测\n")
    headers = ["Δv (m/s)", "command", "survival_rate", "recovered_rate", "recovery_time_s", "unrecovered_count", "peak_tilt_after_push_deg", "peak_vy_error_mps"]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in data["aggregate"]:
        mean, std = row["recovery_time_mean_s"], row["recovery_time_std_s"]
        recovery = "N/A" if mean is None else f"{mean:.3f} ± {std:.3f}"
        values = [display(row["delta_v_mps"], 1), row["command_name"], display(row["survival_rate"]), display(row["recovered_rate"]), recovery, str(row["unrecovered_count"]), display(row["peak_tilt_after_push_deg_mean"]), display(row["peak_vy_error_mps_mean"])]
        print("| " + " | ".join(values) + " |")

def print_friction_table(data):
    print("\n### 地面摩擦偏移压测\n")
    headers = ["friction", "command", "survival_rate", "vx_rmse", "vy_rmse", "yaw_rmse", "max_tilt_deg", "action_rate_rms"]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    metric_names = ("vx_rmse_mps", "vy_rmse_mps", "yaw_rmse_radps", "max_tilt_deg", "action_rate_rms")
    for row in data["aggregate"]:
        values = [display(row["friction"], 2), row["command_name"], display(row["survival_rate"])]
        values.extend(display(row[key + "_mean"]) for key in metric_names)
        print("| " + " | ".join(values) + " |")

def plot(push_data, friction_data, trace_path, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    push_axis, response_axis, friction_axis, rmse_axis = axes.flat
    delta_vs = push_data["delta_v_mps"]
    survival, recovered = [], []
    for delta_v in delta_vs:
        episodes = [ep for ep in push_data["episodes"] if ep["delta_v_mps"] == delta_v]
        survival.append(sum(ep["survived"] for ep in episodes) / len(episodes))
        recovered.append(sum(ep["recovered"] for ep in episodes) / len(episodes))
    push_axis.plot(delta_vs, survival, "o-", label="survival rate")
    push_axis.plot(delta_vs, recovered, "s-", label="recovered rate")
    push_axis.set(xlabel="equivalent Δv (m/s)", ylabel="rate", ylim=(-0.05, 1.05), title="Lateral push robustness")
    push_axis.grid(True, alpha=0.3)
    push_axis.legend()
    with trace_path.open(newline="", encoding="utf-8") as file:
        trace_rows = list(csv.DictReader(file))
    for delta_v in delta_vs:
        rows = [row for row in trace_rows
                if row["command_name"] == "forward" and int(row["seed"]) == 0
                and float(row["delta_v_mps"]) == delta_v]
        if not rows:
            raise ValueError(f"推扰轨迹中缺少 Δv={delta_v}")
        response_axis.plot([float(row["time_s"]) for row in rows], [float(row["actual_vy"]) for row in rows], label=f"Δv={delta_v:g}")
    response_axis.axvspan(3.0, 3.2, color="tab:red", alpha=0.15, label="push")
    response_axis.set(xlabel="time (s)", ylabel="actual vy (m/s)", title="Forward command, seed 0")
    response_axis.grid(True, alpha=0.3)
    response_axis.legend(fontsize=8)
    friction_levels = friction_data["friction_levels"]
    for command in friction_data["commands"]:
        rows = sorted((row for row in friction_data["aggregate"] if row["command_name"] == command), key=lambda row: row["friction"])
        friction_axis.plot([row["friction"] for row in rows], [row["survival_rate"] for row in rows], "o-", label=command)
    friction_axis.set(xlabel="floor friction coefficient", ylabel="survival rate", ylim=(-0.05, 1.05), title="Floor friction and survival", xticks=friction_levels)
    friction_axis.grid(True, alpha=0.3)
    friction_axis.legend()
    for command in friction_data["commands"]:
        rows = sorted((row for row in friction_data["aggregate"] if row["command_name"] == command), key=lambda row: row["friction"])
        rmse_axis.plot([row["friction"] for row in rows], [row["vx_rmse_mps_mean"] for row in rows], "o-", label=f"{command} vx")
        rmse_axis.plot([row["friction"] for row in rows], [row["vy_rmse_mps_mean"] for row in rows], "--", label=f"{command} vy")
    rmse_axis.set(xlabel="floor friction coefficient", ylabel="velocity RMSE (m/s)", title="Velocity tracking error", xticks=friction_levels)
    rmse_axis.grid(True, alpha=0.3)
    rmse_axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    push_data = json.loads((args.results_dir / "push_summary.json").read_text(encoding="utf-8"))
    friction_data = json.loads((args.results_dir / "friction_summary.json").read_text(encoding="utf-8"))
    print_push_table(push_data)
    print_friction_table(friction_data)
    output = args.results_dir / "robustness_curves.png"
    plot(push_data, friction_data, args.results_dir / "push_trace_seed0.csv", output)
    print(f"\n图表已写入：{output}")

if __name__ == "__main__":
    main()
