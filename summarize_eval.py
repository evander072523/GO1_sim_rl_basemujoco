"""Print a Markdown summary and plot fixed-command tracking traces."""

import argparse
import csv
import json
from pathlib import Path


DEFAULT_RESULTS = Path(__file__).resolve().parent / "eval_results/baseline_fixed_commands"
COMMANDS = ["stand", "forward", "lateral", "turn", "combined"]
METRICS = [
    ("vx_rmse_mps", "vx_rmse"),
    ("vy_rmse_mps", "vy_rmse"),
    ("yaw_rmse_radps", "yaw_rmse"),
    ("vx_bias_mps", "vx_bias"),
    ("vy_bias_mps", "vy_bias"),
    ("yaw_bias_radps", "yaw_bias"),
    ("settling_time_s", "settling_time_s"),
    ("max_tilt_deg", "max_tilt_deg"),
    ("torque_rms", "torque_rms"),
    ("action_rate_rms", "action_rate_rms"),
    ("power_proxy_mean", "power_proxy_mean"),
]


def format_value(mean, std):
    if mean is None:
        return "N/A"
    return f"{mean:.3f} ± {std:.3f}"


def plot_trace(plt, trace_path, output_path):
    with trace_path.open(newline="", encoding="utf-8") as file:
        rows = [
            row for row in csv.DictReader(file)
            if int(row["seed"]) == 0
        ]

    fig, axes = plt.subplots(len(COMMANDS), 3, figsize=(15, 16), sharex=True)
    signals = [
        ("vx", "command_vx", "actual_vx", "m/s"),
        ("vy", "command_vy", "actual_vy", "m/s"),
        ("yaw", "command_yaw", "actual_yaw", "rad/s"),
    ]
    for row_index, command_name in enumerate(COMMANDS):
        command_rows = [row for row in rows if row["command_name"] == command_name]
        if not command_rows:
            raise ValueError(f"trace 中缺少 seed=0 的 {command_name} 轨迹")
        time = [float(row["time_s"]) for row in command_rows]
        for column_index, (label, command_key, actual_key, unit) in enumerate(signals):
            axis = axes[row_index, column_index]
            command = [float(row[command_key]) for row in command_rows]
            actual = [float(row[actual_key]) for row in command_rows]
            axis.plot(time, command, "--", label="command")
            axis.plot(time, actual, label="actual")
            axis.set_title(f"{command_name} · {label}")
            axis.set_ylabel(unit)
            axis.grid(True, alpha=0.3)
            if row_index == 0 and column_index == 0:
                axis.legend()
    for axis in axes[-1, :]:
        axis.set_xlabel("time (s)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path, default=DEFAULT_RESULTS / "summary.json")
    parser.add_argument("--trace", type=Path, help="Defaults to trace.csv next to the summary")
    parser.add_argument("--plot", type=Path, help="Defaults to tracking_curves_seed0.png next to the summary")
    args = parser.parse_args()

    data = json.loads(args.summary.read_text(encoding="utf-8"))
    headers = ["command", "success_rate"] + [label for _, label in METRICS]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for command in COMMANDS:
        aggregate = data["aggregate"][command]
        means = aggregate["metrics_mean"]
        stds = aggregate["metrics_std"]
        values = [command, f"{aggregate['success_rate']:.3f}"]
        values.extend(format_value(means[key], stds[key]) for key, _ in METRICS)
        print("| " + " | ".join(values) + " |")

    try:
        import matplotlib
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        print("\nmatplotlib 未安装，跳过曲线图生成。")
    else:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        trace = args.trace or args.summary.with_name("trace.csv")
        plot = args.plot or args.summary.with_name("tracking_curves_seed0.png")
        plot_trace(plt, trace, plot)
        print(f"\n曲线图已写入：{plot}")


if __name__ == "__main__":
    main()
