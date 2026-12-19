"""Compare multiple Go1 policies across fixed-command, push, and friction evaluations."""

import argparse
import json
from pathlib import Path

import numpy as np


def parse_model_spec(spec):
    if "=" not in spec or "," not in spec:
        raise argparse.ArgumentTypeError(
            "模型参数格式应为 name=fixed_dir,robustness_dir"
        )
    name, paths = spec.split("=", 1)
    fixed_dir, robust_dir = paths.split(",", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("模型名称不能为空")
    return name, Path(fixed_dir.strip()), Path(robust_dir.strip())


def load_model_results(name, fixed_dir, robust_dir):
    fixed_path = fixed_dir / "summary.json"
    push_path = robust_dir / "push_summary.json"
    friction_path = robust_dir / "friction_summary.json"
    for path in (fixed_path, push_path, friction_path):
        if not path.is_file():
            raise FileNotFoundError(f"模型 {name} 缺少评测文件：{path}")
    return {
        "name": name,
        "fixed": json.loads(fixed_path.read_text(encoding="utf-8")),
        "push": json.loads(push_path.read_text(encoding="utf-8")),
        "friction": json.loads(friction_path.read_text(encoding="utf-8")),
    }


def fmt(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def fmt_pct(value):
    return "N/A" if value is None else f"{value * 100:.1f}%"


def push_stats_at(push_data, delta_v):
    eps = [
        ep for ep in push_data["episodes"]
        if np.isclose(ep["delta_v_mps"], delta_v)
    ]
    if not eps:
        return None
    survival = float(np.mean([ep["survived"] for ep in eps]))
    recovered = [ep["recovery_time_s"] for ep in eps if ep["recovery_time_s"] is not None]
    rec_rate = len(recovered) / len(eps)
    rec_mean = None if not recovered else float(np.mean(recovered))
    return {
        "survival": survival,
        "recovered_rate": rec_rate,
        "recovery_mean_s": rec_mean,
        "count": len(eps),
    }


def friction_stats_at(friction_data, friction):
    eps = [
        ep for ep in friction_data["episodes"]
        if np.isclose(ep["friction"], friction)
    ]
    if not eps:
        return None
    combined = [ep for ep in eps if ep["command_name"] == "combined"]
    return {
        "survival": float(np.mean([ep["survived"] for ep in eps])),
        "combined_vx_rmse": None if not combined else float(np.mean([ep["vx_rmse_mps"] for ep in combined])),
        "combined_yaw_rmse": None if not combined else float(np.mean([ep["yaw_rmse_radps"] for ep in combined])),
        "mean_slip_mps": float(np.mean([ep["max_contact_horizontal_speed_mps"] for ep in eps])),
    }


def build_markdown(models):
    lines = []

    lines.append("### 表 1：平地无扰动性能与代价（Fixed Commands）")
    lines.append("")
    headers = [
        "model",
        "5cmd_survival",
        "forward_vx_rmse",
        "turn_yaw_rmse",
        "combined_vx_rmse",
        "mean_action_rate",
        "mean_power_proxy",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for m in models:
        agg = m["fixed"]["aggregate"]
        cmds = list(agg.keys())
        mean_surv = float(np.mean([agg[c]["success_rate"] for c in cmds]))
        mean_act = float(np.mean([agg[c]["metrics_mean"]["action_rate_rms"] for c in cmds]))
        mean_pwr = float(np.mean([agg[c]["metrics_mean"]["power_proxy_mean"] for c in cmds]))
        fwd_vx = agg["forward"]["metrics_mean"]["vx_rmse_mps"] if "forward" in agg else None
        turn_yaw = agg["turn"]["metrics_mean"]["yaw_rmse_radps"] if "turn" in agg else None
        comb_vx = agg["combined"]["metrics_mean"]["vx_rmse_mps"] if "combined" in agg else None
        lines.append("| " + " | ".join([
            m["name"],
            fmt_pct(mean_surv),
            fmt(fwd_vx),
            fmt(turn_yaw),
            fmt(comb_vx),
            fmt(mean_act),
            fmt(mean_pwr, 1),
        ]) + " |")

    delta_vs = models[0]["push"]["delta_v_mps"]
    lines.append("")
    lines.append("### 表 2：侧向推扰抗性对比（Lateral Push，12 回合/档）")
    lines.append("")
    push_headers = ["model"] + [f"Δv={dv:g} surv" for dv in delta_vs] + [
        "1.5m/s rec_t(s)",
        "2.0m/s rec_t(s)",
    ]
    lines.append("| " + " | ".join(push_headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(push_headers)) + " |")
    for m in models:
        row = [m["name"]]
        for dv in delta_vs:
            st = push_stats_at(m["push"], dv)
            row.append("N/A" if st is None else fmt_pct(st["survival"]))
        st15 = push_stats_at(m["push"], 1.5)
        st20 = push_stats_at(m["push"], 2.0)
        row.append("N/A" if st15 is None else fmt(st15["recovery_mean_s"]))
        row.append("N/A" if st20 is None else fmt(st20["recovery_mean_s"]))
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("### 表 3：低摩擦泛化对比（Floor Friction Shift）")
    lines.append("")
    fric_headers = [
        "model",
        "μ=0.15 surv",
        "μ=0.15 comb_vx",
        "μ=0.15 comb_yaw",
        "μ=0.15 slip(m/s)",
        "μ=0.25 comb_vx",
        "μ=0.25 slip(m/s)",
    ]
    lines.append("| " + " | ".join(fric_headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(fric_headers)) + " |")
    for m in models:
        s15 = friction_stats_at(m["friction"], 0.15)
        s25 = friction_stats_at(m["friction"], 0.25)
        lines.append("| " + " | ".join([
            m["name"],
            "N/A" if s15 is None else fmt_pct(s15["survival"]),
            "N/A" if s15 is None else fmt(s15["combined_vx_rmse"]),
            "N/A" if s15 is None else fmt(s15["combined_yaw_rmse"]),
            "N/A" if s15 is None else fmt(s15["mean_slip_mps"], 2),
            "N/A" if s25 is None else fmt(s25["combined_vx_rmse"]),
            "N/A" if s25 is None else fmt(s25["mean_slip_mps"], 2),
        ]) + " |")

    return "\n".join(lines) + "\n"


def plot_comparison(models, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_push, ax_fric_err, ax_slip, ax_flat = axes.flat

    delta_vs = models[0]["push"]["delta_v_mps"]
    frictions = models[0]["friction"]["friction_levels"]

    for m in models:
        surv = [push_stats_at(m["push"], dv)["survival"] for dv in delta_vs]
        ax_push.plot(delta_vs, surv, "o-", linewidth=2, label=m["name"])
    ax_push.set(
        xlabel="equivalent Δv (m/s)",
        ylabel="survival rate",
        ylim=(-0.05, 1.05),
        title="Lateral push survival comparison",
    )
    ax_push.grid(True, alpha=0.3)
    ax_push.legend()

    for m in models:
        comb_vx = [friction_stats_at(m["friction"], mu)["combined_vx_rmse"] for mu in frictions]
        ax_fric_err.plot(frictions, comb_vx, "o-", linewidth=2, label=m["name"])
    ax_fric_err.set(
        xlabel="floor friction μ",
        ylabel="combined vx RMSE (m/s)",
        title="Combined tracking error vs. floor friction",
        xticks=frictions,
    )
    ax_fric_err.grid(True, alpha=0.3)
    ax_fric_err.legend()

    for m in models:
        slips = [friction_stats_at(m["friction"], mu)["mean_slip_mps"] for mu in frictions]
        ax_slip.plot(frictions, slips, "s-", linewidth=2, label=m["name"])
    ax_slip.set(
        xlabel="floor friction μ",
        ylabel="mean max foot slip speed (m/s)",
        title="Contact foot slip vs. floor friction",
        xticks=frictions,
    )
    ax_slip.grid(True, alpha=0.3)
    ax_slip.legend()

    bar_labels = ["forward vx", "turn yaw", "combined vx"]
    x = np.arange(len(bar_labels))
    width = 0.75 / max(len(models), 1)
    for idx, m in enumerate(models):
        agg = m["fixed"]["aggregate"]
        vals = [
            agg["forward"]["metrics_mean"]["vx_rmse_mps"],
            agg["turn"]["metrics_mean"]["yaw_rmse_radps"],
            agg["combined"]["metrics_mean"]["vx_rmse_mps"],
        ]
        offset = (idx - (len(models) - 1) / 2.0) * width
        ax_flat.bar(x + offset, vals, width=width, label=m["name"])
    ax_flat.set_xticks(x)
    ax_flat.set_xticklabels(bar_labels)
    ax_flat.set(ylabel="RMSE (m/s or rad/s)", title="Flat-terrain tracking trade-off")
    ax_flat.grid(True, axis="y", alpha=0.3)
    ax_flat.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        type=parse_model_spec,
        help="格式：name=fixed_eval_dir,robustness_eval_dir（可重复传入多个）",
    )
    parser.add_argument("--plot", type=Path, help="对比图 PNG 输出路径")
    parser.add_argument("--markdown-out", type=Path, help="Markdown 对比表输出路径")
    args = parser.parse_args()

    models = [load_model_results(name, fdir, rdir) for name, fdir, rdir in args.model]
    markdown = build_markdown(models)
    print(markdown)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
        print(f"Markdown 汇总已写入：{args.markdown_out}")
    if args.plot:
        plot_comparison(models, args.plot)
        print(f"对比图已写入：{args.plot}")


if __name__ == "__main__":
    main()
