"""Render a side-by-side MuJoCo comparison (Baseline vs. +Push+DR) under lateral pushes."""

import argparse
from pathlib import Path
import shutil

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from evaluate_fixed_commands import COMMANDS, set_fixed_command
from evaluate_robustness import (
    PUSH_START_STEP,
    PUSH_STEPS,
    horizontal_left_direction,
    load_environment,
    pulse_forces,
)
from replay_local import load_policy


BASE_DIR = Path(__file__).resolve().parent
BASELINE_CKPT = (
    BASE_DIR
    / "artifacts/go1-baseline-20261209-143342"
    / "Go1JoystickFlatTerrain-20261209-143348-baseline/checkpoints/000206438400"
)
PUSH_DR_CKPT = (
    BASE_DIR
    / "artifacts/go1-push-dr-20261216-062255"
    / "Go1JoystickFlatTerrain-20261216-062302-push_dr/checkpoints/000206438400"
)
DEFAULT_OUT_DIR = BASE_DIR / "eval_results"


def rollout_push_trajectory(env, policy, reset_fn, step_fn, command_name, delta_v, seed, steps):
    dt = float(env.dt)
    state = set_fixed_command(env, reset_fn(jax.random.PRNGKey(seed)), COMMANDS[command_name])
    rng = jax.random.PRNGKey(seed + 1)
    forces = pulse_forces(float(env._torso_mass), delta_v, dt)
    direction = None
    frames_data = []
    fallen = False

    for step_index in range(steps):
        if fallen:
            last = frames_data[-1]
            frames_data.append({**last, "step": step_index, "time_s": (step_index + 1) * dt, "pushing": False})
            continue

        if step_index == PUSH_START_STEP:
            direction = horizontal_left_direction(env, state)
        applied = np.zeros((env.mjx_model.nbody, 6), dtype=np.float32)
        pushing = PUSH_START_STEP <= step_index < PUSH_START_STEP + PUSH_STEPS
        if pushing:
            applied[env._torso_body_id, :3] = direction * forces[step_index - PUSH_START_STEP]
        state = state.replace(data=state.data.replace(xfrc_applied=jnp.asarray(applied)))

        rng, action_rng = jax.random.split(rng)
        action, _ = policy(state.obs, action_rng)
        state = step_fn(state, np.asarray(action, dtype=np.float32))

        vel = np.asarray(env.get_local_linvel(state.data), dtype=np.float32)
        up = np.asarray(env.get_upvector(state.data), dtype=np.float32)
        tilt = float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0))))
        fallen = bool(state.done)
        frames_data.append({
            "step": step_index,
            "time_s": (step_index + 1) * dt,
            "qpos": np.asarray(state.data.qpos, dtype=np.float64),
            "qvel": np.asarray(state.data.qvel, dtype=np.float64),
            "vx": float(vel[0]),
            "vy": float(vel[1]),
            "tilt_deg": tilt,
            "pushing": pushing,
            "fallen": fallen,
        })
        if not fallen:
            state = set_fixed_command(env, state, COMMANDS[command_name])

    return frames_data


def make_camera(mj_model):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = int(mj_model.jnt_bodyid[0])
    cam.distance = 1.65
    cam.azimuth = 135.0
    cam.elevation = -22.0
    return cam


def annotate_panel(img_array, title, rec, banner_h=44):
    h, w, _ = img_array.shape
    canvas = Image.new("RGB", (w, h + banner_h), (24, 28, 36))
    canvas.paste(Image.fromarray(img_array), (0, banner_h))
    draw = ImageDraw.Draw(canvas)

    status_color = (235, 240, 248)
    tag = ""
    if rec["fallen"]:
        status_color = (255, 95, 95)
        tag = " [FALLEN]"
    elif rec["pushing"]:
        status_color = (255, 195, 60)
        tag = " [LATERAL PUSH!]"
        draw.rectangle([2, banner_h + 2, w - 3, h + banner_h - 3], outline=(255, 195, 60), width=4)

    draw.text((8, 6), f"{title}{tag}", fill=status_color)
    draw.text(
        (8, 24),
        f"t={rec['time_s']:.2f}s  vx={rec['vx']:+.2f}  vy={rec['vy']:+.2f} m/s  tilt={rec['tilt_deg']:.1f}deg",
        fill=(195, 205, 220),
    )
    return canvas


def render_clip(mj_model, base_traj, tuned_traj, clip_label, width=360, height=240, stride=2):
    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    data = mujoco.MjData(mj_model)
    cam = make_camera(mj_model)
    frames = []
    keyframes = {}
    key_steps = {140: "Before Push (2.8s)", 155: "During Push (3.1s)", 180: "After Push +0.4s", 230: "After Push +1.4s"}

    header_h = 26
    for idx in range(0, len(base_traj), stride):
        rec_b = base_traj[idx]
        rec_t = tuned_traj[idx]

        data.qpos[:] = rec_b["qpos"]
        data.qvel[:] = rec_b["qvel"]
        mujoco.mj_forward(mj_model, data)
        renderer.update_scene(data, camera=cam)
        img_b = renderer.render()

        data.qpos[:] = rec_t["qpos"]
        data.qvel[:] = rec_t["qvel"]
        mujoco.mj_forward(mj_model, data)
        renderer.update_scene(data, camera=cam)
        img_t = renderer.render()

        panel_b = annotate_panel(img_b, "Baseline (No Push/DR)", rec_b)
        panel_t = annotate_panel(img_t, "+Push+DR (200M)", rec_t)

        combined = Image.new("RGB", (width * 2 + 4, panel_b.height + header_h), (14, 17, 22))
        draw = ImageDraw.Draw(combined)
        draw.text((10, 6), clip_label, fill=(130, 210, 255))
        combined.paste(panel_b, (0, header_h))
        combined.paste(panel_t, (width + 4, header_h))
        frames.append(combined)

        if idx in key_steps:
            keyframes[key_steps[idx]] = combined

    renderer.close()
    return frames, keyframes


def save_storyboard(keyframes_list, out_path: Path):
    if not keyframes_list:
        return
    cols = len(keyframes_list[0])
    rows = len(keyframes_list)
    sample = next(iter(keyframes_list[0].values()))
    w, h = sample.size
    pad = 8
    sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * (h + 24) + pad), (18, 21, 28))
    draw = ImageDraw.Draw(sheet)
    for r, kf_dict in enumerate(keyframes_list):
        for c, (label, img) in enumerate(kf_dict.items()):
            x = pad + c * (w + pad)
            y = pad + r * (h + 24)
            draw.text((x + 6, y + 4), label, fill=(230, 236, 245))
            sheet.paste(img, (x, y + 22))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=int, default=280, help="控制步数（280步=5.6秒，3.0s推扰）")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env_base, _ = load_environment(BASELINE_CKPT)
    env_dr, _ = load_environment(PUSH_DR_CKPT)
    pol_base = jax.jit(load_policy(BASELINE_CKPT))
    pol_dr = jax.jit(load_policy(PUSH_DR_CKPT))
    reset_base, step_base = jax.jit(env_base.reset), jax.jit(env_base.step)
    reset_dr, step_dr = jax.jit(env_dr.reset), jax.jit(env_dr.step)

    scenarios = [
        ("stand", 1.5, "Scenario 1: Stand + Lateral Push 1.5 m/s (148 N peak)"),
        ("forward", 2.0, "Scenario 2: Forward (0.8 m/s) + OOD Lateral Push 2.0 m/s (198 N peak)"),
    ]

    all_frames = []
    all_keyframes = []
    for cmd_name, dv, label in scenarios:
        print(f"Rolling out {label} ...", flush=True)
        traj_b = rollout_push_trajectory(env_base, pol_base, reset_base, step_base, cmd_name, dv, args.seed, args.steps)
        traj_t = rollout_push_trajectory(env_dr, pol_dr, reset_dr, step_dr, cmd_name, dv, args.seed, args.steps)
        print(
            f"  Baseline fallen={traj_b[-1]['fallen']} | +Push+DR fallen={traj_t[-1]['fallen']}",
            flush=True,
        )
        frames, keyframes = render_clip(env_base.mj_model, traj_b, traj_t, label, width=360, height=240, stride=2)
        all_frames.extend(frames)
        all_keyframes.append(keyframes)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gif_path = args.output_dir / "demo_baseline_vs_push_dr.gif"
    all_frames[0].save(
        gif_path,
        save_all=True,
        append_images=all_frames[1:],
        duration=40,  # 25 fps (stride=2 on 50 Hz)
        loop=0,
        optimize=True,
    )
    print(f"GIF 对比动画已写入：{gif_path} ({gif_path.stat().st_size / (1024*1024):.2f} MB)")

    storyboard_path = args.output_dir / "demo_storyboard.png"
    save_storyboard(all_keyframes, storyboard_path)
    print(f"关键帧总览图已写入：{storyboard_path}")

    if shutil.which("ffmpeg"):
        import mediapy as media
        mp4_path = args.output_dir / "demo_baseline_vs_push_dr.mp4"
        media.write_video(str(mp4_path), [np.asarray(f) for f in all_frames], fps=25)
        print(f"MP4 对比视频已写入：{mp4_path}")


if __name__ == "__main__":
    main()
