"""Export a Brax Go1 actor to standalone NumPy weights (.npz) and benchmark 50 Hz CPU latency."""

import argparse
import json
from pathlib import Path
import time

from brax.training.agents.ppo import checkpoint as ppo_checkpoint
import jax
import jax.numpy as jnp
import numpy as np

from replay_local import load_policy


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent
    / "artifacts/go1-push-dr-20261216-062255"
    / "Go1JoystickFlatTerrain-20261216-062302-push_dr"
    / "checkpoints/000206438400"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "eval_results/deployment_benchmark"


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(np.clip(-x, -80.0, 80.0)))


class StandaloneNumpyActor:
    """Framework-free NumPy actor (zero JAX/Brax dependency at deployment time)."""

    def __init__(self, weights: dict):
        self.obs_mean = weights["obs_mean"].astype(np.float32)
        self.obs_std = weights["obs_std"].astype(np.float32)
        self.clip_obs = float(weights["clip_obs"])
        self.layers = []
        idx = 0
        while f"w_{idx}" in weights:
            self.layers.append(
                (weights[f"w_{idx}"].astype(np.float32), weights[f"b_{idx}"].astype(np.float32))
            )
            idx += 1
        self.action_size = int(weights["action_size"])

    def __call__(self, state_obs: np.ndarray) -> np.ndarray:
        x = (state_obs.astype(np.float32) - self.obs_mean) / self.obs_std
        if self.clip_obs > 0:
            x = np.clip(x, -self.clip_obs, self.clip_obs)
        for w, b in self.layers[:-1]:
            x = silu(x @ w + b)
        w_out, b_out = self.layers[-1]
        logits = x @ w_out + b_out
        loc = logits[..., : self.action_size]
        return np.tanh(loc)


def export_actor_npz(checkpoint_dir: Path, npz_path: Path) -> dict:
    net_cfg = json.loads((checkpoint_dir / "ppo_network_config.json").read_text(encoding="utf-8"))
    action_size = int(net_cfg["action_size"])
    params = ppo_checkpoint.load(checkpoint_dir)
    obs_norm, policy_params = params[0], params[1]["params"]

    weights = {
        "obs_mean": np.asarray(obs_norm.mean["state"], dtype=np.float32),
        "obs_std": np.asarray(obs_norm.std["state"], dtype=np.float32),
        "clip_obs": np.array(0.0, dtype=np.float32),
        "action_size": np.array(action_size, dtype=np.int32),
    }

    layer_names = sorted(policy_params.keys(), key=lambda name: int(name.split("_")[-1]))
    for idx, name in enumerate(layer_names):
        weights[f"w_{idx}"] = np.asarray(policy_params[name]["kernel"], dtype=np.float32)
        weights[f"b_{idx}"] = np.asarray(policy_params[name]["bias"], dtype=np.float32)

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **weights)
    return weights


def verify_equivalence(jax_policy, np_actor: StandaloneNumpyActor, num_samples: int = 100) -> float:
    rng = np.random.default_rng(42)
    key = jax.random.PRNGKey(0)
    max_diff = 0.0
    for _ in range(num_samples):
        state = rng.normal(size=(48,)).astype(np.float32)
        obs = {"state": jnp.asarray(state), "privileged_state": jnp.zeros((123,), dtype=jnp.float32)}
        jax_action, _ = jax_policy(obs, key)
        np_action = np_actor(state)
        diff = float(np.max(np.abs(np.asarray(jax_action) - np_action)))
        max_diff = max(max_diff, diff)
    return max_diff


def benchmark_latency(fn, warmup: int, runs: int) -> dict:
    for _ in range(warmup):
        fn()
    times_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms[i] = (time.perf_counter() - t0) * 1000.0
    mean_ms = float(np.mean(times_ms))
    return {
        "runs": runs,
        "mean_ms": mean_ms,
        "std_ms": float(np.std(times_ms)),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "p99_ms": float(np.percentile(times_ms, 99)),
        "max_ms": float(np.max(times_ms)),
        "throughput_hz": float(1000.0 / mean_ms),
        "meets_50hz_budget_20ms": bool(np.percentile(times_ms, 99) < 20.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--runs", type=int, default=2000)
    args = parser.parse_args()

    ckpt = args.checkpoint.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.output_dir / "go1_push_dr_actor.npz"

    weights = export_actor_npz(ckpt, npz_path)
    np_actor = StandaloneNumpyActor(weights)
    jax_policy = jax.jit(load_policy(ckpt))

    max_abs_diff = verify_equivalence(jax_policy, np_actor, num_samples=100)
    if max_abs_diff > 1e-4:
        raise RuntimeError(f"导出权重与原 JAX 策略误差过大：max_abs_diff={max_abs_diff}")

    sample_state = np.zeros((48,), dtype=np.float32)
    sample_obs = {"state": jnp.asarray(sample_state), "privileged_state": jnp.zeros((123,), dtype=jnp.float32)}
    sample_key = jax.random.PRNGKey(0)

    def run_jax():
        act, _ = jax_policy(sample_obs, sample_key)
        act.block_until_ready()

    def run_numpy():
        np_actor(sample_state)

    jax_stats = benchmark_latency(run_jax, warmup=50, runs=args.runs)
    np_stats = benchmark_latency(run_numpy, warmup=100, runs=args.runs)

    report = {
        "checkpoint": str(ckpt),
        "exported_npz": str(npz_path),
        "exported_size_kb": round(npz_path.stat().st_size / 1024.0, 2),
        "param_count": int(sum(w.size + b.size for w, b in np_actor.layers)),
        "equivalence_max_abs_diff_100samples": max_abs_diff,
        "control_freq_target_hz": 50.0,
        "control_budget_ms": 20.0,
        "jax_jit_cpu_latency": jax_stats,
        "standalone_numpy_cpu_latency": np_stats,
    }
    report_path = args.output_dir / "latency_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
