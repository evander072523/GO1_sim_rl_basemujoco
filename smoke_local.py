"""Check that the upstream Go1 environment advances on a local CPU."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from brax.training.acme import running_statistics, specs
from brax.training.agents.ppo import checkpoint, networks
import jax
import jax.numpy as jnp
import mujoco
from mujoco_playground import registry
from mujoco_playground.config import locomotion_params
import numpy as np

from replay_local import load_policy, replay


def check_checkpoint(env, state):
    config = locomotion_params.brax_ppo_config("Go1JoystickFlatTerrain", "jax")
    factory = partial(networks.make_ppo_networks, **config.network_factory)
    obs_sizes = {name: value.shape for name, value in state.obs.items()}
    obs_specs = {name: specs.Array(value.shape, value.dtype) for name, value in state.obs.items()}
    model = factory(obs_sizes, env.action_size)
    policy_key, value_key = jax.random.split(jax.random.PRNGKey(1))
    params = (
        running_statistics.init_state(obs_specs),
        model.policy_network.init(policy_key),
        model.value_network.init(value_key),
    )
    network_config = checkpoint.network_config(obs_sizes, env.action_size, True, factory)
    with TemporaryDirectory(prefix="go1-ppo-smoke-") as directory:
        checkpoint.save(directory, 0, params, network_config)
        policy = load_policy(Path(directory) / "000000000000")
        metrics = replay(env, state, policy, steps=3, seed=2)
    assert metrics["steps"] == 3, metrics
    print("PPO checkpoint save, restore, and 3 CPU inference steps passed (untrained weights).")


def main():
    print(f"MuJoCo {mujoco.__version__}, JAX {jax.__version__}, {jax.devices()}")
    env = registry.load("Go1JoystickFlatTerrain", config_overrides={"impl": "jax"})
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)

    start = time.perf_counter()
    state = reset(jax.random.PRNGKey(0))
    previous_time = float(state.data.time)
    action = jnp.zeros(env.action_size)
    for _ in range(10):
        state = step(state, action)

    actual_time = float(state.data.time) - previous_time
    np.testing.assert_allclose(actual_time, 10 * env.dt, atol=1e-5)
    assert np.isfinite(np.asarray(state.data.qpos)).all()
    assert np.isfinite(np.asarray(state.reward)).all()

    print(f"actor observation shape: {state.obs['state'].shape}")
    print(f"critic observation shape: {state.obs['privileged_state'].shape}")
    print(f"action shape: {action.shape}, control dt: {env.dt:g} s")
    print(f"10 steps advanced {actual_time:.3f} s; wall time with JIT: {time.perf_counter() - start:.1f} s")
    check_checkpoint(env, state)
    print("CPU smoke test passed.")


if __name__ == "__main__":
    main()
