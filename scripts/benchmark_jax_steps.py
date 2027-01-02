"""Bounded throughput test of JAX NumberGrid, no learner, model or tracker.

Use the same script, JAX build, GPU, maps and seed in both worktrees.
    bash scripts/run_gpu.sh scripts/benchmark_jax_steps.py --map default-blue-dragon --output ...json
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

from numbergrid_config import make_config
from stoix.envs.number_grid import CONTINUE, DEFEND, REST, SHOOT, NumberGrid, load_map, wrap_wall_action_mask
from stoix.utils.make_env import apply_core_wrappers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--control", action="store_true", help="Also test attacks and resting from the mixed start.")
    args = parser.parse_args()
    if args.samples < 3 or args.output.exists():
        parser.error("Use a fresh output file and at least three samples.")
    if jax.default_backend() != "gpu":
        raise RuntimeError("Run on the local JAX GPU backend")
    start = time.perf_counter()
    game = load_map(args.map)
    config = make_config(map_config=game, seed=args.seed)
    base = NumberGrid(map_config=game)
    env = apply_core_wrappers(wrap_wall_action_mask(base), config)
    batch, length = config.arch.num_envs, config.system.rollout_length
    assert (batch, length) == (250, 100)
    keys = jax.random.split(jax.random.PRNGKey(args.seed), batch)
    rng = np.random.default_rng(args.seed)

    # Predraw action ranks. At most steps prefer walking or attacking, otherwise
    # sample all available actions. All choices use the live environment mask.
    ranks = rng.integers(1, 16384, size=(length, batch, base.num_actions), dtype=np.int32)
    ranks[:, :, :DEFEND] += (rng.random((length, batch, 1)) < .8).astype(np.int32) * 16384
    weights = jnp.asarray(ranks)
    state, ts = jax.jit(env.reset)(keys)
    natural = (state, ts.observation["action_mask"])

    def enter(s, i):
        eligible = s.alive & (base.enemy_counts > 0)
        # Only even rows start in combat. Use their ordinal so maps with an
        # even number of enemies visit the odd-numbered stacks as well.
        idx = jnp.argmax(jnp.cumsum(eligible) > (i // 2) % jnp.maximum(jnp.sum(eligible), 1))
        battle = base._begin_battle(s.replace(enemy=idx.astype(jnp.int32)))
        return jax.tree.map(lambda a, b: jnp.where((i % 2 == 0) & eligible.any(), a, b), battle, s)

    @jax.jit
    def mixed_start(state):
        s = jax.vmap(enter)(state.unwrapped_state, jnp.arange(batch))
        wrapper = state.base_env_state
        rng_state = wrapper.base_env_state.replace(base_env_state=s)
        return state.replace(base_env_state=wrapper.replace(base_env_state=rng_state)), jax.vmap(base.action_mask)(s)

    mixed = mixed_start(state)
    jax.block_until_ready((natural, mixed, weights))
    roster = mixed[0].unwrapped_state
    enemies, in_battle = jax.device_get((roster.enemy, roster.in_battle))
    combat_starts = int(in_battle.sum())
    unique_enemies = int(np.unique(enemies[in_battle]).size)
    if combat_starts != batch // 2:
        raise ValueError(f"Expected {batch // 2} initial battles, got {combat_starts}.")

    def advance(carry, draw):
        s, mask = carry
        actions = jnp.argmax(jnp.where(mask, draw, 0), axis=-1).astype(jnp.int32)
        nxt, timestep = env.step(s, actions)
        metrics = timestep.extras["episode_metrics"]
        record = (actions, metrics["battle_transition"], metrics["automatic_battle_transition"],
                  jnp.sum(timestep.observation["observation"], axis=-1), timestep.reward,
                  jnp.sum(metrics["campaign_events"], axis=-1), mask.any(axis=-1))
        return (nxt, timestep.observation["action_mask"]), record

    @jax.jit
    def rollout(initial, draws):
        return jax.lax.scan(advance, initial, draws)

    compile_start = time.perf_counter()
    print(f"{args.map}: compiling on {jax.devices()[0].device_kind}", flush=True)
    compiled = rollout.lower(natural, weights).compile()
    result = dict(map=args.map, jax=jax.__version__, gpu=jax.devices()[0].device_kind,
                  seed=args.seed, batch=batch, length=length, samples=args.samples,
                  combat_starts=combat_starts, unique_enemies=unique_enemies,
                  prepare_s=compile_start-start, compile_s=time.perf_counter()-compile_start,
                  priorities_sha256=hashlib.sha256(ranks.tobytes()).hexdigest())
    inputs = {"reset": (natural, weights), "mixed": (mixed, weights)}
    if args.control:
        # Match workloads independently of changing movement prices or inventory.
        # Prefer basic attacks in battle, otherwise defend, continue or rest.
        control = ranks.copy()
        control[:, :, SHOOT:DEFEND] += 65536
        control[:, :, [DEFEND, CONTINUE, REST]] = 65535
        result["control_priorities_sha256"] = hashlib.sha256(control.tobytes()).hexdigest()
        inputs["control"] = (mixed, jnp.asarray(control))
    for name, args_in in inputs.items():
        _, info = jax.block_until_ready(compiled(*args_in))
        actions, battles, automatic, obs, rewards, _, valid = jax.device_get(info)
        assert np.isfinite(obs).all() and np.isfinite(rewards).all() and valid.all()
        result[name] = dict(actions_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
                            battles=int(battles.sum()), automatic=int(automatic.sum()),
                            longest_per_step=int(battles.max(axis=-1).sum()), seconds=[])
    # Give every workload a second warm-up. Reverse the order on every repeat.
    for i in range(args.samples + 1):
        for name in (list(inputs) if i % 2 else list(reversed(inputs))):
            t = time.perf_counter()
            result_step = jax.block_until_ready(compiled(*inputs[name]))
            dt = time.perf_counter() - t
            del result_step
            if i:
                result[name]["seconds"].append(dt)
    for name in inputs:
        sample = result[name]
        sample["median_sps"] = batch * length / statistics.median(sample["seconds"])
        print(f"{args.map}: {name} {sample['median_sps']:.1f} steps/s, automatic={sample['automatic']}", flush=True)
    result["elapsed_s"] = time.perf_counter() - start
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
