"""GPU checks for the CUDA March / Stoix boundary, without any weight updates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np
from profile_env import MarchEnv
from profile_spec import build, MAPS, METRICS


def rollout(env, length):
    @jax.jit
    def run(state, ts, key):
        def step(carry, _):
            state, ts, key = carry
            key, choose = jax.random.split(key)
            mask = ts.observation["action_mask"]
            a = jnp.argmax(jnp.where(mask, jax.random.uniform(choose, mask.shape), -1), axis=-1)
            state, ts = env.step(state, a)
            obs = ts.observation["observation"]
            rows = ts.extras["episode_metrics"]["profile"]
            valid = jnp.all(jnp.isfinite(obs)) & jnp.all(ts.observation["action_mask"].any(axis=-1))
            return (state, ts, key), (rows, valid, a)
        return jax.lax.scan(step, (state, ts, key), None, length)
    return run


def check(env, lanes, count, chunks):
    env.functions["lanes"] = np.int64(lanes)
    state, ts = env.reset(jnp.arange(count))
    start = np.asarray(ts.observation["observation"])
    np.testing.assert_array_equal(start, np.broadcast_to(start[0], start.shape))
    np.testing.assert_allclose(start[0, :2], np.array(env.spec.game_map["agent_position"]) /
                               (env.spec.game_map["size"] - 1), atol=1e-6)
    assert np.isfinite(start).all() and np.asarray(ts.observation["action_mask"]).any(axis=1).all()
    key = jax.random.PRNGKey(42)
    run = rollout(env, 100).lower(state, ts, key).compile()
    times, episodes, journal = [], 0, 0
    digest = hashlib.sha256()
    for _ in range(chunks+1):
        tic = time.perf_counter()
        (state, ts, key), (rows, valid, a) = jax.block_until_ready(run(state, ts, key))
        times.append(time.perf_counter()-tic)
        metrics = np.asarray(rows)
        if not np.all(np.asarray(valid)) or not np.isfinite(metrics).all():
            raise ValueError("Non-finite observation/reward or empty action mask")
        errors = metrics[:, :, METRICS.index("error")]
        if errors.any():
            i, j = np.argwhere(errors)[0]
            raise ValueError(f"CUDA step validation error {errors[i,j]} at {len(times)}/{i}/{j}")
        done = metrics[:, :, METRICS.index("done")] != 0
        episodes += int(done.sum())
        journal = max(journal, int(metrics[:, :, METRICS.index("journal")].max()))
        digest.update(metrics.tobytes())
        digest.update(np.asarray(a).tobytes())
    for v in ts.observation.values():
        digest.update(np.asarray(v).tobytes())
    return dict(block=lanes, digest=digest.hexdigest(), transitions=(chunks+1)*100*count,
                episodes=episodes, journal=journal, steps_per_second=round(chunks*100*count/sum(times[1:])),
                seconds=times[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", choices=MAPS, required=True)
    parser.add_argument("--blocks", nargs="+", type=int, default=[32, 8, 4, 2, 1])
    parser.add_argument("--chunks", type=int, default=5)
    parser.add_argument("--envs", type=int, default=250)
    args = parser.parse_args()
    if args.chunks < 1 or args.envs < 1 or not all(1 <= n <= 32 for n in args.blocks):
        parser.error("Use positive chunks/envs and blocks in 1..32")
    env = MarchEnv(build(args.map, 42))
    try:
        prev = None
        for n in args.blocks:
            report = check(env, n, args.envs, args.chunks)
            print(json.dumps(report), flush=True)
            if prev is not None and report["digest"] != prev:
                raise ValueError("Block size changed actions, rewards, observations or metrics")
            prev = report["digest"]
    finally:
        env.close()


if __name__ == "__main__":
    main()
