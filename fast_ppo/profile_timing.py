"""Time the CUDA parts of the March profile on identical pre-recorded actions.

No model is created or updated. First run the masked FFI check, then feed the
same actions from the same state directly to the kernels with CUDA events.
The direct timings exclude JAX, random sampling and validation reductions.
"""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys
import time

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np

from cuda_driver import DEV, I, P, REF, S
from profile_checks import rollout
from profile_env import MarchEnv
from profile_spec import build, MAPS, METRICS


def event_times(env, initial, actions, expected, last):
    """Time the original, uninstrumented kernels and verify their outputs."""
    gpu = env.gpu
    steps, n = actions.shape
    state = gpu.upload(initial)
    commands = gpu.upload(actions)
    obs_size, mask_size = n*env.spec.size*4, n*len(env.spec.actions)
    obs, final, mask = gpu.alloc(obs_size), gpu.alloc(obs_size), gpu.alloc(mask_size)
    stats = gpu.alloc(expected.nbytes)
    stats_size = n*len(METRICS)*4
    a, metrics = DEV(), DEV()
    step = gpu.prepare("profile_advance", n, 1, I(n), state, a, obs, mask, metrics, final)
    grid = gpu.prepare("profile_grid", n, 128, state, obs)
    events = []
    times = np.zeros((steps, 3))
    try:
        for i in range(steps*3+1):
            event = P()
            gpu.call("cuEventCreate", REF(event), 0)
            events.append(event)
        gpu.sync()
        gpu.call("cuEventRecord", events[0], None)
        for t in range(steps):
            a.value = commands.value + t*n*4
            metrics.value = stats.value + t*stats_size
            for ptr, size in ((obs, obs_size), (mask, mask_size), (metrics, stats_size),
                              (final, obs_size)):
                gpu.call("cuMemsetD8Async", ptr, 0, S(size), None)
            gpu.call("cuEventRecord", events[3*t+1], None)
            step()
            gpu.call("cuEventRecord", events[3*t+2], None)
            grid()
            gpu.call("cuEventRecord", events[3*t+3], None)
        gpu.sync()
        ms = ctypes.c_float()
        for i, (start, end) in enumerate(zip(events, events[1:])):
            gpu.call("cuEventElapsedTime", REF(ms), start, end)
            times.flat[i] = ms.value
    finally:
        for event in events:
            gpu.call("cuEventDestroy_v2", event)
    np.testing.assert_array_equal(gpu.download(stats, expected.shape, np.float32), expected)
    for k, ptr in (("observation", obs), ("action_mask", mask)):
        target = np.asarray(last.observation[k])
        np.testing.assert_array_equal(gpu.download(ptr, target.shape, target.dtype), target)
    # Includes event and dispatch overhead. Each measurement is one whole
    # batch of simultaneous decisions, not a sum of per-lane thread times.
    return dict(batch_ms=dict(zip(("clear", "advance", "grid"), times.mean(axis=0).tolist())),
                advance_ms_p50_p95=np.percentile(times[:, 1], [50, 95]).tolist(),
                direct_sps=round(1000*n*steps/times.sum()), replay_match=True)


def measure(env, n, chunks):
    state, ts = env.reset(jnp.arange(n))
    key = jax.random.PRNGKey(42)
    run = rollout(env, 100).lower(state, ts, key).compile()
    (state, ts, key), _ = jax.block_until_ready(run(state, ts, key))
    initial = np.array(state, copy=True)
    records, commands = [], []
    elapsed = 0.
    for _ in range(chunks):
        before = time.perf_counter()
        (state, ts, key), (rows, valid, action) = jax.block_until_ready(run(state, ts, key))
        elapsed += time.perf_counter()-before
        if not np.all(np.asarray(valid)) or np.any(np.asarray(rows)[:, :, METRICS.index("error")]):
            raise ValueError("Invalid sampled trajectory")
        records.append(np.asarray(rows))
        commands.append(np.asarray(action, dtype=np.int32))
    actions, metrics = np.concatenate(commands), np.concatenate(records)
    return dict(envs=n, block=1, session_bytes=4*env.words, transitions=int(actions.size),
                ffi_random_sps=round(actions.size/elapsed),
                **event_times(env, initial, actions, metrics, ts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", choices=MAPS, required=True)
    parser.add_argument("--envs", type=int, nargs="+", default=[250])
    parser.add_argument("--chunks", type=int, default=5)
    args = parser.parse_args()
    if args.chunks < 1 or min(args.envs) < 1:
        parser.error("Use positive chunks and envs")
    spec = build(args.map, 42)
    for n in args.envs:
        env = MarchEnv(spec, lanes=1)
        try:
            print(json.dumps(measure(env, n, args.chunks)), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
