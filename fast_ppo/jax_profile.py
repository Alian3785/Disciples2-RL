"""Train the native CUDA March campaigns with the project's Stoix FF-PPO learner."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from omegaconf import OmegaConf

from numbergrid_config import make_config
from numbergrid_tracking import NumberGridTracking, add_tracking_arguments
from stoix.systems.ppo.anakin.ff_ppo import learner_setup, set_time_fraction
from profile_env import MarchEnv
from profile_spec import build, MAPS, METRICS, ROOT
import march


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def params_bytes(state):
    params = jax.tree.map(lambda x: np.asarray(x)[0, 0], state.params)
    if not all(np.isfinite(v).all() for v in jax.tree.leaves(params)):
        raise ArithmeticError("Non-finite PPO weights")
    return serialization.to_bytes(params)


def prepare(env, args):
    cfg = make_config(None, seed=args.seed, map_config=env.spec.game_map,
                      training_seconds=args.seconds)
    keys = tuple(jax.random.split(jax.random.PRNGKey(args.seed), 3))
    learner, _, state = learner_setup(env, keys, cfg)
    if cfg.system.action_dim != len(env.spec.actions):
        raise ValueError("Actor head and CUDA action vocabulary disagree")
    if cfg.arch.num_envs != 250 or cfg.system.rollout_length != 100:
        raise ValueError("Unexpected NumberGrid batch for this comparison")
    obs = state.timestep.observation
    raw = np.asarray(obs["observation"]).reshape(-1, env.spec.size)
    if not np.isfinite(raw).all() or not np.asarray(obs["action_mask"]).any(axis=-1).all():
        raise ValueError("CUDA reset returned an invalid observation or action mask")
    if np.asarray(state.timestep.extras["episode_metrics"]["profile"])[..., ix("error")].any():
        raise ValueError("CUDA reset failed")
    layout = env.spec.layout
    start = march.board.start_metadata()
    leader = int(start["slot"])
    levels = raw[:, layout["growth"][0]+5*leader+1]
    np.testing.assert_allclose(levels, start["level"]/100., atol=1e-6)
    if args.map == march.SALTY:
        import march_skills
        assert start["level"] == 4 and start["key"] == "duke"
        assert np.all(raw[:, layout["skills"][0]+march_skills.INDEX["leadership"]] == 1.)
    np.testing.assert_allclose(raw[0, :2], np.asarray(start["at_yx"])/(march.board.WIDTH-1), atol=1e-6)
    print(f"Checked CUDA reset for {args.map}: level {start['level']}, "
          f"{env.spec.size} features, {len(env.spec.actions)} commands", flush=True)

    def chunk(state, remaining):
        if cfg.system.decay_learning_rates:
            state = set_time_fraction(state, remaining)
        result = learner(state)
        losses = {k: jnp.mean(v) for k, v in result.train_metrics.items()}
        metrics = result.episode_metrics["profile"].reshape(-1, len(METRICS))
        return result.learner_state, losses, metrics

    jax.block_until_ready(state)
    compiled = jax.jit(chunk, donate_argnums=(0,)).lower(state, np.float32(1)).compile()
    return cfg, compiled, state


def ix(name):
    return METRICS.index(name)


class Summary:
    """Aggregate only completed episodes. The window resets on a chart point."""

    def __init__(self):
        self.recent = deque(maxlen=100)
        self.total = np.zeros(len(METRICS), np.float64)
        self.peak = self.total.copy()
        self.start = self.total.copy()
        self.first = {}
        self.samples = 0
        self.last_step = 0
        self.last_seconds = 0.
        self.elapsed = 0.
        self.updates = 0
        self.losses = {}

    def add(self, rows, losses, elapsed):
        if rows[:, ix("error")].any():
            i = np.flatnonzero(rows[:, ix("error")])[0]
            raise RuntimeError(f"CUDA step error {rows[i, ix('error')]} at step {self.samples+i+1}")
        self.losses = {k: float(v) for k, v in losses.items()}
        if not np.isfinite(rows).all() or not all(map(math.isfinite, self.losses.values())):
            raise FloatingPointError("Non-finite rollout or PPO loss")
        self.elapsed += elapsed
        self.updates += 1
        self.samples += len(rows)
        done = rows[:, ix("done")] != 0
        eps = rows[done]
        if len(eps):
            self.recent.extend(eps)
            self.total += eps.sum(axis=0, dtype=np.float64)
            self.peak = np.maximum(self.peak, eps.max(axis=0))
            for name in ("win", "towns", "kill", "key"):
                if name not in self.first and eps[:, ix(name)].max() > 0:
                    i = np.flatnonzero(done & (rows[:, ix(name)] > 0))[0]
                    self.first[name] = dict(update=self.updates, seconds=self.elapsed,
                                            step=int(self.samples-len(rows)+i+1))
        return dict(update=self.updates, training_steps=self.samples,
                    training_seconds=self.elapsed, elapsed=elapsed,
                    episodes=len(eps), wins=int(eps[:, ix("win")].sum()),
                    max_journal=int(rows[:, ix("journal")].max()),
                    means=dict(zip(METRICS[4:ix("error")],
                                   eps[:, 4:ix("error")].mean(axis=0).tolist())) if len(eps) else {},
                    losses=self.losses)

    def result(self):
        def stats(v):
            return {k: float(v[ix(k)]) for k in METRICS[1:ix("error")]}
        return dict(training_steps=self.samples, training_seconds=self.elapsed, updates=self.updates,
                    mean_steps_per_second=self.samples/max(1e-8, self.elapsed),
                    episodes=int(self.total[ix("done")]), wins=int(self.total[ix("win")]),
                    totals=stats(self.total), maxima=stats(self.peak), first=self.first,
                    recent=stats(np.mean(self.recent, axis=0)) if self.recent else {},
                    losses=self.losses)

    def log(self, tracking):
        window = self.total-self.start
        n = max(1, window[ix("done")])
        rate = (self.samples-self.last_step)/(self.elapsed-self.last_seconds)
        data = {"training_steps": self.samples, "performance/steps_per_second": rate,
                "campaign/mean_seconds_per_million_steps": self.elapsed*1e6/self.samples,
                "campaign/window/victory_rate": window[ix("win")]/n,
                "campaign/window/defeat_rate": window[ix("lost")]/n,
                "campaign/window/timeout_rate": (window[ix("done")]-window[ix("win")]-window[ix("lost")])/n,
                "campaign/window/episodes": int(window[ix("done")]),
                "campaign/window/enemy_squads": window[ix("squads")]/n,
                "campaign/window/personal": window[ix("personal")]/n,
                **{"train/"+k: v for k, v in self.losses.items()}}
        if self.recent:
            recent = self.result()["recent"]
            data.update({"rollout/ep_rew_mean": recent["return"], "rollout/ep_len_mean": recent["length"]})
            data.update({"cuda/recent_"+k: v for k, v in recent.items()})
        tracking.log(data)
        self.start = self.total.copy()
        self.last_step, self.last_seconds = self.samples, self.elapsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, choices=MAPS)
    parser.add_argument("--seconds", type=float, default=600.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block", type=int, default=1, choices=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="Compile both kernels and learner, without updates")
    add_tracking_arguments(parser)
    a = parser.parse_args(argv)
    if not math.isfinite(a.seconds) or a.seconds <= 0 or not 0 <= a.seed < 2**31:
        parser.error("Use a positive time budget and seed in 0..2^31-1")
    if a.summary_interval <= 0:
        parser.error("--summary-interval must be positive")
    if a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())):
        parser.error("--output must be new or empty")
    return a


def train(args, output, env, prepare_start):
    spec = env.spec
    cfg, compiled, state = prepare(env, args)
    setup_seconds = time.perf_counter()-prepare_start
    batch = cfg.arch.num_envs*cfg.system.rollout_length
    if args.summary_interval % batch:
        raise ValueError(f"--summary-interval must be divisible by {batch}")
    descriptor = dict(map=args.map, backend="cuda_march", policy="stoix_ff_ppo", seed=args.seed,
                      budget_seconds=args.seconds, gpu=env.gpu.name, sm=env.gpu.sm, jax=jax.__version__,
                      signature=march.signature(spec.source), cubin=env.gpu.build_id, block=args.block,
                      hp_thresholds=env.hp_thresholds,
                      days=march.MAX_DAYS, limit=march.LIMIT, parties=len(getattr(march.board, "CONTROL", [0])),
                      planters=march.PLANTERS if args.map in march.SAGA else "not_present",
                      start=march.board.start_metadata(), target=march.board.target_metadata(),
                      prepare_seconds=setup_seconds, batch=batch, reference_features=spec.reference_size,
                      features=spec.size, reference_actions=spec.reference_actions, actions=len(spec.actions))
    print(json.dumps(descriptor, ensure_ascii=False, default=str), flush=True)
    save(output/"profile.json", dict(descriptor, layout=spec.layout, vocabulary=spec.actions,
                                     constants=spec.constants))
    save(output/"config.json", OmegaConf.to_container(cfg, resolve=True))
    if args.check_only:
        save(output/"status.json", dict(phase="checked", **descriptor))
        return
    initial = hashlib.sha256(params_bytes(state)).hexdigest()
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (Path(__file__), ROOT/"profile_env.py", ROOT/"profile_spec.py",
                         ROOT.parent/"stoix/systems/ppo/anakin/ff_ppo.py", ROOT.parent/"numbergrid_config.py")}
    sources["cuda"] = descriptor["signature"]
    summary = Summary()
    with NumberGridTracking(args) as tracker:
        tracker.start(output, OmegaConf.to_container(cfg, resolve=True), spec.game_map, sources)
        tracker.metadata["campaign_metrics"] = dict(episode_window=100, local_series="charts.jsonl",
            source="CUDA March, completed campaigns only, direct wins exclude summons and garrison")
        print(f"Starting {args.map}: {args.seconds:g}s after compile, {batch} decisions/update", flush=True)
        started = datetime.now(timezone.utc).isoformat()
        with (output/"updates.jsonl").open("x", encoding="utf-8") as stream:
            while summary.elapsed < args.seconds:
                remaining = np.float32(1.-summary.elapsed/args.seconds)
                before = time.perf_counter()
                state, losses, metrics = jax.block_until_ready(compiled(state, remaining))
                elapsed = time.perf_counter()-before
                row = summary.add(np.asarray(metrics), losses, elapsed)
                stream.write(json.dumps(row, allow_nan=False)+"\n")
                if summary.samples % args.summary_interval == 0 or summary.elapsed >= args.seconds:
                    summary.log(tracker)
                if (summary.updates == 1 or int(summary.elapsed/15) != int((summary.elapsed-elapsed)/15)
                        or summary.elapsed >= args.seconds):
                    stream.flush()
                    progress = summary.result()
                    save(output/"status.json", dict(phase="training", **progress))
                    mean = progress["recent"].get("squads", 0.)
                    print(f"{summary.elapsed:.2f}s {summary.samples:,} steps "
                          f"{progress['mean_steps_per_second']:,.0f} SPS "
                          f"{progress['wins']}/{progress['episodes']} wins, recent squads {mean:.2f}",
                          flush=True)
        weights = params_bytes(state)
        final = hashlib.sha256(weights).hexdigest()
        if final == initial:
            raise RuntimeError("The learner did not update its parameters")
        (output/"agent.msgpack").write_bytes(weights)
        result = dict(**descriptor, **summary.result(), started=started, initial_sha256=initial,
                      weights_sha256=final, finished=datetime.now(timezone.utc).isoformat())
        tracker.summary({k: result[k] for k in ("episodes", "wins", "training_steps", "mean_steps_per_second")})
    result["tracking"] = tracker.metadata
    save(output/"results.json", result)
    save(output/"status.json", dict(phase="complete", **result))
    if tracker.metadata["url"]:
        print("Charts: " + tracker.metadata["url"])


def main(argv=None):
    args = parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBERGRID_COMET_VIEW_SCOPE"] = args.comet_project
    save(output/"status.json", dict(phase="compiling", map=args.map, seconds=args.seconds))
    begin = time.perf_counter()
    env = MarchEnv(build(args.map, args.seed), args.block)
    try:
        train(args, output, env, begin)
    finally:
        env.close()


if __name__ == "__main__":
    main()
