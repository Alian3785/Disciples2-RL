"""Train one March policy by PPO from random weights under a wall-clock budget."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import march
import train


def now():
    return datetime.now(timezone.utc).isoformat()


def evaluate(g, mode, n, seed):
    """Split long runs into short GPU calls while keeping absolute episode IDs."""
    g.gpu.clear(g.counts, g.counter_bytes)
    g.seed.value = seed
    g.eval_mode.value = mode
    assert n % g.par.control == 0
    for first in range(0, n, g.par.control):
        g.index.value = first
        g.sample()
    return train.metrics(g.gpu.download(g.counts, len(g.counters), np.uint64), n, arena=march)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faction", choices=march.FACTIONS, default="undead_hordes")
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--seed", type=int, default=202612401)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--observations", choices=("campaign", *march.PPO_VIEWS), default="campaign")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=.9997)
    parser.add_argument("--gae", type=float, default=.997)
    parser.add_argument("--vf", type=float, default=.025)
    parser.add_argument("--clip", type=float, default=.2)
    parser.add_argument("--lr", type=float, default=.007)
    parser.add_argument("--final-lr", type=float, default=.00015)
    parser.add_argument("--entropy", type=float, default=.016)
    parser.add_argument("--final-entropy", type=float, default=.0002)
    parser.add_argument("--branch-entropy", type=float, default=1.,
                        help="Multiplier of the PPO entropy coefficient at binary building forks")
    args = parser.parse_args()
    if args.seconds <= 0 or not 0 <= args.seed < 2**31:
        parser.error("Use a positive budget and a 31-bit seed.")
    if not all(np.isfinite(v) and v >= 0 for v in (args.vf, args.entropy, args.final_entropy)):
        parser.error("Value loss and entropy coefficients must be finite and nonnegative.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out = args.output or train.ROOT / "runs" / f"pure_ppo_{args.faction}_{stamp}"

    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def record(row):
        with (out / "curve.jsonl").open("a", encoding="utf-8") as file:
            print(json.dumps(row), file=file)

    setup = perf_counter()
    # Keep the campaign map, gate, horizon and distance ranking. With the new
    # observations, also start with exactly equal logits in each decision.
    march.configure_mission("mizrael", 300, 6200, 33, args.observations, args.faction,
                            branch_entropy=args.branch_entropy)
    p = train.parse(["--arena", "march", "--seed", str(args.seed)], defaults=dict(
        batch=args.batch, updates=min(1000000, (2**32-1)//max(1,args.batch)),
        interval=16, control=2048, holdout=65536,
        epochs=args.epochs, gamma=args.gamma, gae=args.gae, vf=args.vf, clip=args.clip,
        lr=args.lr, final_lr=args.final_lr, entropy=args.entropy, final_entropy=args.final_entropy))
    p.uniform_start = args.observations in march.PPO_VIEWS
    out.mkdir(parents=True, exist_ok=False)
    sig = march.signature(train.cuda_source(march))
    g = train.Run(p, arena=march)
    try:
        g.start()
        if p.uniform_start:
            mask = march.action_mask()
            probs = g.gpu.download(g.old, mask.shape, np.float32)
            if not np.allclose(probs, mask / mask.sum(1, keepdims=True), atol=1e-7, rtol=0):
                raise RuntimeError("Initial distribution is not uniform over valid actions")
        meta = dict(objective="mizrael", faction=args.faction, hero=march.board.UNITS[march.board.ACADEMY.hero].key,
                    warrior_regen_pct=march.WARRIOR_REGEN, days=march.MAX_DAYS, limit=march.LIMIT,
                    min_wins=march.MIN_WINS, observations=march.OBSERVATIONS, profile="pure_ppo",
                    seed=args.seed, initialization="fresh", signature=sig, duration=args.seconds,
                    initial_policy="uniform_legal" if p.uniform_start else "random_logits",
                    algorithm="PPO", observation_rows=march.STATES, decision_heads=march.BANKS,
                    branch_entropy=args.branch_entropy,
                    device=g.gpu.name, args=vars(p), initial_sha256=hashlib.sha256(g.initial.tobytes()).hexdigest(),
                    schedule="linear decay during the first 90% of the budget")
        holdout = (args.seed ^ 0xE9A4F73D) | (1 << 31)
        print("PPO from scratch", out, args.faction, args.seed, args.seconds, "s", flush=True)
        start = perf_counter()
        meta.update(start_utc=now(), preparation_seconds=start - setup)
        save("clock.json", meta)
        totals = np.zeros(len(g.counters), dtype=np.uint64)
        updates = steps = checks = 0
        first_win = None
        first_contact = None
        active = next_check = 0.
        thresholds = {}
        modes = ("greedy", "sampled")
        while updates < p.updates:
            elapsed = perf_counter() - start
            if elapsed >= args.seconds and updates:
                break
            if elapsed >= next_check:
                seed = (args.seed + 0x234567 + 2 * checks) % (1 << 31)
                pair = {k: evaluate(g, mode, 8192, seed) for k, mode in zip(modes, (1, 0))}
                minimum = min(v["win_rate"] for v in pair.values())
                row = dict(phase="control", update=updates, steps=steps, minimum=minimum, **pair)
                if minimum >= 0.8 and "first90" not in thresholds:
                    confirm = {k: evaluate(g, mode, 8192, seed + 1) for k, mode in zip(modes, (1, 0))}
                    confirm["minimum"] = min(v["win_rate"] for v in confirm.values())
                    row["confirmation"] = confirm
                    for label, cutoff in (("first80", .8), ("first90", .9)):
                        if label not in thresholds and min(minimum, confirm["minimum"]) >= cutoff:
                            thresholds[label] = perf_counter() - start
                            g.save(out)
                            (out / "agent.npz").rename(out / (label + ".npz"))
                t = perf_counter() - start
                record(dict(row, elapsed=t))
                print(f"{t:.2f}s {updates} updates {steps:,} steps",
                      "win, reached, fights, damage", [[round(pair[k][field], 4)
                      for field in ("win_rate", "reached_mizrael", "fights_won", "mizrael_damage")]
                      for k in modes], flush=True)
                if updates:
                    g.save(out)
                checks += 1
                next_check = t + 10.
                continue
            # The schedule is independent of every performance measurement.
            f = min(1., elapsed / (.9 * args.seconds))
            lr = p.lr + (p.final_lr - p.lr) * f
            entropy = p.entropy + (p.final_entropy - p.entropy) * f
            n = p.interval if elapsed + 1.0 < args.seconds else 1
            n = min(n, p.updates - updates)
            m = g.chunk(updates, n, entropy, lr)
            updates += n
            steps += m["steps"]
            active += m["seconds"]
            totals += np.array([m["totals"][k] for k in g.counters], dtype=np.uint64)
            if first_contact is None and m["totals"]["mizrael_episodes"]:
                first_contact = dict(update=updates, elapsed=perf_counter()-start,
                                     steps=steps, visits=m["totals"]["mizrael_episodes"],
                                     episodes=m["episodes"])
                print("First training window with a battle", first_contact, flush=True)
            if first_win is None and m["totals"]["wins"]:
                first_win = dict(update=updates, elapsed=perf_counter()-start,
                                 steps=steps, wins=m["totals"]["wins"], episodes=m["episodes"])
                print("First training window with a win", first_win, flush=True)
            record(dict(phase="ppo", update=updates, elapsed=perf_counter()-start, steps=m["steps"],
                        seconds=m["seconds"], lr=lr, entropy=entropy,
                        contacts=m["totals"]["mizrael_episodes"], wins=m["totals"]["wins"],
                        train={k: v for k,v in m.items() if k != "totals"}))
        # Always report the final iterate, even when a previous check was better.
        wall = perf_counter() - start
        g.save(out)
        np.save(out / "actions.npy", g.gpu.download(g.greedy, march.STATES, np.int32), allow_pickle=False)
        final = {k: evaluate(g, mode, p.holdout, holdout) for k, mode in zip(modes, (1, 0))}
        total = train.metrics(totals, p.batch * updates, active, march)
        assert steps == total["steps"]
        result = dict(meta, finished_utc=now(), elapsed=perf_counter()-start, before_final_check=wall,
                      arena_signature=sig, budget=args.seconds, updates=updates, training=total,
                      weights_sha256=hashlib.sha256((out/"agent.npz").read_bytes()).hexdigest(),
                      first_training_win=first_win, first_training_contact=first_contact,
                      wall_steps_per_second=steps / wall, holdout_seed=holdout, **thresholds, **final)
        save("final.json", result)
        print("FINAL", steps, "steps", round(steps / wall / 1e6, 3), "M/s",
              [final[k]["win_rate"] for k in modes], flush=True)
    finally:
        g.close()


if __name__ == "__main__":
    main()
