"""Single-process, from-scratch search for the 66-battle Frontier map.

All stages use the same environment and policy networks. The controller can
change the proposal distribution and selection score, never the game state.
Run in the foreground on one local GPU. No resume or pretrained weights.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import perf_counter as clock

if __name__ == "__main__":
    # The proposal solver works with 32x32 matrices. Avoid a CPU thread pool per solve.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

import frontier
import train
from cuda_driver import I, U
from frontier_variation import proposal_generator

STAGES = ("selection", "projected", "search", "adaptive", "refine")
# Fractions of the single budget. The last two stages wait for actual wins.
STARTS = (0, 294, 413, 668, 1115)
OFFSETS = (701, 719, 751, 811, 945)


def download(g):
    return g.gpu.download(g.weights, (frontier.BANKS, 1536), np.float32)


def load(g, w):
    g.gpu.upload(np.ascontiguousarray(w), g.weights)
    g.predict()


def compact(m):
    ret = {
        k: m[k]
        for k in (
            "episodes",
            "steps",
            "fights_won",
            "win_rate",
            "loss_rate",
            "timeout_rate",
            "beat_master",
            "beat_elite",
            "hires",
            "upgrades",
            "nights",
            "retreats",
            "artifact",
            "invulnerability_used",
            "beat_mizrael",
            "reached_mizrael",
            "cleared_others",
            "mizrael_damage",
            "mizrael_entry",
            "mizrael_armor",
            "mizrael_incubi",
            "mizrael_protected_pair",
        )
    }
    for key in (
        "mizrael_fights",
        "mizrael_retreats",
        "mizrael_half",
        "mizrael_last",
        "loss_mizrael",
        "end_two_incubi",
        "buy_invulnerability",
        "use_accuracy",
        "use_invulnerability",
        "loss_master",
        "loss_elite",
        "mizrael_first_damage",
        "mizrael_first_armor",
        "mizrael_first_armored_incubi",
        "mizrael_first_accuracy_incubi",
    ):
        ret[key] = m["totals"][key] / m["episodes"]
    return ret


def merit(m):
    t = m["totals"]
    n = m["episodes"]
    # Rank complete runs by overall clearance, then progress on the remaining encounters.
    return (
        m["fights_won"]
        + 2 * m["beat_master"]
        + 4 * m["beat_elite"]
        + 0.4 * t["bosses"] / n
        - 0.03 * t["deaths"] / n
        + 0.25 * m["hires"]
        - 0.01 * m["retreats"]
        - 0.002 * m["nights"]
        + 0.04 * m["upgrades"]
        + 3 * m["cleared_others"]
        + 1.5 * m["reached_mizrael"]
        + 5 * t["mizrael_peak_damage"] / n / 900
        + 5 * m["beat_mizrael"]
        + 75 * m["win_rate"]
    )


def opts(args):
    return train.parse(
        (
            "--arena frontier --stop-at 1 --control 1024 --holdout 65536 --batch 1024 --epochs 4 --vf .03 --gamma .9995 "
            + args
        ).split()
    )


def begin(g, prior):
    g.start()
    if prior:
        w = download(g)
        for bank, bias in prior.items():
            w1 = w[bank, :1024].reshape(32, 32)
            w2 = w[bank, 1024:].reshape(32, 16)
            w1[:, 0] = 0
            w1[2 if bank == 12 else bank % 8, 0] = 1
            w2[0, :9] = np.array(bias) / np.tanh(2.0)
        load(g, w)
        g.gpu.sync()


def widths(stage, level):
    if level < 0.15:
        return (160, 28, 6) if stage == 0 else (192, 26, 6) if stage == 1 else (192, 24, 6)
    if level < 0.65:
        return 192, 24, 5
    if level < 0.89:
        return (448 if stage == 4 else 384), 22, 5
    return 640, 21, 5


def objective(pair, stage, weight=0.5):
    m0, m1 = pair
    diff = abs(m0["win_rate"] - m1["win_rate"])

    def progress(m):
        q = merit(m)
        if stage == 2:
            q += (
                10 * m["reached_mizrael"]
                + 25 * m["reached_mizrael"] * m["mizrael_damage"] / 900
                + 12 * m["beat_mizrael"]
            )
        elif stage >= 3:
            q += (
                3 * m["reached_mizrael"]
                + 10 * m["cleared_others"]
                + 3 * m["beat_mizrael"]
                + 80 * m["win_rate"]
            )
        return q

    return (1 - weight) * progress(m0) + weight * progress(m1) - (16 if stage < 3 else 28) * diff


def quality(pair):
    return min(q["win_rate"] for q in pair)


def run(out, seed, duration, *, diverse=False):
    if diverse:
        from frontier_diversity import Archive, finish_score, training_score

        archive = Archive()
    starts = (0, 144, 186, 295, 555) if diverse else STARTS
    start = clock()
    out.mkdir(parents=True, exist_ok=False)
    print("New Frontier run", out, "seed", seed, "budget", duration, "s", flush=True)
    seed_rng = np.random.default_rng(seed)
    meta = dict(
        start=start,
        start_utc=datetime.now(timezone.utc).isoformat(),
        duration=duration,
        seed=seed,
        signature=frontier.signature(train.cuda_source(frontier)),
        target=0.90,
        stages=dict(zip(STAGES, starts)),
        diverse=diverse,
        reference_seconds=1800,
    )
    reserved = 2.35

    def nextseed():
        return int(seed_rng.integers(1 << 31))

    def save_json(name, v):
        temp = out / (name + ".tmp")
        temp.write_text(json.dumps(v, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(out / name)

    def record(v):
        with (out / "curve.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(v, ensure_ascii=False), file=f)

    def save(name, w):
        assert np.isfinite(w).all()
        np.savez(
            out / (name + ".npz"),
            w1=w[:, :1024].reshape(frontier.BANKS, 32, 32),
            w2=w[:, 1024:].reshape(frontier.BANKS, 32, 16),
        )

    def weights(name):
        with np.load(out / (name + ".npz")) as z:
            return np.concatenate([z[k].reshape(frontier.BANKS, -1) for k in ("w1", "w2")], axis=1)

    def elapsed():
        return clock() - start

    def left():
        return duration - elapsed()

    def initial():
        save_json("clock.json", meta)
        params = [
            (
                "--updates 640 --entropy .037 --final-entropy .001 --gae .994 --lr .013 --final-lr .002 --vf .036",
                {},
            ),
            (
                "--updates 528 --entropy .025 --final-entropy .0003 --gae .990 --lr .015 --final-lr .002",
                {
                    0: [3, 0, 0, 0, 0, 0, 0, 0, 1.5],
                    1: [2, 1.5, 1, 0.5, 0, 0.2, 2, -1, -0.25],
                    2: [-1, 0, 0, 0, 0, 0, 0, 0, -1],
                    3: [3, 0, 0, 0, 4, 2, 0, 3, -2],
                    5: [0, 1, 0, 0, 0, 0, 0, 0, 0],
                    9: [0, 2, 2, 1, -1, -1, -1, 0, 0],
                    11: [1, 0, 0, 0, 0, 0, 0, 0, 0],
                    12: [0, 0, 0, 0, 0, 0, -2, -2, -6],
                },
            ),
            (
                "--updates 544 --entropy .025 --final-entropy .0003 --gae .990 --lr .015 --final-lr .002",
                {
                    0: [2, 0, 0, 0, 0, 0, 0, 0, 0],
                    1: [1, 0.8, 0.5, 0.3, 0.2, 0, 1.2, -1, 0],
                    2: [-1, 0, 0, 0, 0, 0, 0, 0, -1],
                    3: [2, 0, 0, 0, 2, 1, 0, 1, -1],
                    9: [0, 1, 1, 1, 0, 0, 0, 0, 0],
                    11: [1, 0, 0, 0, 0, 0, 0, 0, 0],
                    12: [0, 0, 0, 0, 0, 0, -1, -1, -3],
                },
            ),
            (
                "--updates 600 --entropy .029 --final-entropy .0005 --gae .992 --lr .013 --final-lr .002",
                {
                    0: [3, 0, 0, 0, 0, 0, 0, 0, 1.5],
                    1: [2, 1.5, 1, 0.5, 0, 0.2, 2, -1, -0.25],
                    2: [-1, 0, 0, 0, 0, 0, 0, 0, -1],
                    3: [3, 0, 0, 0, 4, 2, 0, 3, -2],
                    5: [0, 1, 0, 0, 0, 0, 0, 0, 0],
                    9: [0, 2, 2, 1, -1, -1, -1, 0, 0],
                    11: [1, 0, 0, 0, 0, 0, 0, 0, 0],
                    12: [0, 0, 0, 0, 0, 0, -2, -2, -6],
                },
            ),
            ("--updates 576 --entropy .021 --final-entropy .0003 --gae .986 --lr .012 --final-lr .002", {}),
        ]
        for j, (cfg, prior) in enumerate(params):
            if j and elapsed() > min(145, duration * 0.22):
                break
            p = opts(cfg + " --seed " + str(nextseed()))
            g = train.Run(p)
            try:
                begin(g, prior)
                name = f"initial_{j}"
                save_json(
                    name + ".json",
                    {"args": vars(p), "init": prior, "gpu": g.gpu.name, "build": g.gpu.build_id},
                )
                best = -float("inf")
                for i in range(0, p.updates, 16):
                    f = min(1.0, i / (p.updates * 0.85))
                    n = min(16, p.updates - i)
                    m = g.chunk(
                        i, n, p.entropy * (1 - f) + p.final_entropy * f, p.lr * (1 - f) + p.final_lr * f
                    )
                    pair = [g.control(a, nextseed()) for a in (1, 0)]
                    rank = 0.40 * merit(pair[0]) + 0.60 * merit(pair[1])
                    if rank > best:
                        best = rank
                        save(name + "_best", download(g))
                    record(
                        dict(
                            phase="ppo",
                            actor=j,
                            update=i + n,
                            elapsed=clock() - start,
                            steps=m["steps"],
                            seconds=m["seconds"],
                            train=compact(m),
                            greedy=compact(pair[0]),
                            sampled=compact(pair[1]),
                            score=rank,
                        )
                    )
                    if (i + n) % 128 == 0 or i + n == p.updates:
                        print(
                            "PPO",
                            j,
                            i + n,
                            "t",
                            round(clock() - start, 2),
                            "M/s",
                            round(m["steps_per_second"] / 1e6, 1),
                            "greedy/sampled",
                            *[round(q["win_rate"] * 100, 2) for q in pair],
                            "fights",
                            *[round(q["fights_won"], 2) for q in pair],
                            flush=True,
                        )
                    if elapsed() > min(160, duration * 0.24):
                        break
                save(name, download(g))
            finally:
                g.close()
        print("Initial population ready", clock() - start, flush=True)

    initial()
    p = opts(
        "--seed 567876 --batch 1536 --updates 400 --epochs 3 --vf .003 --gae .99 --control 192 --holdout 65536"
    )
    stage = 0
    rng = np.random.default_rng(seed + OFFSETS[stage])

    def key():
        return int(rng.integers(1 << 31))

    def rank_pair(pair, weight=0.5):
        base = objective(pair, stage, weight)
        if not diverse:
            return base
        return base + (1 - weight) * training_score(pair[0], stage) + weight * training_score(pair[1], stage)

    samples = {}

    def simulate(mode, n, seed):
        if n == p.holdout:
            return g.control(mode, seed, held=True)
        if n not in samples:
            samples[n] = g.gpu.prepare(
                "sample", n // p.threads, p.threads, g.dist, g.greedy, g.counts, g.index, g.seed, g.eval_mode
            )
        p.control = n
        g.sample = samples[n]
        return g.control(mode, seed)

    def eval_pair(w, n, seeds=None):
        load(g, w)
        return [simulate(mode, n, key() if seeds is None else seeds[mode]) for mode in (1, 0)]

    legal = frontier.action_mask()
    banks = np.searchsorted(frontier.PHASES, np.arange(frontier.STATES), side="right") - 1

    def diagnose(w):
        if stage < 3:
            return None
        bweights = np.array(
            [0.22, 2.1, 1.9, 1.7, 1.5, 0.4, 1.6, 1.5, 0.25, 0.6, 0.25, 2.0, 0.65]
            if stage == 3
            else [0.45, 0.95, 1.0, 1.5, 1.0, 0.2, 1.6, 0.65, 0.25, 0.4, 0.1, 0.2, 6.8]
        )
        ts = clock()
        load(g, w)
        g.gpu.clear(freqptr, 6 * frontier.STATES * 4)
        g.gpu.clear(missptr, 5 * 64 * 4)
        g.gpu.clear(sumptr, 6 * 4)
        for a in (1, 0):
            evp.value = a
            keyp.value = key()
            observe()
        f = g.gpu.download(freqptr, (6, frontier.STATES), np.uint32).astype("d")
        miss = g.gpu.download(missptr, (5, 64), np.uint32).astype(int)
        totals = g.gpu.download(sumptr, 6, np.uint32).astype(int)
        assert totals[5] == f[:5].sum() and totals[:5].sum() == 2 * p.batch
        counts = f[:5].sum(axis=0)
        # Explore choices seen disproportionately often in failures or just before a stall.
        wrong = f[1:5].sum(axis=0)
        base = totals[0] / (2 * p.batch)
        importance = (np.maximum(wrong - (1 - base) * counts, 0) + 0.7 * f[5] + 0.02 * counts) ** 0.5
        importance[legal.sum(1) < 2] = 0
        active = np.flatnonzero(importance)
        ids = banks[active]
        mass = np.bincount(ids, weights=importance[active], minlength=frontier.BANKS)
        weights = importance[active] / mass[ids] * bweights[ids]
        cdf = np.cumsum(weights / weights.sum())
        record(
            dict(
                phase="sampling",
                elapsed=elapsed(),
                steps=int(totals[5]),
                episodes=p.batch * 2,
                seconds=clock() - ts,
                outcomes=totals[:5].tolist(),
                missing=miss.tolist(),
                top_states=active[np.argsort(importance[active])[-15:]].tolist(),
            )
        )
        return active, cdf, counts

    def fine(w, level, cycle, secs):
        # A small PPO continuation starts with clean Adam moments on fresh trajectories.
        p.seed = key()
        g.start()
        load(g, w)
        high = level > 0.80
        if stage == 4 or (diverse and level > 0.30):
            lr = float(rng.choice([0.0000008, 0.000002, 0.000004, 0.00001]))
            entropy, length, stride = 0.00008, 96, 8
        elif stage == 3:
            lr = float(rng.choice([0.00009, 0.00025, 0.0005, 0.001])) if level > 0.32 else 0.0012
            entropy, length, stride = (0.0003 if high else 0.001), (160 if high else 192), 16
        else:
            lr = 0.00021 if high else (0.0012 if level > 0.06 else 0.0045)
            entropy = 0.0003 if high else (0.001 if level > 0.06 else 0.008)
            length, stride = (144 if high else 304), 16
        champion = None
        rank = -np.inf
        until = min(start + meta["duration"] - 2, clock() + secs)
        for i in range(0, length, stride):
            if clock() > until - 0.65:
                break
            ratio = 1 - 0.90 * i / length
            m = g.chunk(i, stride, entropy * ratio, lr * ratio)
            pair = [simulate(a, 2048, key()) for a in (1, 0)]
            a = rank_pair(pair)
            record(
                dict(
                    phase="ppo",
                    cycle=cycle,
                    update=i + stride,
                    seed=p.seed,
                    lr=lr * ratio,
                    entropy=entropy * ratio,
                    elapsed=elapsed(),
                    steps=m["steps"],
                    seconds=m["seconds"],
                    train=compact(m),
                    greedy=compact(pair[0]),
                    sampled=compact(pair[1]),
                    score=a,
                )
            )
            if a > rank:
                rank = a
                champion = download(g)
            if (stage == 4 or diverse) and quality(pair) < level - 0.07:
                break
        return champion

    def review(w, n=4096):
        first = eval_pair(w, n)
        return dict(
            greedy=compact(first[0]),
            sampled=compact(first[1]),
            score=rank_pair(first),
            minimum=quality(first),
        )

    def report(w, number):
        trial = review(w, 8192)
        if trial["minimum"] >= 0.90 or (trial["minimum"] >= 0.80 and not (out / "first80.npz").exists()):
            trial["confirmation"] = review(w, 8192)
            for label, cutoff in (("first80", 0.80), ("first90", 0.90)):
                if (
                    min(trial["minimum"], trial["confirmation"]["minimum"]) >= cutoff
                    and not (out / (label + ".npz")).exists()
                ):
                    save(label, w)
                    print(label, round(elapsed(), 2), "s, two windows per mode", flush=True)
        save("best", w)
        a = dict(elapsed=elapsed(), phase="control", optimizer=STAGES[stage], generation=number, **trial)
        if diverse:
            a["archive"] = archive.update(elapsed(), trial["minimum"], save)
        record(a)
        save_json("current.json", a)
        print(
            "control",
            round(elapsed(), 2),
            number,
            "win / fights / other / Mizrael / dmg",
            *[round(a[k]["win_rate"] * 100, 3) for k in ("greedy", "sampled")],
            *[
                round(a["greedy"][k], 3)
                for k in ("fights_won", "cleared_others", "reached_mizrael", "beat_mizrael", "mizrael_damage")
            ],
            flush=True,
        )
        return trial

    def train_population():
        nonlocal stage, rng
        gen = cycle = 0
        initial_pool = [weights(q.stem) for q in sorted(out.glob("initial_*.npz"))]
        if not initial_pool:
            raise RuntimeError("The initial PPO population is empty")
        pool = initial_pool.copy()
        champion = max(pool, key=lambda w: rank_pair(eval_pair(w, 1024)))
        quality_now = report(champion, gen)
        record_score = quality_now["score"]
        best_w = champion
        save("leading", champion)
        save("selection_start", champion)
        support = None
        propose = proposal_generator(stage, rng)
        checkpoint_at = 180
        level = quality_now["minimum"]
        nxt = elapsed() + 7
        tune = elapsed() + 46
        while left() > reserved:
            # In diversity mode, a stalled search enters adaptive exploration
            # even if it has no victories. Refinement still requires success.
            advance = stage < 4 and elapsed() >= starts[stage + 1] * duration / 1800
            if diverse:
                advance = (advance and (stage < 3 or level >= 0.40)) or (
                    stage == 2 and level > 0.08 or stage == 3 and level > 0.70
                )
            else:
                advance = advance and (
                    stage < 2 or stage == 2 and level >= 0.10 or stage == 3 and level >= 0.75
                )
            if advance:
                stage += 1
                rng = np.random.default_rng(seed + OFFSETS[stage])
                propose = proposal_generator(stage, rng)
                pool = initial_pool + [champion, best_w]
                if diverse:
                    pool.extend(e[1] for e in archive.cells.values())
                champion = max(pool, key=lambda w: rank_pair(eval_pair(w, 4096 if stage == 4 else 1024)))
                quality_now = report(champion, gen)
                level = quality_now["minimum"]
                best_w = champion
                save(STAGES[stage] + "_start", champion)
                record_score = quality_now["score"]
                support = diagnose(champion)
                nxt = elapsed() + 7
                tune = elapsed() + 46
                print("Stage", STAGES[stage], round(elapsed(), 2), flush=True)
            gen += 1
            n, pop, keep = widths(stage, level)
            if left() < 3.0:
                pop = 8
            candidates = pool.copy()
            if not any(w is champion for w in candidates):
                candidates.append(champion)
            if level < 0.2 and gen % 6 == 0:
                candidates.append(initial_pool[rng.integers(len(initial_pool))])
            if gen % 7 == 0 and best_w is not champion:
                candidates.append(best_w)
            if stage >= 2 and gen % 5 == 0:
                for k in range(2):
                    alt = champion.copy()
                    orig = initial_pool[rng.integers(len(initial_pool))]
                    bi = int(rng.choice([0, 1, 2, 3, 4, 6, 7, 9, 11, 12]))
                    alt[bi] = orig[bi]
                    candidates.append(alt)
            propose_child = partial(
                propose, level=level, health=quality_now["greedy"], support=support
            )
            while len(candidates) < pop:
                if diverse:
                    child = archive.propose(
                        rng,
                        pool,
                        champion,
                        level,
                        elapsed(),
                        propose_child,
                    )
                    candidates.append(child)
                else:
                    candidates.append(propose_child(pool))
            tick = clock()
            rated = []
            # Common random numbers for comparisons only, resampled every generation.
            draws = (key(), key()) if stage == 4 or diverse else None
            steps = 0
            for w in candidates:
                if left() < 2.1:
                    break
                pair = eval_pair(w, n, draws)
                steps += sum(x["steps"] for x in pair)
                rated.append((rank_pair(pair, 0.28 if level < 0.18 else 0.48), w, pair))
            if not rated:
                break
            secs = clock() - tick
            rated.sort(key=lambda t: t[0], reverse=True)
            if diverse:
                archive.observe(rated)
            pool = [r[1] for r in rated[:keep]]
            find = max(
                rated,
                key=lambda it: (
                    it[2][0]["beat_mizrael"],
                    it[2][0]["mizrael_damage"] * it[2][0]["reached_mizrael"],
                    it[2][0]["reached_mizrael"],
                    it[0],
                ),
            )
            if stage >= 2 and not any(w is find[1] for w in pool):
                pool[-1] = find[1]
            if stage == 4 and gen % 3 == 0 and len(pool) > 1:
                alternative = max(
                    rated, key=lambda it: it[0] + 55 * (it[2][0]["beat_elite"] + it[2][1]["beat_elite"])
                )
                if not any(w is alternative[1] for w in pool):
                    pool[-2] = alternative[1]
            score, leader, pair = rated[0]
            record(
                dict(
                    phase="selection",
                    optimizer=STAGES[stage],
                    generation=gen,
                    best_combat=compact(find[2][0]),
                    steps=steps,
                    seconds=secs,
                    candidates=len(rated),
                    size=n,
                    elapsed=elapsed(),
                    score=score,
                    greedy=compact(pair[0]),
                    sampled=compact(pair[1]),
                )
            )
            if elapsed() > nxt and left() > 2.1:
                contenders = [champion] + [k for k in pool[:3] if k is not champion]
                # Compare the leaders on fresh samples to avoid selection by one lucky small batch.
                ranked = [(rank_pair(eval_pair(k, 8192 if level > 0.75 else 2048)), k) for k in contenders]
                champion = max(ranked, key=lambda x: x[0])[1]
                quality_now = report(champion, gen)
                if left() > 3.5:
                    support = diagnose(champion)
                level = quality_now["minimum"]
                if quality_now["score"] > record_score:
                    best_w = champion
                    record_score = quality_now["score"]
                    save("leading", best_w)
                if elapsed() >= checkpoint_at:
                    save(f"minute_{checkpoint_at // 60:02d}", champion)
                    checkpoint_at += 180
                nxt = elapsed() + 7
            if elapsed() > tune and left() > 10:
                cycle += 1
                base = champion if cycle % 3 else pool[0]
                other = fine(base, level, cycle, min(10, left() - 5))
                if other is not None:
                    pool.append(other)
                    save("latest_tune", other)
                tune = elapsed() + (32 if level < 0.8 else 30)
        # Choose the weights before seeing the independent final samples.
        if left() > 1.55:
            winners = [champion, best_w] + pool[:2]
            for label in ("first90", "first80"):
                if (out / (label + ".npz")).exists():
                    winners.append(weights(label))
                    break
            if diverse:
                finalists = [(finish_score(eval_pair(w, 16384)), w) for w in winners]
                champion = max(finalists, key=lambda t: t[0])[1]
            else:
                champion = max(winners, key=lambda w: rank_pair(eval_pair(w, 16384)))
        save("agent", champion)
        load(g, champion)
        end_train = elapsed()
        holdout_seed = (seed ^ 0xE9A4F73D) | (1 << 31)
        val = [simulate(mode, p.holdout, holdout_seed) for mode in (1, 0)]
        end = elapsed()
        result = dict(
            start_utc=meta["start_utc"],
            finished_utc=datetime.now(timezone.utc).isoformat(),
            arena_signature=meta["signature"],
            seed=seed,
            device=g.gpu.name,
            stage=STAGES[stage],
            budget=meta["duration"],
            before_final_check=end_train,
            elapsed=end,
            generations=gen,
            tuning_cycles=cycle,
            holdout_seed=holdout_seed,
            greedy=val[0],
            sampled=val[1],
        )
        save_json("final.json", result)
        print("FINAL", round(end, 3), [q["win_rate"] for q in val], flush=True)

    extra = "\n" + Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
    g = train.Run(p, extra_cuda=extra)
    try:
        g.start()
        freqptr = g.gpu.alloc(6 * frontier.STATES * 4)
        missptr = g.gpu.alloc(5 * 64 * 4)
        sumptr = g.gpu.alloc(6 * 4)
        keyp = U(1)
        evp = I(1)
        observe = g.gpu.prepare(
            "distribution_counts",
            p.batch // 32,
            32,
            g.dist,
            g.greedy,
            g.path,
            freqptr,
            missptr,
            sumptr,
            keyp,
            evp,
        )

        train_population()
    finally:
        g.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=202612270)
    parser.add_argument("--seconds", type=int, default=1800, help="Total time shared by all search stages.")
    parser.add_argument("--output", type=Path, help="New directory for this run, created on start.")
    parser.add_argument(
        "--diverse", action="store_true", help="Archive army profiles and broaden search on a plateau."
    )
    args = parser.parse_args()
    if args.seconds <= 0 or not 0 <= args.seed < 2**31:
        parser.error("Use a positive time budget and seed in [0, 2**31).")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or Path(__file__).resolve().parent / "runs" / f"frontier66_{stamp}"
    if output.exists():
        parser.error(f"Choose a new directory. {output} already exists.")
    os.environ["NUMBERGRID_COMET_VIEW_SCOPE"] = os.environ.get("COMET_PROJECT_NAME", "")
    run(output.resolve(), args.seed, args.seconds, diverse=args.diverse)


if __name__ == "__main__":
    main()
