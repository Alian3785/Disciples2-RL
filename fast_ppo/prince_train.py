"""Fit an S106 strategy distribution, validate its leading strategies and test one.

python -B -u prince_train.py population.npz results/prince-ppo

The population archive contains a matrix called genomes. PPO samples one row
on reset and the CUDA specialist plays the whole mission using that strategy.
Only the selected deterministic strategy is measured on the final holdout.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from prince_cuda import Engine, FIELDS, WIDTH
from prince_ppo import PrincePPO
from saga_ppo import validation


def reward(y):
    """A win pays 1. Losses pay at most .11, mainly for damage to Uther's party."""
    progress = (.1 * np.clip(y[:, 34] / 100., 0, 1)
                + .006 * (y[:, 33] > 0)
                + .003 * np.tanh(y[:, 38] / 1500.)
                + .001 * np.clip((y[:, 7] - 1) / 14., 0, 1))
    return np.where(y[:, 0] == 1, 1., progress)


def wilson95(wins, n):
    z = 1.959963984540054
    rate = wins / n
    center = rate + z*z / (2*n)
    radius = z * (rate*(1-rate)/n + z*z/(4*n*n))**.5
    scale = 1 + z*z/n
    return [0. if not wins else (center-radius)/scale,
            1. if wins == n else (center+radius)/scale]


def metrics(y):
    result = validation(y)
    result.update(wilson95=wilson95(result["wins"], len(y)), steps_total=int(y[:, 3].sum()),
                  reward=float(reward(y).mean()), boss_kills=int(y[:, 35].sum()),
                  illegal=int(y[:, 24].sum()), fallback=int(y[:, 43].sum()))
    if result["wins"] + sum(result["losses"].values()) != len(y):
        raise RuntimeError("Unknown terminal reason")
    return result


def population(path):
    with np.load(path, allow_pickle=False) as data:
        x = data["genomes"]
    if (x.ndim != 2 or not len(x) or x.shape[1] != WIDTH or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all() or not np.array_equal(x, x.astype(np.int32))):
        raise ValueError(f"Expected an N x {WIDTH} int32 population")
    # Each distinct action gets the same prior probability.
    _, first = np.unique(x, axis=0, return_index=True)
    return np.ascontiguousarray(x[np.sort(first)], dtype=np.int32)


def evaluate(engine, genome, seed, n, offset=0):
    """Use every episode index once even when the holdout exceeds GPU capacity."""
    return np.concatenate([
        engine.simulate(genome, seed, repeats=min(n-j, engine.capacity), offset=offset+j)
        for j in range(0, n, engine.capacity)
    ])


def write(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def train(engine, genomes, folder, *, updates=32, batch=512, top=8, validation_size=512,
          holdout=8192, seed=420701):
    folder = Path(folder)
    top = min(top, len(genomes))
    if (min(updates, batch, top, validation_size, holdout) < 1 or batch > engine.capacity
            or max(updates*batch, top*validation_size, holdout) > 2**32 or not 0 <= seed < 2**32):
        raise ValueError("Check batch, population, episode counts and seed")
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f"Use a new or empty output directory: {folder}")
    start = perf_counter()
    agent = PrincePPO(genomes, seed=seed)
    seeds = dict(actor=seed, training=seed ^ 0xB5297A4D, validation=seed ^ 0x68E31DA4,
                 holdout=seed ^ 0x1B56C4E9)
    info = dict(algorithm="PPO over episode strategies", mission=7, start=engine.board.CARRY,
                capital=engine.board.HOME, scenario=engine.board.scenario_config(), planters="none",
                device=engine.gpu.name, build=engine.gpu.build_id, signature=engine.signature,
                seeds=seeds, population=len(genomes), batch=batch, updates=updates, top=top,
                validation_size=validation_size, holdout_size=holdout, lr=agent.lr, clip=agent.clip,
                epochs=agent.epochs, entropy_coef=agent.entropy)
    write(folder/"run.json", info)
    steps = wins = 0
    with (folder/"curve.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(updates):
            ids = agent.sample(batch)
            y = engine.simulate(genomes[ids], seeds["training"], repeats=1, offset=step*batch)
            stats = agent.update(ids, reward(y), y[:, 0])
            steps += int(y[:, 3].sum())
            wins += stats["wins"]
            stats.update(steps=steps, total_wins=wins, mean_damage=float(y[:, 34].mean()),
                         engaged=int((y[:, 33] > 0).sum()), elapsed=perf_counter()-start)
            print(json.dumps(stats, allow_nan=False), file=log)
            print(f"PPO {step+1}/{updates}  {stats['wins']}/{batch} wins  "
                  f"damage {stats['mean_damage']:.2f}%  best {agent.best} "
                  f"p={stats['best_prob']:.3f}", flush=True)

    agent.save(folder/"ppo.npz")
    training = dict(episodes=agent.episodes, wins=wins, win_rate=wins/agent.episodes,
                    steps=steps, seconds=perf_counter()-start, best=agent.best)
    # A fresh stream per candidate. The final test stream remains untouched
    # until after the selected genome and its validation results are saved.
    candidates = []
    for rank, ix in enumerate(np.argsort(-agent.probs, kind="stable")[:top]):
        offset = rank * validation_size
        y = evaluate(engine, genomes[ix], seeds["validation"], validation_size, offset)
        stat = metrics(y)
        stat.update(id=int(ix), offset=offset, probability=float(agent.probs[ix]))
        candidates.append(stat)
        print(f"Validation {ix}: {stat['wins']}/{validation_size} wins, "
              f"damage {stat['boss_peak']:.2f}%", flush=True)
    best = max(candidates, key=lambda x: (x["wins"], x["reward"], x["probability"]))
    genome = genomes[best["id"]]
    np.savez(folder/"elite.npz", genome=genome, genomes=genome[None], index=best["id"],
             signature=engine.signature)
    info.update(training=training, validation=candidates, selected=best["id"],
                genome_sha256=hashlib.sha256(genome.tobytes()).hexdigest())
    write(folder/"selection.json", info)

    seed = seeds["holdout"]
    y = evaluate(engine, genome, seed, holdout)
    result = metrics(y)
    np.savez_compressed(folder/"outcomes.npz", fields=np.array(FIELDS), y=y, seed=seed,
                        indices=np.arange(holdout, dtype=np.uint32))
    info.update(holdout=result, seconds=perf_counter()-start, replay=None)
    write(folder/"summary.json", info)
    low, high = result["wilson95"]
    print(f"Holdout {result['wins']}/{holdout} ({result['win_rate']:.3%}), "
          f"Wilson 95% [{low:.3%}, {high:.3%}]", flush=True)
    if result["wins"]:
        from prince_report import build_replay
        index = int(np.flatnonzero(y[:, 0])[0])
        z, rows = engine.simulate(genome, seed, offset=index, record=True)
        # Column 42 is the trace length, zero when recording is disabled.
        if not np.array_equal(np.delete(z, 42), np.delete(y[index], 42)):
            raise RuntimeError("Winning replay does not match the holdout")
        build_replay(folder, genome, seed, index, z, rows, engine.board)
        info["replay"] = dict(seed=seed, index=index, rows=len(rows), day=int(z[2]),
                              sha256=hashlib.sha256(rows.tobytes()).hexdigest())
        write(folder/"summary.json", info)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("population", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--validation", dest="validation_size", type=int, default=512)
    parser.add_argument("--holdout", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=420701)
    args = vars(parser.parse_args(argv))
    genomes = population(args.pop("population"))
    engine = Engine()
    try:
        train(engine, genomes, **args)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
