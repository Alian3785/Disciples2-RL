"""Evolve legal S106 routes on the current Saga simulator, before prince_train.

From fast_ppo/, run python -B -m prince_search.rift ../results/routes.
Use --parents to refine a saved population with the same waypoint layout.
"""
import argparse
from pathlib import Path

import numpy as np

from prince_cuda import Engine, WIDTH
from prince_train import population, reward, write


# Thresholds and map coordinates. Days 30000+n request waiting until day n.
# 40000 + the altar's entrance requests a visit while the ruin still stands.
# All purchases, spells, steps and attacks go through normal game menus.
def initial():
    params = [700, 0, 180, 0, 75, 3, 3, 46800, 19, 0, 2, 1, 1, 1, 0, 1,
              0, 80, 35, 74, 1, 3197, 5329, 80, 8801, 92, 0, 90, 41, 0, 3, 6]
    route = [8487, 5650, 2918, 2435, 2819, 3840, 1079, 3753, 2483, 917, 40819,
             2483, 4253, 1029, 1132, 30054, 533, 30050, 1339, 2020, 1132, 30042,
             30065, 1438, 2020, 1029, 1029, 5070]
    genome = params + route
    return np.array([genome + [-1] * (WIDTH - len(genome))], dtype=np.int32)


# A separate domain for each pickup keeps the search on reachable approaches.
# Repeated entries are intentional weights on the mutation distribution.
DOMAINS = {
    4: (41, 45, 47, 51, 60, 67, 75), 5: (0, 1, 2, 3, 4, 5, 8, 13, 16, 23),
    6: (0, 1, 2, 3),
    7: [base + (m << 10) + (n << 14) for base in (80, 208, 464, 720)
        for m in (12, 13, 13, 15) for n in (0, 2, 4, 6, 6)],
    8: (19, 19, 21, 22, 23, 24, 25, 30),
    9: range(4), 10: range(4), 11: range(4), 12: (0, 1, 1, 1, 2, 3),
    13: (0, 1, 2), 14: (0, 5, 10, 20, 30, 35, 40), 15: (0, 1),
    17: (70, 75, 77, 80, 81, 85, 90, 93, 95, 97, 100), 18: (35, 80, 95),
    19: (64, 66, 68, 70, 72, 73, 74, 75, 76, 77, 78), 20: (0, 1, 4, 8, 12, 25),
    27: (0, 50, 80, 90), 28: (40, 41, 41, 42, 43, 44, 45, 46, 47),
    29: (0, 25, 50, 65), 31: (6, 6, 6, 6, 7),
    32: (8487, 8486, 8388, 8389, 8390),
    34: (2721, 2722, 2819, 2820, 2821, 2917, 2918, 2919),
    35: (2238, 2239, 2337, 2434, 2435, 2436), 36: (2819, 2917, 2918, 2919),
    38: (1079, 1177), 39: (3656, 3753, 3754, 3851, 3852), 45: (1029, 1030),
    47: (30048, 30051, 30054, 30055, 30056, 30057, 30059),
    48: (434, 435, 436, 532, 533, 534, 630, 631, 632),
    50: (1339, 1340, 1341, 1438, 1439, 1537),
}


def breed(rng, elite, size):
    keys = list(DOMAINS)
    pool = {x.tobytes(): x for x in elite}
    for _ in range(size * 200):
        if len(pool) == size:
            return np.stack(list(pool.values()))
        child = elite[rng.integers(len(elite))].copy()
        if rng.random() < .3:
            other = elite[rng.integers(len(elite))]
            ix = rng.choice(keys, rng.integers(1, len(keys)), replace=False)
            child[ix] = other[ix]
        changed = rng.choice((1, 1, 2, 2, 3, 3, 4, 5, 6))
        for key in rng.choice(keys, changed, replace=False):
            child[key] = rng.choice(DOMAINS[key])
        pool[child.tobytes()] = child
    raise RuntimeError("Insufficient distinct mutations")


def paired(engine, x, seed, reps):
    """Same episode indices for each row, even across device-sized chunks."""
    width = min(len(x), max(1, engine.capacity // 2))
    blocks = []
    for j in range(0, len(x), width):
        group = x[j:j+width]
        batch = engine.capacity // len(group)
        parts = []
        for offset in range(0, reps, batch):
            count = min(batch, reps - offset)
            if count == 1:
                # The single-repeat kernel uses a new index per policy.
                rows = np.stack([engine.simulate(v, seed, offset=offset) for v in group])
            else:
                rows = engine.simulate(group, seed, count, offset=offset)
            parts.append(rows.reshape(len(group), count, -1))
        blocks.append(np.concatenate(parts, axis=1))
    return np.concatenate(blocks)


def rank(engine, x, seed, reps, path):
    y = paired(engine, x, seed, reps)
    scores = reward(y.reshape(-1, y.shape[-1])).reshape(y.shape[:2]).mean(1)
    ix = np.argsort(-scores, kind="stable")
    np.savez_compressed(path, genomes=x[ix], results=y[ix], seed=seed, signature=engine.signature)
    print(f"{path.stem} | {len(x)} policies x {reps} | best {y[ix[0], :, 0].sum()}/{reps}", flush=True)
    return x[ix]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--parents", type=Path)
    cli.add_argument("--seed", type=int, default=940307775)
    cli.add_argument("--generations", type=int, default=16)
    cli.add_argument("--size", type=int, default=128)
    cli.add_argument("--elite", type=int, default=14)
    cli.add_argument("--reps", type=int, default=192)
    cli.add_argument("--assess", type=int, default=4096)
    cli.add_argument("--keep", type=int, default=24)
    args = cli.parse_args()
    if (min(args.generations, args.elite, args.reps, args.assess, args.keep) < 1
            or args.size <= args.elite or max(args.reps, args.assess) > 2**32
            or args.seed < 0 or args.seed + args.generations >= 2**32):
        cli.error("Invalid counts or seed range")
    elite = population(args.parents)[:args.elite] if args.parents else initial()
    out = args.folder
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "parents.npz", genomes=elite)
    rng = np.random.default_rng(args.seed)
    engine = Engine()
    try:
        info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        write(out / "search.json", dict(**info, signature=engine.signature, build=engine.gpu.build_id))
        hall = []
        for i in range(args.generations):
            x = breed(rng, elite, args.size)
            order = rank(engine, x, args.seed + i, args.reps, out / f"gen{i:02}.npz")
            elite = order[:args.elite]
            hall.extend(elite[:max(1, args.elite // 3)])
        x = np.unique(np.vstack([hall, elite]), axis=0)
        assessed = rank(engine, x, args.seed + args.generations, args.assess, out / "checked.npz")
        np.savez(out / "challengers.npz", genomes=assessed[:args.keep], signature=engine.signature)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
