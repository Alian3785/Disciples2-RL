"""Audit S100's final holdout and export a single winning Duke to the saga."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from cuda_driver import Cuda, I, U, compile_module
import march
import replay80
import saga_carry as carry
import seal_map as board
import train


# The extra output belongs to the forward-only inspection kernel. It cannot
# change the learner, the policy inputs or the random numbers used in play.
DETAILS = ("level", "xp", "inv_lo", "inv_hi", "more_lo", "more_hi", "acquired", "unsold", "charges")


def instrument(src):
    def edit(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(f"S100 inspection point changed: {old}")
        src = src.replace(old, new)

    edit("int bar_at=HOME,bar_hp=0,", "u32 finish[9]={}; int bar_at=HOME,bar_hp=0,")
    edit("EVENT(17,ep.clear,ep.lost);", """
    ep.finish[0]=p.level(); ep.finish[1]=p.exp(p.leader);
    ep.finish[2]=u32(p.inv); ep.finish[3]=u32(p.inv>>32);
    ep.finish[4]=u32(p.more); ep.finish[5]=u32(p.more>>32);
    ep.finish[6]=u32(p.kit.data>>40); ep.finish[7]=p.valuables;
#ifdef BATTLE_TOOLS
    static_assert(N_TOOLS<=8, "S100 tool list grew");
    ep.finish[8]=p.kit.charges[0];
#endif
    EVENT(17,ep.clear,ep.lost);""")
    edit("EXPORT void roll(", "__device__ void roll(")
    edit("EXPORT void sample(const Dist *dist,const int *greedy,u64 *out,u32 start,u32 seed,int evaluation)",
         "EXPORT void inspect_seal(const Dist *dist,const int *greedy,u64 *out,u32 start,u32 seed,int evaluation,u32 *records)")
    edit("Episode ep=play<false>(agent,r);\n#endif\n    collect(out,ep);", """
    Episode ep=play<false>(agent,r);
#endif
    collect(out,ep);
    u32 *z=records+(start+id)*(21+COUNTER_N);
    z[0]=ep.moves;z[1]=ep.tactics;z[2]=ep.victories;z[3]=ep.clear;z[4]=ep.lost;z[5]=ep.nights;
    z[6]=ep.rests;z[7]=ep.enemy_actions;z[8]=ep.guards;z[9]=ep.survivors;z[10]=ep.hp_left;z[11]=ep.init_rounds;
    #pragma unroll 1
    for(int j=0;j<COUNTER_N;j++) z[12+j]=ep.m[j];
    for(int j=0;j<9;j++) z[12+COUNTER_N+j]=ep.finish[j];""")
    return src


def flags():
    p = train.parse(["--arena", "march", "--stop-at", "1"])
    return [f"-DREST_HP={p.rest_hp}", f"-DCAST_HP={p.cast_hp}", "--diag-suppress=177"]


def verify_totals(counters, raw, expected, gpu_totals=None):
    if len(raw) != expected["episodes"] or raw.shape[1] != len(counters):
        raise ValueError("S100 holdout shape mismatch")
    total = raw.sum(axis=0, dtype=np.int64)
    for i, k in enumerate(counters):
        if k in march.MAX_COUNTERS:
            total[i] = raw[:, i].max()
        if total[i] != expected["totals"][k] or (gpu_totals is not None and total[i] != gpu_totals[i]):
            raise ValueError(f"Different holdout totals for {k}")


def evaluate(run):
    meta, src, weights, sha = replay80.read_run(run)
    if march.OBJECTIVE != march.SEAL:
        raise ValueError("Only S100 supplies the first hero")
    counters = train.COUNTERS + march.EXTRA_COUNTERS
    n = meta["sampled"]["episodes"]
    if n % 32 or n != meta["greedy"]["episodes"]:
        raise ValueError("The two holdouts must consist of complete warps of equal size")
    width = len(counters) + len(DETAILS)
    gpu = Cuda()
    bank = {}
    try:
        gpu.build(instrument(src), flags())
        march.upload(gpu)
        count = march.STATES
        dist, best, probs = [gpu.alloc(count*4*size) for size in (8, 1, 9)]
        gpu.prepare("predict", (count+63)//64, 128, gpu.upload(march.features()), gpu.upload(weights),
                    gpu.alloc(count*64), probs, gpu.alloc(count*4), dist, best)()
        stats = gpu.alloc(8*len(counters))
        rec = gpu.alloc(4*n*width)
        for mode, name in enumerate(("sampled", "greedy")):
            gpu.clear(stats, 8*len(counters))
            for first in range(0, n, 2048):
                gpu.prepare("inspect_seal", min(2048, n-first)//32, 32, dist, best, stats,
                            U(first), U(meta["holdout_seed"]), I(mode), rec)()
            raw = gpu.download(rec, (n, width), np.int32)
            collected = gpu.download(stats, len(counters), np.uint64)
            bank[name] = raw[:, :len(counters)]
            bank["duke_" + name] = raw[:, len(counters):].view(np.uint32)
            verify_totals(counters, bank[name], meta[name], collected)
            print(name, n, "episodes verified,", meta[name]["totals"]["wins"], "wins", flush=True)
    finally:
        gpu.close()
    np.savez_compressed(run / "outcomes.npz", **bank, counters=counters, details=DETAILS,
                        sha=sha, seed=meta["holdout_seed"])


def inventory(detail, gear, prices):
    _, _, a, b, c, d, acquired, unsold, charges = map(int, detail)
    goods = carry.potable(a | (b << 32), c | (d << 32))
    while acquired:
        j = (acquired & -acquired).bit_length() - 1
        acquired &= acquired - 1
        for token in gear.tokens[gear.offsets[j]:gear.offsets[j+1]]:
            if token < 0:
                tool = -token-1
                remaining = (charges >> (4*tool)) & 15
                if remaining:
                    goods.append(dict(key=gear.tools[tool]["key"], charges=remaining))
            else:
                key = gear.keys[token-1]
                if key not in prices or (unsold >> j) & 1:
                    goods.append(dict(key=key))
    return carry.ranked(goods)


def select(run):
    """Prefer a sampled win, living Duke, full handoff, level, XP, then value."""
    gear = carry.gear.Equipment.from_sources(board.SOURCES, 0)
    prices = carry.gear.sale_prices()
    with np.load(run / "outcomes.npz", allow_pickle=False) as data:
        if list(data["details"]) != list(DETAILS):
            raise ValueError("Unknown format for first-mission inventory")
        counters = data["counters"].tolist()
        for mode in ("sampled", "greedy"):
            rows = data[mode]
            wins = np.flatnonzero(rows[:, counters.index("wins")])
            if not len(wins):
                continue
            info = data["duke_" + mode]
            live = rows[:, counters.index("alive_leader")]
            field = rows[:, counters.index("duke_wins")]
            best = None
            for i in wins:
                items = inventory(info[i], gear, prices)[:carry.ITEM_LIMIT]
                rank = (live[i], len(items), info[i, 0], info[i, 1], sum(map(carry.price, items)), field[i])
                if best is None or rank > best:
                    best, index = rank, int(i)
            return mode, index, info[index], inventory(info[index], gear, prices), dict(zip(counters, map(int, rows[index])))
    raise ValueError("No previous Duke exists before a first-mission victory")


def export(run):
    import seal_checks
    mode, index, detail, goods, stats = select(run)
    print("Selected", mode, index, "level and XP", detail[:2].tolist(), flush=True)
    record = next(v for v in replay80.record(run, mode, (index//32)*32) if v["index"] == index)
    if record["stats"] != stats:
        raise ValueError("Selected episode changed on replay")
    seal_checks.verify_replay(record)
    path = replay80.save(run, record)
    hero = carry.from_seal(path)
    if [hero["level"], hero["xp"]] != detail[:2].tolist() or hero["eligible"] != goods:
        raise ValueError("Final hero disagrees with the holdout")
    carry.read(hero, 2)
    shutil.copyfile(path, run / "replay.npz")
    carry.write(run / "duke.json", hero)
    print(json.dumps(hero, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--precompile", type=int, help="Compile inspection only for this SM number")
    cli.add_argument("--reuse", action="store_true", help="Reuse a previously inspected holdout")
    args = cli.parse_args()
    if args.precompile:
        settings = march.configure_run(args.run)
        src = train.cuda_source(march)
        if settings["signature"] != march.signature(src) or march.OBJECTIVE != march.SEAL:
            raise ValueError("Unexpected S100 source")
        print(compile_module(instrument(src), args.precompile, flags())[1])
    else:
        if not args.reuse:
            evaluate(args.run)
        elif hashlib.sha256((args.run / "agent.npz").read_bytes()).hexdigest() != str(
                np.load(args.run / "outcomes.npz", allow_pickle=False)["sha"]):
            raise ValueError("Stale S100 holdout")
        export(args.run)