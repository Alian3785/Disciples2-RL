"""Record the actual decision stream of a saved March policy. No weight updates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import march as arena
import train
from cuda_driver import Cuda, I, U

ROOT = Path(__file__).resolve().parent
RUN = "march80_1h_20261227_a_extended2"
MAX_ROWS, WORDS, WARP = 32768, arena.TRACE_WORDS, 32

RECORDER = r"""
EXPORT void capture(const Dist *dist, const int *greedy, u32 *path, u64 *log,
                    int *counts, u32 seed, int start, int mode) {
    int t=threadIdx.x;
    Random r(t+start,seed);
    u32 *row=path+t;
    Agent agent{dist,greedy,mode,row,32};
    Episode ep=play<true>(agent,r,log+t*32768*TRACE_WORDS);
    if(agent.size) row[(agent.size-1)*32]=agent.last;
    int *out=counts+t*(13+COUNTER_N);
    out[0]=ep.written;
    out[1]=ep.moves; out[2]=ep.tactics; out[3]=ep.victories;
    out[4]=ep.clear; out[5]=ep.lost; out[6]=ep.nights; out[7]=ep.rests;
    out[8]=ep.enemy_actions; out[9]=ep.guards; out[10]=ep.survivors;
    out[11]=ep.hp_left; out[12]=ep.init_rounds;
    for(int i=0;i<COUNTER_N;i++) out[13+i]=ep.m[i];
}
"""


def instrumented(source):
    # Event layout is owned by Episode.record, including promotions and sales.
    return "#define RECORD_MARCH 1\n" + source + "\n" + RECORDER


def read_run(run):
    meta = json.loads((run / "final.json").read_text(encoding="utf-8"))
    checkpoint = run / "agent.npz"
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if meta.get("profile") == "pure_ppo" and "weights_sha256" in meta:
        # A standalone PPO run includes both signatures in its final metrics.
        report = meta
        holdout = (meta["seed"] ^ 0xE9A4F73D) | (1 << 31)
    else:
        report = json.loads((ROOT / "results" / (run.name + ".json")).read_text(encoding="utf-8"))
        holdout = report["holdout"]["seed"]
    if sha != report["weights_sha256"] or meta["holdout_seed"] != holdout:
        raise ValueError("This checkpoint is not the final one in the run report.")
    arena.configure_run(run)
    src = train.cuda_source(arena)
    if arena.signature(src) != meta["arena_signature"] or report["signature"] != meta["arena_signature"]:
        raise ValueError("The simulation does not match the recorded run.")
    with np.load(checkpoint) as w:
        weights = np.concatenate([w[key].reshape(arena.BANKS, -1) for key in ("w1", "w2")], axis=1)
    return meta, src, weights.astype(np.float32), sha


def record(run, mode, start):
    meta, src, w, sha = read_run(run)
    counters = train.COUNTERS + arena.EXTRA_COUNTERS
    if start % WARP or start < 0 or start + WARP > meta[mode]["episodes"]:
        raise ValueError("Expected an aligned warp within the holdout sample.")
    seed, greedy = meta["holdout_seed"], int(mode == "greedy")
    gpu = Cuda()
    try:
        # Same forward pass, CUDA compilation switches and effective thresholds
        # as march_search.py. The replay has no optimizer or update loop.
        p = train.parse("--arena march --stop-at 1".split())
        gpu.build(instrumented(src), [f"-DREST_HP={p.rest_hp}", f"-DCAST_HP={p.cast_hp}"])
        arena.upload(gpu)
        size = arena.STATES
        dist, best, probs = [gpu.alloc(size * 4 * width) for width in (8, 1, 9)]
        gpu.prepare("predict", (size + 63) // 64, 128, gpu.upload(arena.features()), gpu.upload(w),
                    gpu.alloc(size * 64), probs, gpu.alloc(size * 4), dist, best)()
        path = gpu.alloc(arena.LIMIT * WARP * arena.PATH_BYTES)
        log = gpu.alloc(WARP * MAX_ROWS * WORDS * 8)
        out = gpu.alloc(WARP * (len(counters) + 1) * 4)
        gpu.prepare("capture", 1, WARP, dist, best, path, log, out, U(seed), I(start), I(greedy))()
        counts = gpu.download(out, (WARP, 1 + len(counters)))
        trail = gpu.download(path, (arena.LIMIT, WARP), np.uint32)
        traces = gpu.download(log, (WARP, MAX_ROWS, WORDS), np.uint64)
        pr = gpu.download(probs, (size, 9), np.float32)
        argmax = gpu.download(best, size)
        # Reproduce the same 32 indices in the ordinary forward-only kernel
        # with recording turned off, to cross-check all counters.
        aggregate = gpu.alloc(8 * len(counters))
        gpu.prepare("sample", 1, WARP, dist, best, aggregate, U(start), U(seed), I(greedy))()
        totals = gpu.download(aggregate, len(counters), np.uint64)
        recorded = counts[:, 1:].sum(axis=0)
        # Match the CUDA aggregate for levels and packed damage/round peaks.
        for j, name in enumerate(counters):
            if name in arena.MAX_COUNTERS:
                recorded[j] = counts[:, 1+j].max()
        if not np.array_equal(recorded, totals):
            raise RuntimeError("The event recorder disagrees with the ordinary rollout.")
    finally:
        gpu.close()
    if greedy and start==0:
        # Keep the actual GPU argmax for paired horizon comparisons. This
        # removes differences between NumPy tanh and CUDA for tied choices.
        folder = ROOT / ".cache" / run.name
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder / "gpu_policy.npz",policy=argmax,counts=counts[:,1:],
                            sha=sha,seed=seed,signature=meta['arena_signature'])
    legal = arena.action_mask()
    for i, count in enumerate(counts):
        n = int(count[1] + count[2])
        trace = traces[i, :count[0]]
        moves = trail[:n, i]
        if arena.MAGIC or (arena.GEAR and arena.GEAR.tools):
            ids, chosen = np.divmod(moves & ((1<<20)-1), 9)
        else:
            ids = moves & 65535
            chosen = (moves >> 16) & 15
        steps = trace[(trace[:, 0] & 255) == 24]
        if (count[0] >= MAX_ROWS or int(trace[-1, 0]) & 255 != 17 or len(steps) != n
            or not np.array_equal(steps[:, 5] & 0xffffffff, ids)
            or not np.array_equal(steps[:, 5] >> 32, chosen)
            or not np.array_equal(steps[:, 0] >> 32, np.arange(1, n + 1))
            or not np.all(legal[ids, chosen]) or (greedy and not np.array_equal(argmax[ids], chosen))
            or not np.allclose(pr[ids].sum(axis=1), 1.0, atol=1e-6)):
            raise ValueError(f"Decision stream mismatch in episode {i + start}")
        factors = {}
        if arena.MAGIC:
            paired = (ids >= arena.MAGIC.root) & (chosen > 0)
            if not np.array_equal(steps[:,6]!=0,paired):
                raise ValueError("Missing or unexpected conditional spell draw")
            child, action = np.divmod(steps[paired,6], 9)
            if (not np.all(legal[child,action]) or not np.all(child>=arena.MAGIC.leaves[0])
                    or (greedy and not np.array_equal(argmax[child],action))):
                raise ValueError("Invalid conditional spell distribution")
            factors = {int(s):pr[s].tolist() for s in np.unique(child)}
        yield dict(seed=seed, mode=mode, index=start + i, sha=sha, factors=factors,
                   stats=dict(zip(counters, map(int, count[1:]), strict=True)), rows=trace,
                   moves=moves, probs=pr[ids])


def cache_path(run, mode, index):
    return ROOT / ".cache" / run.name / f"replay-{mode}-{index}.npz"


def save(run, record):
    path = cache_path(run, record["mode"], record["index"])
    path.parent.mkdir(exist_ok=True, parents=True)
    metadata = {k: v for k, v in record.items() if k not in ("rows", "moves", "probs")}
    np.savez_compressed(path, metadata=json.dumps(metadata), rows=record["rows"],
                        moves=record["moves"], probs=record["probs"])
    return path


def cached(run, mode, index):
    path = cache_path(run, mode, index)
    if not path.exists():
        save(run, next(x for x in record(run, mode, index // 32 * 32) if x["index"] == index))
    with np.load(path) as a:
        data = dict(**json.loads(str(a["metadata"])), rows=a["rows"], moves=a["moves"], probs=a["probs"])
    meta, _, _, sha = read_run(run)
    if (sha, meta["holdout_seed"], mode, index) != (data["sha"], data["seed"], data["mode"], data["index"]):
        raise ValueError("Stale replay cache")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / RUN)
    parser.add_argument("--mode", choices=["greedy", "sampled"], default="greedy")
    parser.add_argument("--start", type=int, default=0, help="first zero-based index, multiple of 32")
    args = parser.parse_args()
    fields = ("wins", "nights", "survivors", "battle_count", "mizrael_first_wins", "mizrael_rounds",
              "mizrael_first_protected_pair", "mizrael_first_accuracy_incubi", "summons", "deaths",
              "hires", "upgrades", "combat_50", "combat_100", "combat_200", "combat_life", "use_iron_skin","hire_5", "swaps", "lessons", "purchases", "use_invulnerability", "end_two_incubi")
    print("index", *fields)
    for result in record(args.run, args.mode, args.start):
        save(args.run, result)
        print(result["index"], *(result["stats"][k] for k in fields))
