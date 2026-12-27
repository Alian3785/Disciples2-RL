"""Record the actual decision stream of a saved Frontier policy. No weight updates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import frontier as arena
import train
from cuda_driver import Cuda, I, U

ROOT = Path(__file__).resolve().parent
RUN = "frontier66_diverse_20min_20261227_01"
MAX_ROWS, WORDS, WARP = 16384, 16, 32
COUNTERS = train.COUNTERS + arena.EXTRA_COUNTERS

# Additional fields are observability only. Keep the training sources and their
# signature intact. Entries 24..28 capture menus, lost turns and poison ticks.
BATTLE = r"""
D void chronicle(Episode &ep, const Party &p, const Combat &b,
                 int event, int a, int detail, u64 foes) {
    if(!ep.trace || ep.written>=16384) return;
    ep.record(p,event,a,detail,foes);
    u64 *x=ep.trace+16*(ep.written-1);
    x[11]=b.ids;
    x[12]=u32(b.slots) | (u64(b.stone)<<32) | (u64(b.imp)<<40) |
          (u64(b.poisoned)<<48) | (u64(b.enemy_guard)<<56);
    x[13]=b.forms;
    x[14]=b.defending | (u64(b.escaped)<<8) | (u64(b.paralyzed)<<16) |
          (u64(b.summoned)<<24) | (u64(b.fleeing)<<32) | (u64(b.active)<<40) |
          (u64(b.ward)<<48) | (u64(b.shield_mind)<<56);
    x[15]=b.stone_source;
}
#define COMBAT_EVENT(...) chronicle(ep,p,b,__VA_ARGS__)
"""

RECORDER = r"""
EXPORT void capture(const Dist *dist, const int *greedy, u32 *path, u64 *log,
                    int *counts, u32 seed, int start, int mode) {
    int t=threadIdx.x;
    Random r(t+start,seed);
    u32 *row=path+t;
    Agent agent{dist,greedy,mode,row,32};
    Episode ep=play<true>(agent,r,log+t*16384*16);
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
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise RuntimeError(f"Unrecognized Frontier source at {old}")
        source = source.replace(old, new)

    edit("trace+11*written++", "trace+16*written++")
    edit("int a=agent.act(s,0,r);", """int a=agent.act(s,0,r);
    if(ep.trace && ep.written<16384) {
        u64 *x=ep.trace+16*ep.written++;
        x[0]=24 | (u64(ep.nights+1)<<8) | (u64(ep.pos)<<20) | (u64(ep.moves+ep.tactics+1)<<32);
        x[5]=s | (u64(a)<<32);
    }""")
    edit("struct Turns {", BATTLE + "\nstruct Turns {")
    edit("if(b.stone&key) {b.stone&=~key;return;}",
         "if(b.stone&key) {b.stone&=~key; EVENT(25,i,byte(b.stone_source,i),b.foes);return;}")
    edit("if(b.paralyzed&self) {b.paralyzed&=~self;return;}",
         "if(b.paralyzed&self) {b.paralyzed&=~self;EVENT(26,who,0,b.foes);return;}")
    edit("if(!targets) {b.enemy_guard|=key;return;}",
         "if(!targets) {b.enemy_guard|=key;EVENT(27,i,0,b.foes);return;}")
    edit("if(!lane(b.foes,i)) return;", "EVENT(28,i,0,b.foes);if(!lane(b.foes,i)) return;")
    start = source.index("D void enemy_turn(")
    end = source.index("D int battle(int g", start)
    source = source[:start] + source[start:end].replace("EVENT(", "COMBAT_EVENT(") + source[end:]
    return "#define RECORD_FRONTIER\n" + source + "\n" + RECORDER


def read_run(run):
    meta = json.loads((run / "final.json").read_text(encoding="utf-8"))
    report = json.loads((ROOT / "results" / (run.name + ".json")).read_text(encoding="utf-8"))
    checkpoint = run / "agent.npz"
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if sha != report["weights_sha256"] or meta["holdout_seed"] != report["holdout"]["seed"]:
        raise ValueError("This checkpoint is not the final one in the run report.")
    src = train.cuda_source(arena)
    if arena.signature(src) != meta["arena_signature"] or report["signature"] != meta["arena_signature"]:
        raise ValueError("The simulation does not match the recorded run.")
    with np.load(checkpoint) as w:
        weights = np.concatenate([w[key].reshape(arena.BANKS, -1) for key in ("w1", "w2")], axis=1)
    return meta, src, weights.astype(np.float32), sha


def record(run, mode, start):
    meta, src, w, sha = read_run(run)
    if start % WARP or start < 0 or start + WARP > meta[mode]["episodes"]:
        raise ValueError("Expected an aligned warp within the holdout sample.")
    seed, greedy = meta["holdout_seed"], int(mode == "greedy")
    gpu = Cuda()
    try:
        # Same forward pass, CUDA compilation switches and effective thresholds
        # as frontier_search.py. The replay has no optimizer or update loop.
        p = train.parse("--arena frontier --stop-at 1".split())
        gpu.build(instrumented(src), [f"-DREST_HP={p.rest_hp}", f"-DCAST_HP={p.cast_hp}"])
        arena.upload(gpu)
        size = arena.STATES
        dist, best, probs = [gpu.alloc(size * 4 * width) for width in (8, 1, 9)]
        gpu.prepare("predict", (size + 63) // 64, 128, gpu.upload(arena.features()), gpu.upload(w),
                    gpu.alloc(size * 64), probs, gpu.alloc(size * 4), dist, best)()
        path = gpu.alloc(arena.LIMIT * WARP * 4)
        log = gpu.alloc(WARP * MAX_ROWS * WORDS * 8)
        out = gpu.alloc(WARP * (len(COUNTERS) + 1) * 4)
        gpu.prepare("capture", 1, WARP, dist, best, path, log, out, U(seed), I(start), I(greedy))()
        counts = gpu.download(out, (WARP, 1 + len(COUNTERS)))
        trail = gpu.download(path, (arena.LIMIT, WARP), np.uint32)
        traces = gpu.download(log, (WARP, MAX_ROWS, WORDS), np.uint64)
        pr = gpu.download(probs, (size, 9), np.float32)
        argmax = gpu.download(best, size)
        # Reproduce the same 32 indices in the ordinary forward-only kernel
        # with recording turned off, to cross-check all counters.
        aggregate = gpu.alloc(8 * len(COUNTERS))
        gpu.prepare("sample", 1, WARP, dist, best, aggregate, U(start), U(seed), I(greedy))()
        totals = gpu.download(aggregate, len(COUNTERS), np.uint64)
        if not np.array_equal(counts[:, 1:].sum(axis=0), totals):
            raise RuntimeError("The event recorder disagrees with the ordinary rollout.")
    finally:
        gpu.close()
    legal = arena.action_mask()
    for i, count in enumerate(counts):
        n = int(count[1] + count[2])
        trace = traces[i, :count[0]]
        moves = trail[:n, i]
        ids = moves & 65535
        chosen = (moves >> 16) & 15
        steps = trace[(trace[:, 0] & 255) == 24]
        if (count[0] >= MAX_ROWS or int(trace[-1, 0]) & 255 != 17 or len(steps) != n
            or not np.array_equal(steps[:, 5] & 65535, ids)
            or not np.array_equal(steps[:, 5] >> 32, chosen)
            or not np.array_equal(steps[:, 0] >> 32, np.arange(1, n + 1))
            or not np.all(legal[ids, chosen]) or (greedy and not np.array_equal(argmax[ids], chosen))
            or not np.allclose(pr[ids].sum(axis=1), 1.0, atol=1e-6)):
            raise ValueError(f"Decision stream mismatch in episode {i + start}")
        yield dict(seed=seed, mode=mode, index=start + i, sha=sha,
                   stats=dict(zip(COUNTERS, map(int, count[1:]), strict=True)), rows=trace,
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
              "hires", "upgrades", "swaps", "lessons", "purchases", "use_invulnerability", "end_two_incubi")
    print("index", *fields)
    for result in record(args.run, args.mode, args.start):
        save(args.run, result)
        print(result["index"], *(result["stats"][k] for k in fields))
