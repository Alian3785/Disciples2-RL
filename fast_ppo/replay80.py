"""Record the actual decision stream of a saved March policy. No weight updates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import march as arena
import train
from cuda_driver import Cuda, DEV, I, U

ROOT = Path(__file__).resolve().parent
RUN = "march80_1h_20261227_a_extended2"
MAX_ROWS, WARP = 32768, 32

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
    if arena.OBJECTIVE in arena.CAMPAIGNS:
        # A map frame stores every mobile stack. Avoid expanding the same
        # campaign serializer at every action in both simulation kernels.
        source=source.replace("D void record(", "__device__ __noinline__ void record(")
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
    yield from _record(run, mode, start, meta, src, w, sha)


def record_control(run, checkpoint, report, start):
    """Replay a saved periodic S143 control without treating it as the final holdout."""
    settings = arena.configure_run(run)
    src = train.cuda_source(arena)
    if arena.OBJECTIVE != arena.WILD or arena.signature(src) != settings["signature"]:
        raise ValueError("The simulation does not match the recorded S143 control.")
    checks = [r for line in (run/"curve.jsonl").read_text(encoding="utf-8").splitlines()
              if line.endswith("}") and (r := json.loads(line))["phase"] == "control"]
    index, mode = report["control"], report["mode"]
    if mode not in ("sampled", "greedy") or not 0 <= index < len(checks):
        raise ValueError("Invalid control index or policy mode")
    row = checks[index]
    seed = (settings["seed"] + 0x234567 + 2 * index) % (1 << 31)
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if (report["update"] != row["update"] or report["seed"] != seed or
            report["sha256"] != sha or report["episodes"] != row[mode]["episodes"] or
            report["matched_counters"] != len(row[mode]["totals"])):
        raise ValueError("Control weights or statistics do not match the log.")
    with np.load(checkpoint) as w:
        weights = np.concatenate([w[key].reshape(arena.BANKS, -1) for key in ("w1", "w2")], axis=1)
    meta = dict(row, holdout_seed=seed, arena_signature=settings["signature"])
    yield from _record(run/checkpoint.stem, mode, start, meta, src, weights.astype(np.float32), sha)


def _record(run, mode, start, meta, src, w, sha):
    words = arena.TRACE_WORDS
    step_shift = 33 if arena.OBJECTIVE in arena.CAMPAIGNS else 32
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
        log = gpu.alloc(WARP * MAX_ROWS * words * 8)
        out = gpu.alloc(WARP * (len(counters) + 1) * 4)
        gpu.prepare("capture", 1, WARP, dist, best, path, log, out, U(seed), I(start), I(greedy))()
        counts = gpu.download(out, (WARP, 1 + len(counters)))
        trail = gpu.download(path, (arena.LIMIT, WARP), np.uint32)
        if np.any((counts[:,0]<=0) | (counts[:,0]>=MAX_ROWS)):
            raise RuntimeError("Empty or truncated March event trace")
        # A map frame can include a full fog bitmap. Copying capacity instead
        # of the live rows would retain nearly 1 GB per replay warp on S100.
        pitch=MAX_ROWS*words*np.dtype(np.uint64).itemsize
        traces=[gpu.download(DEV(log.value+i*pitch),(int(rows),words),np.uint64)
                for i,rows in enumerate(counts[:,0])]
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
    if greedy and start==0 and not arena.CONTEXT_ROUTES:
        # Keep the actual GPU argmax for paired horizon comparisons. This
        # removes differences between NumPy tanh and CUDA for tied choices.
        folder = ROOT / ".cache" / run.name
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder / "gpu_policy.npz",policy=argmax,counts=counts[:,1:],
                            sha=sha,seed=seed,signature=meta['arena_signature'])
    legal = arena.action_mask()
    for i, count in enumerate(counts):
        n = int(count[1] + count[2])
        trace = traces[i]
        moves = trail[:n, i]
        ids, chosen = np.divmod(moves & ((1<<20)-1), 9)
        steps = trace[(trace[:, 0] & 255) == 24]
        probs, best_actions = pr[ids], argmax[ids]
        if arena.CONTEXT_ROUTES:
            # Identical base rows may have different probabilities in one
            # replay. Use the actual per-step CUDA softmax, including zeros.
            routed=steps[:,23]==1
            sub=arena.LANDMARK+6144+5*256+64
            expected=(ids<4096) | ((ids>=arena.GOAL)&(ids<arena.LANDMARK))
            if arena.OBJECTIVE==arena.SEAL:
                expected|=(ids>=4352)&(ids<5120)
            else:
                expected|=(ids>sub)&(ids<sub+72)
            if not np.array_equal(expected,routed):
                raise ValueError("Missing or unexpected navigation context")
            defense=steps[:,23]==2
            expected_defense=(((ids>=5120)&(ids<arena.GOAL)) |
                              ((ids>=arena.LANDMARK+2048)&(ids<arena.LANDMARK+6144)))
            if not np.array_equal(expected_defense & arena.WILD_DEFENSE,defense):
                raise ValueError("Missing or unexpected S143 garrison context")
            if arena.WILD_DEFENSE:
                counters_here=dict(zip(counters,map(int,count[1:]),strict=True))
                threats=steps[defense,27]
                active=(threats&255)>0
                early=active & (((threats>>8)&255)>1)
                if (routed.sum()!=counters_here["nav_choices"] or defense.sum()!=counters_here["fort_choices"] or
                        active.sum()!=counters_here["fort_alerts"] or early.sum()!=counters_here["fort_early_alerts"]):
                    raise ValueError("S143 observation counts differ from the replay")
            routed|=defense
            prob=steps[routed,7:16].astype(np.uint32).view(np.float32)
            if not np.isfinite(prob).all() or (prob<0).any() or np.any(prob[~legal[ids[routed]]]):
                raise ValueError("Invalid contextual action probabilities")
            probs[routed]=prob
            best_actions[routed]=prob.argmax(axis=1)
        if (count[0] >= MAX_ROWS or int(trace[-1, 0]) & 255 != 17 or len(steps) != n
            or not np.array_equal(steps[:, 5] & 0xffffffff, ids)
            or not np.array_equal(steps[:, 5] >> 32, chosen)
            or not np.array_equal(steps[:, 0] >> step_shift, np.arange(1, n + 1))
            or not np.all(legal[ids, chosen]) or (greedy and not np.array_equal(best_actions, chosen))
            or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)):
            raise ValueError(f"Decision stream mismatch in episode {i + start}")
        paired = (ids >= arena.SKILLS.root)
        if arena.MAGIC:
            paired |= (ids >= arena.MAGIC.root) & (chosen > 0)
        if not np.array_equal(steps[:,6]!=0,paired):
            raise ValueError("Missing or unexpected conditional skill or spell draw")
        child, action = np.divmod(steps[paired,6], 9)
        skill = ids[paired] >= arena.SKILLS.root
        parents = chosen[paired]
        if (np.any(child >= arena.STATES) or not np.all(legal[child,action])
                or np.any(parents[skill] == 0)
                or np.any(ids[paired][skill] >= arena.SKILLS.leaves[0])
                or np.any((child[skill]-arena.SKILLS.root)//1024 != parents[skill])
                or (arena.MAGIC and np.any((child[~skill] < arena.MAGIC.leaves[0]) |
                                           (child[~skill] >= arena.SKILLS.root)))
                or (greedy and not np.array_equal(argmax[child],action))):
            raise ValueError("Invalid conditional skill or spell distribution")
        factors = {int(s):pr[s].tolist() for s in np.unique(child)}
        yield dict(seed=seed, mode=mode, index=start + i, sha=sha, factors=factors,
                   stats=dict(zip(counters, map(int, count[1:]), strict=True)), rows=trace,
                   moves=moves, probs=probs)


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
    objective=json.loads((args.run/"clock.json").read_bytes()).get("objective")
    if objective==arena.WILD:
        fields=("wins","nights","survivors","battle_count","shornhelm","allemon_killed","gumtik_killed",
                "garrison_battles","garrison_wins","capital_losses","hero_levels","reserve_hires",
                "reserve_transfers","city_transfers","rod_count","thief_uses","attacker_casts")
    elif objective==arena.SALTY:
        fields=("wins","nights","survivors","battle_count","key_acquired","dragon_beaten",
                "garrison_battles","garrison_wins","party_defenses","capital_losses","hero_levels",
                "town_captures","ruins_cleared","bags_opened","spell_casts","skill_picks")
    print("index", *fields)
    for result in record(args.run, args.mode, args.start):
        save(args.run, result)
        print(result["index"], *(result["stats"][k] for k in fields))
