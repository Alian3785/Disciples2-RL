"""Recover the quickest successful S103 episode from a finished PPO holdout.

Use exactly the final weights and the recorded episode seeds. Rank by day of
delivery, then decisions, then stable mode/index order. No policy selection
or optimizer steps. The extra output per episode is one 64-bit word.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cuda_driver import Cuda, I, U
import export_salty
import march
import replay80
import train


def indexed_source(src):
    # Keep the original CUDA forward pass and the aggregate counters. Reuse
    # each batch's output tail for a per-lane (win day, decision count).
    head, sep, body = src.partition("EXPORT void sample(")
    field = "    collect(out,ep);"
    if not sep or field not in body.split("\n}", 1)[0]:
        raise ValueError("Unexpected March sample kernel")
    return head + sep + body.replace(field, field + """
    out[12+COUNTER_N+id]=(u64(ep.m[M_won_days])<<32) | u32(ep.moves+ep.tactics);
""", 1)


def collect_holdout(meta, src, weights, modes):
    counters = train.COUNTERS + march.EXTRA_COUNTERS
    batch = meta["args"]["control"]
    if batch <= 0 or batch % replay80.WARP:
        raise ValueError("Expected complete warps in a control batch")
    gpu = Cuda()
    try:
        p = meta["args"]
        gpu.build(indexed_source(src), [f"-DREST_HP={p['rest_hp']}", f"-DCAST_HP={p['cast_hp']}"])
        march.upload(gpu)
        size = march.STATES
        dist, best, probs = [gpu.alloc(size*4*j) for j in (8, 1, 9)]
        gpu.prepare("predict", (size+63)//64, 128, gpu.upload(march.features()), gpu.upload(weights),
                    gpu.alloc(size*64), probs, gpu.alloc(size*4), dist, best)()
        n = len(counters)
        out = gpu.alloc((n+batch)*8)
        winners = {}
        for mode in modes:
            count = meta[mode]["episodes"]
            if not count or count % batch:
                raise ValueError(f"Incomplete holdout in {mode}")
            gpu.clear(out, n*8)
            words = np.empty(count, dtype=np.uint64)
            offset = U()
            launch = gpu.prepare("sample", batch//32, 32, dist, best, out, offset,
                                 U(meta["holdout_seed"]), I(int(mode=="greedy")))
            for start in range(0, count, batch):
                offset.value = start
                launch()
                data = gpu.download(out, n+batch, np.uint64)
                words[start:start+batch] = data[n:]
            actual = dict(zip(counters, map(int, data[:n]), strict=True))
            if actual != meta[mode]["totals"]:
                raise RuntimeError(f"Recorded {mode} totals do not match the final checkpoint")
            days, steps = words >> 32, words & 0xffffffff
            if (np.count_nonzero(days) != actual["wins"] or days.sum() != actual["won_days"]
                    or steps.sum() != actual["map"]+actual["battle"]):
                raise RuntimeError(f"Inconsistent per-episode results in {mode}")
            won = np.flatnonzero(days)
            order = np.lexsort((won, steps[won], days[won]))
            winners[mode] = (days, steps, won[order])
            print(mode, count, "episodes verified,", len(won), "victories", flush=True)
        return winners
    finally:
        gpu.close()


def highlight(run, modes=("greedy", "sampled")):
    meta, src, weights, sha = replay80.read_run(run)
    if march.OBJECTIVE != march.SALTY:
        raise ValueError("Expected a completed the_salty_dungeon run")
    ranked = collect_holdout(meta, src, weights, modes)
    leaders = []
    summary = {}
    for tie, mode in enumerate(modes):
        days, steps, won = ranked[mode]
        row = dict(episodes=len(days), victories=len(won))
        if len(won):
            best = int(won[0])
            first_day = int(days[best])
            row.update(day=first_day, same_day=int(np.count_nonzero(days == first_day)),
                       decisions=int(steps[best]), index=best, median_win_day=float(np.median(days[won])))
            leaders.append((first_day, int(steps[best]), tie, best))
        summary[mode] = row
    if not leaders:
        raise ValueError("No successful delivery in these holdout episodes")
    day, decisions, tie, index = min(leaders)
    mode = modes[tie]
    start = index - index % replay80.WARP
    warp = list(replay80.record(run, mode, start))
    days, steps, _ = ranked[mode]
    for rec in warp:
        t = rec["stats"]
        j = rec["index"]
        if (int(days[j]) != t["won_days"] or int(steps[j]) != t["map"]+t["battle"] or
                bool(days[j]) != bool(t["wins"])):
            raise RuntimeError(f"Trace mismatch in episode {j}")
    record = warp[index-start]
    t = record["stats"]
    if not (t["key_acquired"] and t["key_delivered"] and t["alive_leader"]
            and not t["capital_losses"] and t["nights"]+1 == day):
        raise RuntimeError("The chosen episode does not meet the mission goal")
    replay80.save(run, record)
    path = run / f"replay-{mode}-{index}.html"
    export_salty.export(run, mode, index, path)
    result = dict(criterion="Earliest delivery, then fewest decisions, mode order, episode index",
                  modes=summary, seed=meta["holdout_seed"], weights_sha256=sha, mode=mode,
                  index=index, day=day, decisions=decisions, file=path.name, verified_warp_start=start,
                  totals={key:t[key] for key in ("walks", "key_days", "dragon_days", "defeated",
                          "hero_levels", "town_captures", "bags_opened", "spell_casts", "skill_picks",
                          "party_defenses", "garrison_battles", "guardian_hp", "final_gold")})
    (run / "highlight.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--mode", choices=("both", "greedy", "sampled"), default="both")
    args = cli.parse_args()
    highlight(args.run, ("greedy", "sampled") if args.mode == "both" else (args.mode,))
