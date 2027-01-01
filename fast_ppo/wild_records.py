"""Exact S143 records for March controls and recorded holdouts.

Use the saved final weights, seeds and indices. Compare all aggregate counters
before reporting any records. No extra training or policy selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import march
import replay80
import train
import wild_map
from cuda_driver import Cuda, I, U

# Only store the statistics needed to compare individual episodes. Collect
# the ordinary totals as well, so the complete signed run can be verified.
FIELDS = ("day", "duke", "wins_in_combat", "garrison_wins", "spell_kills", "summon_wins",
          "walks", "hero_levels", "bags_opened", "town_captures", "objective_progress",
          "rod_count", "thief_uses", "thief_success", "capital_losses", "shornhelm",
          "allemon_killed", "gumtik_killed", "won", "lost", "day_limit", "decision_limit",
          "capital_wins", "city_wins", "field_wins", "city_transfers",
          "white_dragon", "defender_of_faith", "lost_to_dragon", "lost_to_defender")


def source():
    files = ("agent.cuh", *march.HEADERS, march.SOURCE, "ppo.cu", "mlp.cu")
    body = "\n".join((train.ROOT / name).read_text(encoding="utf-8") for name in files)
    return march.tables()+march.policy_source(body)+kernel()


def kernel():
    """Append a read-only variant of sample without changing the arena or the PPO rollout."""
    expressions = dict(day="min(int(DAYS), ep.nights+1)", won="ep.clear", lost="ep.lost",
                       wins_in_combat="ep.victories",
                       duke="ep.victories-ep.m[M_garrison_wins]-ep.m[M_spell_kills]-ep.m[M_summon_wins]")
    # Identify the two single-spawn armies by the scenario IDs, not by unit type.
    for template, won, lost in (("S143TM0017", "white_dragon", "lost_to_dragon"),
                                ("S143TM0019", "defender_of_faith", "lost_to_defender")):
        idx = wild_map.IDS.index(template)
        expressions[won] = f"ep.m[M_defeat_0+{idx}]"
        expressions[lost] = f"ep.m[M_loss_0+{idx}]"
    cols = "\n".join(f"    row[{i}]={expressions.get(key, f'ep.m[M_{key}]')};"
                     for i, key in enumerate(FIELDS))
    return f"""
EXPORT void wild_records(const Dist *dist,const int *greedy,u64 *totals,int *records,
                         u32 start,u32 seed,int mode) {{
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    Random r(id+start,seed);
    Agent agent{{dist,greedy,mode,nullptr,0}};
    Episode ep=play<false>(agent,r);
    int *row=records+id*{len(FIELDS)};
{cols}
    collect(totals,ep);
}}
"""


def describe(rows):
    data = dict(zip(FIELDS, rows.T, strict=True))
    if (np.any(data["duke"] < data["field_wins"]) or
            np.any(data["capital_wins"]+data["city_wins"] != data["garrison_wins"])):
        raise ValueError("Invalid attribution of combat wins")

    def record(*criteria):
        # Last key in lexsort is primary. A smaller episode index breaks ties.
        keys = [np.arange(len(rows))]
        keys.extend(-data[k] for k in reversed(criteria))
        i = int(np.lexsort(keys)[0])
        return dict(index=i, **{k:int(a[i]) for k,a in data.items()})

    samples = (50, 72, 73, 76, 77, 80, 100, 125, 150, 200, 250, 300)
    if march.MAX_DAYS > 300:
        samples += tuple(range(350, march.MAX_DAYS, 50)) + (march.MAX_DAYS,)
    dragon = data["white_dragon"] > 0
    defender = data["defender_of_faith"] > 0
    both = dragon & defender
    # Keep the distribution for arbitrary thresholds, including strictly >60.
    wins = ("duke", "wins_in_combat", "garrison_wins")
    histograms = {k:np.bincount(data[k]).tolist() for k in ("day", *wins)}
    over60 = {k:int((data[k] > 60).sum()) for k in wins}
    waves = dict(dragon=int(dragon.sum()), defender=int(defender.sum()), both=int(both.sum()),
                 dragon_then_lost_to_defender=int((dragon & (data["lost_to_defender"] > 0)).sum()),
                 lost_to_dragon=int(data["lost_to_dragon"].sum()),
                 lost_to_defender=int(data["lost_to_defender"].sum()),
                 reached_after_both={str(d):int((both & (data["day"]>=d)).sum())
                                     for d in samples if d >= 77})
    return dict(episodes=len(rows),
                waves=waves,
                over60=over60, histograms=histograms,
                mean={k:float(a.mean()) for k,a in data.items()},
                median={k:float(np.median(data[k])) for k in ("day", "duke", "walks")},
                reached={str(day):int((data["day"]>=day).sum()) for day in samples},
                longest=record("day", "duke"), most_duke_wins=record("duke", "day"),
                most_wins=record("wins_in_combat", "day"), most_cities=record("town_captures", "duke"),
                highest_level=record("hero_levels", "duke"),
                furthest=record("won", "shornhelm", "objective_progress", "duke"))


class Controls:
    """Play a control batch once and return both aggregate and per-episode counts."""

    def __init__(self, gpu, dist, best, counts, batch):
        if batch <= 0 or batch % 32:
            raise ValueError("Controls require complete warps")
        self.gpu = gpu
        self.batch = batch
        self.result = gpu.alloc(batch*len(FIELDS)*4)
        self.start, self.seed, self.mode = U(0), U(0), I(0)
        self.sample = gpu.prepare("wild_records", batch//32, 32, dist, best, counts, self.result,
                                  self.start, self.seed, self.mode)

    def __call__(self, n, seed, mode):
        if n <= 0 or n % self.batch:
            raise ValueError("Controls require complete batches")
        self.seed.value, self.mode.value = seed, mode
        rows = np.empty((n, len(FIELDS)), np.int32)
        for i in range(0, n, self.batch):
            self.start.value = i
            self.sample()
            rows[i:i+self.batch] = self.gpu.download(self.result, (self.batch, len(FIELDS)))
        return describe(rows)


def measure(run):
    meta, _, weights, sha = replay80.read_run(run)
    if march.OBJECTIVE != march.WILD:
        raise ValueError("Use a wild_mountains checkpoint")
    seed = meta["holdout_seed"]
    report = dict(run=run.name, weights_sha256=sha, arena_signature=meta["arena_signature"],
                  holdout_seed=seed, matched_all_counters=True)
    counters = train.COUNTERS+march.EXTRA_COUNTERS
    args = meta["args"]
    gpu = Cuda()
    try:
        gpu.build(source(), [f"-DREST_HP={args['rest_hp']}", f"-DCAST_HP={args['cast_hp']}"])
        march.upload(gpu)
        size = march.STATES
        dist, best, probs = [gpu.alloc(size*4*w) for w in (8,1,9)]
        gpu.prepare("predict", (size+63)//64, 128, gpu.upload(march.features()), gpu.upload(weights),
                    gpu.alloc(size*64), probs, gpu.alloc(size*4), dist, best)()
        counts = gpu.alloc(8*len(counters))
        control = Controls(gpu, dist, best, counts, args["control"])
        for mode in ("sampled","greedy"):
            n = meta[mode]["episodes"]
            gpu.clear(counts, 8*len(counters))
            records = control(n, seed, int(mode=="greedy"))
            counts_host = gpu.download(counts, len(counters), np.uint64)
            actual = dict(zip(counters, map(int,counts_host), strict=True))
            if actual != meta[mode]["totals"]:
                raise RuntimeError(f"Recorded totals disagree with the original {mode} holdout")
            if "records" in meta[mode] and meta[mode]["records"] != records:
                raise RuntimeError(f"Episode records disagree with the original {mode} holdout")
            report[mode] = records
    finally:
        gpu.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = measure(args.run)
    path = args.run/"records.json"
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n", encoding="utf-8")
    print(path)
    for mode in ("sampled", "greedy"):
        row = report[mode]
        print(mode, "day", row["longest"]["day"], "Duke wins", row["most_duke_wins"]["duke"],
              "all wins in combat", row["most_wins"]["wins_in_combat"],
              "best approach", row["furthest"]["objective_progress"])


if __name__=="__main__":
    main()
