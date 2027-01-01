"""Time a fixed number of full PPO updates on Legions vs Mizrael.

Use the same menus configuration, seeds and learning-rate schedule on
each checkout. No control episodes, policy search or evaluation in the timer.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import march
import train


def measure(g, seed):
    p = g.par
    p.seed = seed
    g.start()
    initial = hashlib.sha256(g.initial.tobytes()).hexdigest()
    totals = np.zeros(len(g.counters), np.uint64)
    active = 0.
    start = perf_counter()
    for first in range(0, p.updates, p.interval):
        fraction = min(1., first / (.9 * p.updates))
        lr = p.lr + (p.final_lr-p.lr) * fraction
        entropy = p.entropy + (p.final_entropy-p.entropy) * fraction
        result = g.chunk(first, min(p.interval, p.updates-first), entropy, lr)
        active += result["seconds"]
        totals += np.asarray([result["totals"][k] for k in g.counters], np.uint64)
    wall = perf_counter() - start
    metrics = train.metrics(totals, p.batch * p.updates, active, march)
    weights = g.gpu.download(g.weights, g.initial.shape, np.float32)
    if not np.isfinite(weights).all() or np.array_equal(weights, g.initial) or g.step.value != p.updates*p.epochs:
        raise RuntimeError("Incomplete PPO training")
    return dict(seed=seed, initial_sha256=initial, episodes=metrics["episodes"],
                map=metrics["totals"]["map"], battle=metrics["totals"]["battle"],
                steps=metrics["steps"], ppo_s=active, wall_s=wall,
                ppo_steps_per_second=metrics["steps_per_second"], wall_steps_per_second=metrics["steps"]/wall,
                nights=metrics["nights"], wins=metrics["totals"]["wins"], magic=metrics.get("magic"),
                equipment=metrics.get("equipment"), travel=metrics["travel"],
                settlements=metrics["settlements"], territory=metrics["territory"], sales=metrics["sales"],
                fear=metrics["fear"], enemy_ai=metrics["enemy_ai"],
                start_solo=metrics["totals"]["start_solo"],
                weights_sha256=hashlib.sha256(weights.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--magic", choices=("full","off"), default="full")
    parser.add_argument("--equipment", choices=("price","claw"),default="price")
    march.event_rules.option(parser)
    parser.add_argument("--loot",type=Path)
    parser.add_argument("--hero", default="auto", help="Solo Legion hero, e.g. counselor, duke or arch_devil.")
    parser.add_argument("--lord", choices=tuple(march.magic_rules.LORDS), default="warrior")
    parser.add_argument("--equipment-skills", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--terrain", choices=("flat", "mixed"), default="mixed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[202612295, 202612296, 202612297])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(not 0 <= seed < 2**31 for seed in args.seeds):
        parser.error("Use 31-bit seeds")
    if args.updates<=0 or args.updates*1536>=2**32:
        parser.error("Choose a positive number of updates within the 32-bit episode budget")
    march.configure_mission("mizrael", 300, 6200, 33, "menus", "legions",
                            branch_entropy=12, gate_stats=True, magic=args.magic=="full",
                            lord=args.lord, hero=args.hero, terrain=args.terrain,
                            equipment=args.equipment=="price", equipment_skills=args.equipment_skills,
                            loot=march.gear_rules.read_layout(args.loot), events=march.event_rules.read(args.events))
    p = train.parse(["--arena", "march", "--updates", str(args.updates)], defaults=dict(
        interval=16, batch=1536, epochs=3, lr=.004, final_lr=.0003, gamma=.99975,
        gae=.999, vf=.004, entropy=.012, final_entropy=.00015))
    p.uniform_start = True
    args.output.mkdir(parents=True, exist_ok=False)
    signature = march.signature(train.cuda_source(march))
    g = train.Run(p, arena=march)
    try:
        result = dict(device=g.gpu.name, build=g.gpu.build_id, signature=signature,
                      objective=march.OBJECTIVE, faction=march.board.FACTION, observations=march.OBSERVATIONS,
                      hero=march.board.UNITS[march.board.ACADEMY.hero].key, lord=args.lord,
                      start=march.board.start_metadata(), terrain=args.terrain,
                      landscape=march.board.terrain_metadata(), scenario_events=march.scenario_config(),
                      merchant=march.gear_rules.sale_metadata(march.GEAR,march.board),
                      territory=march.board.territory_metadata(),
                      updates=p.updates, batch=p.batch, epochs=p.epochs, runs=[],
                      magic=march.MAGIC.metadata() if march.MAGIC else None,
                      equipment=march.GEAR.metadata(march.board) if march.GEAR else None)
        for seed in args.seeds:
            row = measure(g, seed)
            result["runs"].append(row)
            print(f"{seed}  {row['steps']:,} decisions  {row['ppo_s']:.3f}s  "
                  f"{row['ppo_steps_per_second']/1e6:.3f} M/s", flush=True)
            (args.output/"summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    finally:
        g.close()


if __name__ == "__main__":
    main()
