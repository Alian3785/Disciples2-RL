"""Train or continue one March policy with PPO under a wall-clock budget."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import march
import train


# Budget-independent defaults. Individual CLI flags always take precedence.
TIERS_PPO = dict(batch=1536, epochs=3, gamma=.99975, gae=.99915, vf=.018,
                 lr=.004, final_lr=.00025, entropy=.012, final_entropy=.00015,
                 branch_entropy=24., reward_scale=.05)
SUSTAIN_PPO = dict(TIERS_PPO, branch_entropy=40., gamma=.9998, lr=.0038,
                   final_lr=.00028, seconds=600)
BEAST_PPO = dict(faction="legions", batch=1536, epochs=3, gamma=.99975, gae=.999,
                 lr=.004, final_lr=.0003, vf=.004, entropy=.012, final_entropy=.00015,
                 branch_entropy=12., seed=202612296, stop_sampled=.90)
ASSAULT_PPO = dict(BEAST_PPO, min_wins=50, gamma=.9998, gae=.99945, vf=.018,
                   lr=.0038, final_lr=.00032, branch_entropy=36., reward_scale=.05,
                   seed=202612406)
# This preset starts directly at the final gate. It never imports a prior
# policy, searches over strategies or changes rewards in response to a score.
ELVES_PPO = dict(faction="elves", observations="healer_pace", min_wins=60,
                 seconds=600, stop_sampled=.90, seed=202612401,
                 lr=.0051, final_lr=.00058, entropy=.008, final_entropy=.00025,
                 reward_scale=.027, hire_entropy=36., branch_entropy=26.,
                 potion_entropy=14., route_entropy=3., patrol_entropy=5.,
                 pair_weight=3.8, pair_arrival=140., pair_damage=180., pair_victory=245.,
                 level_weight=1.45, recovery_weight=2.8, survival_weight=2.,
                 protection_weight=25., experience_weight=.012, supply_weight=42.,
                 field_weight=3.5, tempo_weight=2., late_win_weight=0., lesson_weight=8.)


def now():
    return datetime.now(timezone.utc).isoformat()


def describe_party(row):
    """Show learned build choices and first encounters, without selecting models."""
    for mode in ("sampled", "greedy"):
        data = row[mode]
        t = data["totals"]
        n = data["episodes"]
        contacts = t["mizrael_episodes"]
        if march.OBSERVATIONS in march.SUSTAIN_VIEWS:
            if "first_dot_level" in t:
                count = t["first_damage_over_time"]
                rank = f"{t['first_dot_level']/count:.2f}" if count else "n/a"
                print(f"  {mode}  wins {t['wins']}/{n}  reached {contacts}/{n}  "
                      f"field {(t['defeated']-t['wins'])/n:.2f}  "
                      f"frost attackers {count}  mean level {rank}  "
                      f"shielded {t['first_dot_armor']}  iron skin {t['first_dot_iron']}  "
                      f"first damage {t['mizrael_first_damage']/max(1, contacts):.1f}", flush=True)
                continue
            if "first_healer_pair" in t:
                print(f"  {mode}  wins {t['wins']}/{n}  reached {contacts}/{n}  "
                      f"pair {t['first_healer_pair']}  safe pair {t['first_safe_pair']}  "
                      f"wins with pair {t['wins_healer_pair']}  "
                      f"healing >= protected hit {t['first_regenerating']}", flush=True)
                if "field_headroom" in t:
                    conditional = f"{t['wins']/contacts:.2%}" if contacts else "n/a"
                    print(f"    field {(t['defeated']-t['wins'])/n:.2f}  50+ {t['field_wins_50']}  "
                          f"55+ {t['field_wins_55']}  gate {t['gate_unlocked']}  "
                          f"wins per start {t['wins']/n:.3%}  wins if reached {conditional}", flush=True)
                continue
            print(f"  {mode}  wins {t['wins']}/{n}  reached {contacts}/{n}  "
                  f"shielded healers {t['first_warded_healers']/max(1, contacts):.2f}  "
                  f"group healing >= first hit at 50 armour {t['first_regenerating']}/{contacts}  "
                  f"dot damage {t['guardian_dot']/max(1, contacts):.1f}", flush=True)
            continue
        print(f"  {mode}  wins {t['wins']}/{n}  reached {contacts}/{n}  "
              f"zombie {t['built_0']/n:.1%}  templar {t['built_1']/n:.1%}  "
              f"first fight with two spectral warriors {t['first_pair_spectral']}/{contacts}  "
              f"two ghosts or shades {t['first_pair_controllers']}/{contacts}", flush=True)


def evaluate(g, mode, n, seed):
    """Split long runs into short GPU calls while keeping absolute episode IDs."""
    g.gpu.clear(g.counts, g.counter_bytes)
    g.seed.value = seed
    g.eval_mode.value = mode
    assert n % g.par.control == 0
    for first in range(0, n, g.par.control):
        g.index.value = first
        g.sample()
    return train.metrics(g.gpu.download(g.counts, len(g.counters), np.uint64), n, arena=march)


def parse_args(argv=None):
    profile = argparse.ArgumentParser(add_help=False)
    profile.add_argument("--map", choices=march.BOSS_OBJECTIVES,
                         help="Campaign variant: mizrael (default) or beast (Beast Map)")
    profile.add_argument("--preset", choices=("elves",),
                         help="Train the Elven Alliance from scratch against Mizrael with one fixed PPO configuration")
    profile.add_argument("--resume", type=Path, help="Continue the last weights and Adam state of a completed run")
    profile.add_argument("--observations", choices=("campaign", *march.PPO_VIEWS),
                         help="Use assault for Beast Map, tiers for Hordes, mixed for Empire, Elves and Mountain Clans")
    selected, _ = profile.parse_known_args(argv)
    if selected.preset:
        if selected.resume or selected.observations not in (None, ELVES_PPO["observations"]):
            profile.error("The elves preset starts from scratch and uses --observations healer_pace.")
        selected.observations = ELVES_PPO["observations"]
    previous = None
    if selected.resume:
        try:
            previous = json.loads((selected.resume / "final.json").read_bytes())
        except (OSError, ValueError) as error:
            profile.error(f"Cannot load the completed PPO run: {error}")
        if previous.get("profile") != "pure_ppo" or previous.get("algorithm") != "PPO":
            profile.error("Expected a completed march_ppo.py checkpoint.")
        if selected.map and selected.map != previous["objective"]:
            profile.error("A continuation must use the original map.")
        selected.map = previous["objective"]
    selected.map = selected.map or "mizrael"
    if selected.map == "beast" and selected.preset:
        profile.error("The elves preset is for the Mizrael map.")
    if not selected.observations:
        selected.observations = previous["observations"] if previous else (
            "assault" if selected.map == "beast" else "campaign")
    parser = argparse.ArgumentParser(description=__doc__, parents=[profile])
    parser.set_defaults(observations=selected.observations, map=selected.map)
    parser.add_argument("--faction", choices=march.FACTIONS, default="undead_hordes")
    parser.add_argument("--magic", choices=("full","army","off"), default="full",
                        help="Faction book. 'army' disables map damage and summoned battles.")
    parser.add_argument("--hero",default="auto",
                        help="Solo hero, e.g. counselor, duke, arch_devil. Auto follows faction and lord.")
    parser.add_argument("--lord", choices=tuple(march.magic_rules.LORDS), default="warrior")
    parser.add_argument("--equipment", choices=("price","claw"),default="price",
                        help="Auto-equip wearables by price. The policy picks battle items by key. "
                             "Use 'claw' for the Claw-only baseline.")
    parser.add_argument("--equipment-skills",action=argparse.BooleanOptionalAction,default=True,
                        help="Unlock passive gear by lord and rank. The best owned item is then worn automatically.")
    parser.add_argument("--loot",type=Path,help="Custom JSON inventory, nine chests, ruins and city vaults")
    parser.add_argument("--disable-spell", dest="banned", nargs="+", default=(),
                        choices=march.magic_rules.KINDS, help="Disable selected categories")
    parser.add_argument("--terrain", choices=("flat","mixed"), default="mixed",
                        help="Roads, woods and water by default, flat for an ablation")
    parser.add_argument("--min-wins", type=int, default=33,
                        help="Victories required to attack the target (50 for assault, 33 for menus)")
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--holdout", type=int, default=65536,
                        help="Independent final episodes per mode, in blocks of 2048")
    parser.add_argument("--stop-sampled", type=float, default=None, metavar="RATE",
                        help="Finish when two independent sampled controls reach this win fraction")
    parser.add_argument("--seed", type=int, default=202612401)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=.9997)
    parser.add_argument("--gae", type=float, default=.997)
    parser.add_argument("--vf", type=float, default=.025)
    parser.add_argument("--clip", type=float, default=.2)
    parser.add_argument("--lr", type=float, default=.007)
    parser.add_argument("--final-lr", type=float, default=.00015)
    parser.add_argument("--entropy", type=float, default=.016)
    parser.add_argument("--final-entropy", type=float, default=.0002)
    parser.add_argument("--branch-entropy", type=float, default=1.,
                        help="Multiplier of the PPO entropy coefficient at binary building forks")
    parser.add_argument("--reward-scale", type=float, default=1.,
                        help="Scale immediate and terminal rewards together before GAE")
    group = parser.add_argument_group("PPO profile coefficients")
    pair = selected.observations in march.PAIR_VIEWS
    coefficients = march.PAIR_DEFAULTS if pair else {**march.FORMATION_DEFAULTS, **march.SECTOR_DEFAULTS}
    if selected.observations == "assault":
        coefficients = march.ASSAULT_DEFAULTS
    if selected.observations in march.ATTRITION_VIEWS:
        coefficients = {**coefficients, **march.ATTRITION_DEFAULTS}
    if selected.observations in march.ATTRITION_XP_VIEWS:
        coefficients = {**coefficients, **march.ATTRITION_XP_DEFAULTS}
    if selected.observations in march.FOCUSED_XP_VIEWS:
        coefficients = {**coefficients, **march.FOCUSED_XP_DEFAULTS}
    if selected.observations in march.ENLISTMENT_VIEWS:
        coefficients = {**coefficients, **march.ENLISTMENT_DEFAULTS}
    supply = selected.observations in march.HEALER_SUPPLY_VIEWS
    if supply:
        coefficients = {**coefficients, **march.HEALER_SUPPLY_DEFAULTS}
    if selected.observations in march.HEALER_GROWTH_VIEWS:
        coefficients = {**coefficients, **march.HEALER_GROWTH_DEFAULTS}
    if selected.observations in march.HEALER_PACE_VIEWS:
        coefficients = {**coefficients, **march.HEALER_PACE_DEFAULTS}
    for key, default in coefficients.items():
        group.add_argument("--"+key.replace("_","-"), type=float,
                           help=f"Override {key.replace('_', ' ')} (default {default})")
    if selected.map == "beast":
        parser.set_defaults(faction="legions")
        if selected.observations == "menus":
            parser.set_defaults(**BEAST_PPO)
    if selected.observations == "assault":
        parser.set_defaults(**ASSAULT_PPO)
    if selected.observations == "tiers":
        parser.set_defaults(**TIERS_PPO)
    if selected.observations in march.SUSTAIN_VIEWS:
        parser.set_defaults(**SUSTAIN_PPO)
    if selected.preset:
        parser.set_defaults(**ELVES_PPO)
    if previous:
        original = previous["args"]
        book = previous.get("magic") or {}
        equipment = previous.get("equipment") or {}
        parser.set_defaults(equipment="price" if equipment else "claw",
                            equipment_skills=equipment.get("require_skills",True))
        parser.set_defaults(magic="full" if book else "off", hero=previous["hero"],
                            lord=previous.get("lord",book.get("lord","warrior")),
                            banned=book.get("disabled",()), terrain=previous.get("terrain",book.get("terrain","mixed")))
        keys = ("batch","epochs","gamma","gae","clip","vf","final_lr","final_entropy")
        # A new segment has its own budget and RNG stream. Start at the
        # previous endpoint by default, with optional explicit overrides.
        parser.set_defaults(faction=previous["faction"], min_wins=previous["min_wins"],
                            seed=(previous["seed"]+65537) % (1 << 31),
                            branch_entropy=previous["branch_entropy"], reward_scale=previous["reward_scale"],
                            lr=original["final_lr"], entropy=original["final_entropy"],
                            **{k: original[k] for k in keys},
                            **{k: v for k,v in previous.get("shaping", {}).items() if k in coefficients})
    args = parser.parse_args(argv)
    if args.loot and (args.equipment=="claw" or previous):
        parser.error("Use --loot with a fresh --equipment price run. Resume restores its own loot.")
    if previous and (bool(equipment)!=(args.equipment=="price") or
                     (equipment and equipment.get("require_skills",True)!=args.equipment_skills)):
        parser.error("Resuming requires the same equipment rules.")
    args.loot=equipment.get("layout") if previous else march.gear_rules.read_layout(args.loot)
    if args.magic=="army":
        args.banned=tuple(sorted(set(args.banned)|{"summon","damage"}))
    if args.magic=="off" and args.banned:
        parser.error("Use --magic full or army with category restrictions.")
    try:
        leader,_=march.board.roster.leader_spec(args.faction,args.lord,args.hero)
    except ValueError as exc:
        parser.error(str(exc))
    if args.observations in march.ATTRITION_VIEWS and args.faction != "mountain_clans":
        parser.error("Use --faction mountain_clans with --observations attrition.")
    if args.preset and args.faction != ELVES_PPO["faction"]:
        parser.error("The elves preset requires the elves faction.")
    args.shaping = {k: v for k in coefficients if (v := getattr(args, k)) is not None}
    if not supply and args.shaping.keys() & march.SECTOR_DEFAULTS.keys() and args.observations not in march.SECTOR_VIEWS:
        parser.error("Use --observations sectors with sector coefficients.")
    if args.shaping and not pair and args.observations not in (*march.FORMATION_VIEWS, "assault"):
        parser.error("Use --observations formation with formation coefficients.")
    if args.observations in march.SUSTAIN_VIEWS:
        if args.faction not in march.SUSTAIN_FACTIONS:
            parser.error(f"{args.observations} requires --faction from {march.SUSTAIN_FACTIONS}.")
    elif args.observations in march.LINEAGE_VIEWS and args.faction != "undead_hordes":
        parser.error(f"The {args.observations} profile requires --faction undead_hordes.")
    if args.seconds <= 0 or not 0 <= args.seed < 2**31:
        parser.error("Use a positive budget and a 31-bit seed.")
    if not 0 < args.holdout <= 2**22 or args.holdout % 2048:
        parser.error("--holdout must be a positive multiple of 2048 up to 4194304.")
    if not 0 <= args.min_wins < len(march.SQUADS):
        parser.error(f"--min-wins must be in [0, {len(march.SQUADS)-1}].")
    if args.stop_sampled is not None and not 0 < args.stop_sampled <= 1:
        parser.error("--stop-sampled must be a win fraction in (0, 1].")
    if not all(np.isfinite(v) and v >= 0 for v in (args.vf, args.entropy, args.final_entropy)):
        parser.error("Value loss and entropy coefficients must be finite and nonnegative.")
    if previous:
        old_view = previous["observations"]
        if (bool(book)!=(args.magic!="off") or args.lord!=previous.get("lord",book.get("lord","warrior"))
                or march.board.GAME[leader]!=previous["hero"]
                or set(args.banned)!=set(book.get("disabled",())) or args.terrain!=previous.get("terrain",book.get("terrain","mixed"))):
            parser.error("Resuming requires the same magic rules, leader, lord and terrain.")
        compatible = old_view == args.observations or (
            old_view in march.HEALER_SUPPLY_VIEWS and args.observations in march.HEALER_SUPPLY_VIEWS)
        if not (compatible and previous["faction"] == args.faction
                and previous["days"] == 300 and previous["limit"] == 6200):
            parser.error("Resuming requires the same faction, episode limits and policy inputs.")
        if args.seed == previous["seed"]:
            parser.error("Choose a fresh training seed when resuming.")
    return args


def restore_run(g, folder, parent_signature):
    """Continue the last iterate. Legacy runs saved only the two weight matrices."""
    meta = json.loads((folder / "final.json").read_bytes())
    if meta["arena_signature"] != parent_signature or meta["algorithm"] != "PPO":
        raise ValueError("Saved run and simulation signature disagree.")
    if meta["seed"] == g.par.seed:
        raise ValueError("Use a new --seed for the next PPO segment.")
    path = folder / "agent.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["weights_sha256"]:
        raise ValueError("Checkpoint does not match the previous final weights.")
    with np.load(path, allow_pickle=False) as data:
        w1, w2 = data["w1"], data["w2"]
        if w1.shape != (g.banks, 32, 32) or w2.shape != (g.banks, 32, 16):
            raise ValueError("Invalid checkpoint dimensions.")
        w = np.concatenate((w1.reshape(g.banks,-1), w2.reshape(g.banks,-1)), axis=1).ravel()
    if w.dtype != np.float32 or not np.isfinite(w).all():
        raise ValueError("Invalid PPO weights.")
    g.initial = w
    g.gpu.upload(w, g.weights)
    if meta.get("adam_sha256"):
        state = folder / "adam.npz"
        if hashlib.sha256(state.read_bytes()).hexdigest() != meta["adam_sha256"]:
            raise ValueError("Adam state does not match the previous final weights.")
        with np.load(state, allow_pickle=False) as data:
            for name, buf in (("m", g.m), ("v", g.v)):
                a = data[name]
                if (a.shape != w.shape or a.dtype != w.dtype or not np.isfinite(a).all()
                        or (name == "v" and (a < 0).any())):
                    raise ValueError("Invalid Adam moments.")
                g.gpu.upload(a, buf)
            g.step.value = int(data["step"].item())
            expected = meta.get("initial_adam_step", 0) + meta["updates"] * meta["args"]["epochs"]
            if g.step.value != expected:
                raise ValueError("Unexpected Adam step.")
    g.predict()
    g.gpu.sync()
    return dict(initialization="resume", initial_policy="checkpoint", parent=folder.name,
                parent_min_wins=meta["min_wins"], parent_observations=meta["observations"],
                parent_sha256=meta["weights_sha256"], parent_signature=parent_signature,
                resumed_adam=bool(meta.get("adam_sha256")),
                initial_adam_step=g.step.value, prior_seconds=meta.get("prior_seconds", 0)+meta["before_final_check"],
                prior_steps=meta.get("prior_steps", 0)+meta["training"]["steps"])


def main():
    args = parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    prefix = "beast_" if args.map == "beast" else ""
    out = args.output or train.ROOT / "runs" / f"pure_ppo_{prefix}{args.faction}_{stamp}"

    def report(value):
        # The existing CUDA ABI shares the same counter slots for both bosses.
        # Keep external metrics tied to the actual opponent on this map.
        if args.map != "beast" or not isinstance(value, dict):
            return value
        return {key.replace("mizrael", "beast").replace("guardian_", "beast_")
                   .replace("empire_goals", "beast_goals"): report(v) for key,v in value.items()}

    def save(name, value):
        (out / name).write_text(json.dumps(report(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def record(row):
        with (out / "curve.jsonl").open("a", encoding="utf-8") as file:
            print(json.dumps(report(row)), file=file)

    setup = perf_counter()
    if args.resume:
        parent = march.configure_run(args.resume)
        parent_signature = march.signature(train.cuda_source(march))
        if parent["signature"] != parent_signature:
            raise ValueError("The simulation no longer matches the original run.")
        layout = (march.PHASES, march.features().tobytes(), march.action_mask().tobytes())
    # Keep the campaign map, horizon and distance ranking. A continuation
    # may move the gate or change shaping, with identical inputs and masks.
    march.configure_mission(args.map, 300, 6200, args.min_wins, args.observations, args.faction,
                            branch_entropy=args.branch_entropy, reward_scale=args.reward_scale,
                            shaping=args.shaping, gate_stats=True, magic=args.magic!="off",
                            lord=args.lord, hero=args.hero, banned=args.banned, terrain=args.terrain,
                            equipment=args.equipment=="price",loot=args.loot,equipment_skills=args.equipment_skills)
    if args.resume and layout != (march.PHASES, march.features().tobytes(), march.action_mask().tobytes()):
        raise ValueError("Source and destination policy inputs or actions disagree.")
    p = train.parse(["--arena", "march", "--seed", str(args.seed)], defaults=dict(
        batch=args.batch, updates=min(1000000, (2**32-1)//max(1,args.batch)),
        interval=16, control=2048, holdout=args.holdout,
        epochs=args.epochs, gamma=args.gamma, gae=args.gae, vf=args.vf, clip=args.clip,
        lr=args.lr, final_lr=args.final_lr, entropy=args.entropy, final_entropy=args.final_entropy))
    p.uniform_start = args.observations in march.PPO_VIEWS and not args.resume
    out.mkdir(parents=True, exist_ok=False)
    sig = march.signature(train.cuda_source(march))
    g = train.Run(p, arena=march)
    try:
        g.start()
        resumed = restore_run(g, args.resume, parent_signature) if args.resume else {}
        if p.uniform_start:
            mask = march.action_mask()
            probs = g.gpu.download(g.old, mask.shape, np.float32)
            if not np.allclose(probs, mask / mask.sum(1, keepdims=True), atol=1e-7, rtol=0):
                raise RuntimeError("Initial distribution is not uniform over valid actions")
        boss = march.board.UNITS[march.board.ID[march.board.GUARDIAN_KEY]]
        meta = dict(objective=args.map, map_name=march.board.MAP_NAMES[args.map],
                    target=dict(unit=boss.key, name=boss.name, hp=boss.hp, armor=boss.armor,
                                terrain_armor=march.board.EMPIRE_ARMOR, position_yx=march.board.PLACES[march.board.MIZRAEL]),
                    faction=args.faction, hero=march.board.UNITS[march.board.ACADEMY.hero].key,
                    lord=args.lord, lord_bonuses=march.magic_rules.LORDS[args.lord],
                    start=march.board.start_metadata(), terrain=args.terrain,
                    landscape=march.board.terrain_metadata(),
                    merchant=march.gear_rules.sale_metadata(march.GEAR,march.board),
                    potions=dict(keys=march.board.POTIONS, stock=dict(zip(march.board.WARES,march.board.STOCK)),
                                 initial=march.board.INITIAL, chests=march.board.LOOT),
                    magic=march.MAGIC.metadata() if march.MAGIC else None,
                    equipment=march.GEAR.metadata(march.board) if march.GEAR else None,
                    territory=march.board.territory_metadata(),
                    warrior_regen_pct=march.WARRIOR_REGEN, days=march.MAX_DAYS, limit=march.LIMIT,
                    min_wins=march.MIN_WINS, gate_stats=True, observations=march.OBSERVATIONS, profile="pure_ppo",
                    seed=args.seed, initialization="fresh", signature=sig, duration=args.seconds,
                    initial_policy="uniform_legal" if p.uniform_start else "random_logits",
                    algorithm="PPO", observation_rows=march.STATES, decision_heads=march.BANKS,
                    branch_entropy=args.branch_entropy, reward_scale=args.reward_scale,
                    device=g.gpu.name, args=vars(p), initial_sha256=hashlib.sha256(g.initial.tobytes()).hexdigest(),
                    schedule="linear decay during the first 90% of the budget")
        print(f"Solo leader: {meta['start']['name']} in slot {meta['start']['slot']}, "
              f"capital {meta['start']['at_yx']}, lord {args.lord}, terrain {args.terrain}",flush=True)
        if march.MAGIC:
            print(f"Magic: {march.MAGIC.lord}, {march.MAGIC.allowed.bit_count()}/{len(march.MAGIC.rows)} "
                  f"spells, {len(march.MAGIC.groups)} categories, one PPO transition per cast",flush=True)
        if args.preset:
            meta["preset"] = args.preset
        if march.GEAR:
            print("Auto-equip wearables by price. Battle supplies selected by key.",
                  march.GEAR.tool_keys,flush=True)
        if march.SHAPING:
            meta["shaping"] = march.SHAPING.copy()
        meta.update(resumed)
        if args.observations in march.SUSTAIN_VIEWS:
            meta["roster"] = [dict(name=march.board.UNITS[i].name, number=march.board.UNITS[i].number)
                              for i in march.roster_ids()]
        holdout = (args.seed ^ 0xE9A4F73D) | (1 << 31)
        print("PPO resume" if resumed else "PPO from scratch", meta["map_name"], out, args.faction, args.seed, args.seconds, "s, gate after",
              march.MIN_WINS, "wins", flush=True)
        start = perf_counter()
        meta.update(start_utc=now(), preparation_seconds=start - setup, stop_sampled=args.stop_sampled)
        save("clock.json", meta)
        totals = np.zeros(len(g.counters), dtype=np.uint64)
        maxima = [j for j, name in enumerate(g.counters) if name in march.MAX_COUNTERS]
        updates = steps = checks = 0
        first_win = None
        first_contact = None
        active = next_check = 0.
        thresholds = {}
        modes = ("greedy", "sampled")
        while updates < p.updates:
            elapsed = perf_counter() - start
            if elapsed >= args.seconds and updates:
                break
            if elapsed >= next_check:
                seed = (args.seed + 0x234567 + 2 * checks) % (1 << 31)
                pair = {k: evaluate(g, mode, 8192, seed) for k, mode in zip(modes, (1, 0))}
                minimum = min(v["win_rate"] for v in pair.values())
                row = dict(phase="control", update=updates, steps=steps, minimum=minimum, **pair)
                # The initial control describes the starting weights, including on resume.
                # Only a new PPO iterate can earn a checkpoint or trigger early stopping.
                stop = (updates > 0 and args.stop_sampled is not None
                        and pair["sampled"]["win_rate"] >= args.stop_sampled)
                if stop or (updates > 0 and minimum >= 0.8 and "first90" not in thresholds):
                    confirm = {k: evaluate(g, mode, 8192, seed + 1) for k, mode in zip(modes, (1, 0))}
                    confirm["minimum"] = min(v["win_rate"] for v in confirm.values())
                    row["confirmation"] = confirm
                    stop = stop and confirm["sampled"]["win_rate"] >= args.stop_sampled
                    for label, cutoff in (("first80", .8), ("first90", .9)):
                        if label not in thresholds and min(minimum, confirm["minimum"]) >= cutoff:
                            thresholds[label] = perf_counter() - start
                            g.save(out)
                            (out / "agent.npz").rename(out / (label + ".npz"))
                t = perf_counter() - start
                record(dict(row, elapsed=t))
                print(f"{t:.2f}s {updates} updates {steps:,} steps",
                      "win, gate unlocked, reached, fights, damage", [[round(pair[k][field], 4)
                      for field in ("win_rate", "gate_rate", "reached_mizrael", "fights_won", "mizrael_damage")]
                      for k in modes], flush=True)
                if march.MAGIC:
                    rates=pair["sampled"]["magic"]
                    print(f"  sampled magic: tower {rates['tower_rate']:.1%}, learned {rates['learned']:.2f}, "
                          f"casts {rates['casts']:.2f}, active {rates['used_rate']:.1%}, "
                          f"PPO {steps/max(active,1.e-9)/1.e6:.2f} M/s",flush=True)
                if args.observations in march.LINEAGE_VIEWS:
                    describe_party(pair)
                if march.GEAR:
                    items=pair["sampled"]["equipment"]
                    print(f"  sampled gear: {items['chests']:.2f} chests, {items['auto_equips']:.2f} equipped, "
                          f"{items['full_at_finish']:.1%} all slots filled",flush=True)
                fear=pair["sampled"]["fear"]
                print(f"  sampled fear per episode: enemy escapes {fear['escapes']:.3f}/{fear['routes']:.3f}, "
                      f"fort/ruin stuns {fear['protected_stuns']:.3f}, "
                      f"party escapes {fear['party_escapes']:.3f}/{fear['party_routes']:.3f}",flush=True)
                territory=pair["sampled"]["territory"]
                sales=pair["sampled"]["sales"]
                upgrades=pair["sampled"]["settlements"]["upgrades"]
                print(f"  sampled per episode: {territory['tiles']:.1f} own, "
                      f"{territory['foreign_tiles']:.1f} enemy tiles, "
                      f"{sum(upgrades):.2f} city upgrades, {sales['sold']:.2f} valuables sold "
                      f"for {sales['gold']:.1f} gold",flush=True)
                if stop:
                    thresholds["sampled_target_s"] = t
                    print(f"Confirmed sampled target {args.stop_sampled:.1%} at {t:.2f}s", flush=True)
                    break
                if updates:
                    g.save(out)
                checks += 1
                next_check = t + 10.
                continue
            # The schedule is independent of every performance measurement.
            f = min(1., elapsed / (.9 * args.seconds))
            lr = p.lr + (p.final_lr - p.lr) * f
            entropy = p.entropy + (p.final_entropy - p.entropy) * f
            n = p.interval if elapsed + 1.0 < args.seconds else 1
            n = min(n, p.updates - updates)
            m = g.chunk(updates, n, entropy, lr)
            updates += n
            steps += m["steps"]
            active += m["seconds"]
            block = np.array([m["totals"][k] for k in g.counters], dtype=np.uint64)
            peaks = np.maximum(totals[maxima], block[maxima])
            totals += block
            totals[maxima] = peaks
            if first_contact is None and m["totals"]["mizrael_episodes"]:
                first_contact = dict(update=updates, elapsed=perf_counter()-start,
                                     steps=steps, visits=m["totals"]["mizrael_episodes"],
                                     episodes=m["episodes"])
                print("First training window with a battle", first_contact, flush=True)
            if first_win is None and m["totals"]["wins"]:
                first_win = dict(update=updates, elapsed=perf_counter()-start,
                                 steps=steps, wins=m["totals"]["wins"], episodes=m["episodes"])
                print("First training window with a win", first_win, flush=True)
            record(dict(phase="ppo", update=updates, elapsed=perf_counter()-start, steps=m["steps"],
                        seconds=m["seconds"], lr=lr, entropy=entropy,
                        contacts=m["totals"]["mizrael_episodes"], wins=m["totals"]["wins"],
                        train={k: v for k,v in m.items() if k != "totals"}))
        # Always report the final iterate, even when a previous check was better.
        wall = perf_counter() - start
        g.save(out)
        np.savez(out / "adam.npz", step=g.step.value,
                 m=g.gpu.download(g.m,g.initial.size,np.float32), v=g.gpu.download(g.v,g.initial.size,np.float32))
        np.save(out / "actions.npy", g.gpu.download(g.greedy, march.STATES, np.int32), allow_pickle=False)
        final = {k: evaluate(g, mode, p.holdout, holdout) for k, mode in zip(modes, (1, 0))}
        total = train.metrics(totals, p.batch * updates, active, march)
        assert steps == total["steps"]
        if march.MAGIC:
            # Compare actual actor logits' weights, independently of the
            # automatically changing value column and hidden layer.
            params = g.gpu.download(g.weights,g.initial.shape,np.float32)
            def policy(w):
                return w.reshape(g.banks,-1)[:,1024:].reshape(g.banks,32,16)[:,:,:9]
            start_bank = march.PHASES.index(march.MAGIC.study)
            changes = np.linalg.norm(policy(params)-policy(g.initial),axis=(1,2))
            meta["magic_actor_weight_changes"] = {str(s):float(v) for s,v in
                    zip(march.PHASES[start_bank:],changes[start_bank:],strict=True)}
            if not np.isfinite(changes).all() or g.step.value != meta.get("initial_adam_step",0)+updates*p.epochs:
                raise RuntimeError("Incomplete optimizer updates")
        result = dict(meta, finished_utc=now(), elapsed=perf_counter()-start, before_final_check=wall,
                      arena_signature=sig, budget=args.seconds, updates=updates, training=total,
                      weights_sha256=hashlib.sha256((out/"agent.npz").read_bytes()).hexdigest(),
                      adam_sha256=hashlib.sha256((out/"adam.npz").read_bytes()).hexdigest(),
                      first_training_win=first_win, first_training_contact=first_contact,
                      wall_steps_per_second=steps / wall, holdout_seed=holdout, **thresholds, **final)
        save("final.json", result)
        print("FINAL", steps, "steps", round(steps / wall / 1e6, 3), "M/s",
              [final[k]["win_rate"] for k in modes], flush=True)
        if args.preset:
            print("Holdout with final weights", flush=True)
            for mode in ("sampled", "greedy"):
                stats = final[mode]
                counts = stats["totals"]
                visits = counts["mizrael_episodes"]
                rate = f"{counts['wins']/visits:.2%}" if visits else "n/a"
                print(f"  {mode}  wins {counts['wins']}/{stats['episodes']} ({stats['win_rate']:.3%})  "
                      f"unlocked {counts['gate_unlocked']}  reached {visits}  wins if reached {rate}", flush=True)
            print("Results", (out/"final.json").resolve(), flush=True)
        if args.observations in march.LINEAGE_VIEWS:
            describe_party(final)
    finally:
        g.close()


if __name__ == "__main__":
    main()
