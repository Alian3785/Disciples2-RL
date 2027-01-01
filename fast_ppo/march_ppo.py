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
SALTY_PPO = dict(BEAST_PPO, hero="duke", lord="warrior", min_wins=0, stop_sampled=None,
                 seconds=600, seed=202612430, reward_scale=.05, vf=.018,
                 lr=.0032, entropy=.022, final_entropy=.0003)
WILD_PPO = dict(SALTY_PPO, seed=202612431, batch=3072, lr=.0034, entropy=.019,
                gae=.997, final_lr=.00055, final_entropy=.001, reward_scale=.025)
SEAL_PPO = dict(SALTY_PPO, seed=202612432, batch=3072, days=100, limit=3000,
                lr=.0035, gae=.998, entropy=.021, final_entropy=.0005)
SIMPLER_PPO = dict(SEAL_PPO, seed=42, batch=2048, days=300, limit=5000)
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
    records = None
    if hasattr(g, "wild_controls"):
        records = g.wild_controls(n, seed, mode)
    else:
        g.seed.value = seed
        g.eval_mode.value = mode
        assert n % g.par.control == 0
        for first in range(0, n, g.par.control):
            g.index.value = first
            g.sample()
    result = train.metrics(g.gpu.download(g.counts, len(g.counters), np.uint64), n, arena=march)
    if records is not None:
        result.update(records=records, seed=seed)
    return result


def parse_args(argv=None):
    campaigns = {march.WILD: WILD_PPO, march.SEAL: SEAL_PPO, march.SALTY: SALTY_PPO}
    campaigns.update(dict.fromkeys(march.SIMPLER_TIMES, SIMPLER_PPO))
    campaigns[march.CHARMED] = dict(SIMPLER_PPO, faction="mountain_clans", hero="g000uu0044")
    campaigns[march.TRADE] = SIMPLER_PPO
    profile = argparse.ArgumentParser(add_help=False)
    profile.add_argument("--map", choices=(*march.BOSS_OBJECTIVES, *campaigns),
                         help="Map name. Simpler Times uses default (two towns), default-blue-dragon "
                              "or default-capital (Mizrael). Omitting --map keeps the original mizrael arena.")
    profile.add_argument("--preset", choices=("elves",),
                         help="Train the Elven Alliance from scratch against Mizrael with one fixed PPO configuration")
    profile.add_argument("--resume", type=Path, help="Continue the final or last saved PPO checkpoint")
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
            previous = resume_metadata(selected.resume)
        except (OSError, ValueError) as error:
            profile.error(f"Cannot load PPO checkpoint: {error}")
        if previous.get("profile") != "pure_ppo" or previous.get("algorithm") != "PPO":
            profile.error("Expected a march_ppo.py checkpoint.")
        if selected.map and selected.map != previous["objective"]:
            profile.error("A continuation must use the original map.")
        selected.map = previous["objective"]
    selected.map = selected.map or "mizrael"
    if selected.map=="default-capital":
        from simpler_times import CAPITAL_WINS
        campaigns[selected.map]=dict(SIMPLER_PPO, min_wins=CAPITAL_WINS)
    if selected.map != "mizrael" and selected.preset:
        profile.error("The elves preset is for the Mizrael map.")
    if not selected.observations:
        selected.observations = previous["observations"] if previous else (
            "assault" if selected.map == "beast" else "menus" if selected.map in march.CAMPAIGNS else "campaign")
    parser = argparse.ArgumentParser(
        description=__doc__, parents=[profile],
        epilog="The default is --profile native. For the CUDA environment with Stoix FF-PPO "
               "on the_charmed_child and the_salty_dungeon, see --profile jax --help.")
    parser.add_argument("--check-only", action="store_true",
                        help="Check a standalone scenario on CUDA and exit without training")
    parser.set_defaults(observations=selected.observations, map=selected.map)
    march.add_planters_argument(parser, default=march.default_planters(selected.map))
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
                        help="Require learned skills for passive gear. The best owned item is then worn automatically.")
    march.event_rules.option(parser)
    parser.add_argument("--loot",type=Path,help="Custom JSON inventory, nine chests, ruins and city vaults")
    parser.add_argument("--disable-spell", dest="banned", nargs="+", default=(),
                        choices=march.magic_rules.KINDS, help="Disable selected categories")
    parser.add_argument("--terrain", choices=("flat","mixed"), default="mixed",
                        help="Roads, woods and water by default, flat for an ablation")
    parser.add_argument("--min-wins", type=int, default=33,
                        help="Victories required in the solo arena. Simpler Times fixes this at 33 personal "
                             "Duke victories for default-capital and zero for its other objectives.")
    parser.add_argument("--seconds", type=int, default=300)
    if selected.map == march.WILD:
        parser.add_argument("--days", "--max-days", type=int, default=previous["days"] if previous else 300,
                            help="Wild Mountains episode day limit (inherited on resume)")
        parser.add_argument("--limit", "--decisions", "--decision-limit", type=int,
                            default=previous["limit"] if previous else 5000,
                            help="Wild Mountains decisions per episode (inherited on resume)")
    else:
        parser.set_defaults(days=300, limit=5000 if selected.map in march.CAMPAIGNS else 6200)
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
    if selected.map in campaigns:
        parser.set_defaults(**campaigns[selected.map])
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
                            planters=previous.get("planters", "both"),
                            seed=(previous["seed"]+65537) % (1 << 31),
                            branch_entropy=previous["branch_entropy"], reward_scale=previous["reward_scale"],
                            lr=original["final_lr"], entropy=original["final_entropy"],
                            **{k: original[k] for k in keys},
                            **{k: v for k,v in previous.get("shaping", {}).items() if k in coefficients})
    args = parser.parse_args(argv)
    if args.check_only and (args.map not in march.STANDALONE or args.resume):
        parser.error("--check-only requires a standalone scenario and no --resume")
    if args.map == march.TRADE and args.planters != "none":
        parser.error("Trade Train has no mines or rod planters.")
    if args.map not in (march.SEAL, *march.STANDALONE) and args.planters != "both":
        parser.error("--planters applies to the_broken_seal and standalone maps. Use saga_ppo.py for missions 2–7.")
    if previous and args.planters != previous.get("planters", "both"):
        parser.error("Resuming requires the same rod planter mode.")
    if not (1 <= args.days <= 4095 and 32 <= args.limit <= 32768):
        parser.error("Days must be in [1,4095], decisions in [32,32768].")
    if args.map in campaigns and args.min_wins!=campaigns[args.map]["min_wins"]:
        parser.error(f"{args.map} requires --min-wins {campaigns[args.map]['min_wins']}.")
    if args.map in campaigns and (args.hero not in (campaigns[args.map]["hero"],"auto")
            or args.faction!=campaigns[args.map]["faction"]
            or args.lord!="warrior" or args.equipment!="price" or not args.equipment_skills
            or args.terrain!="mixed" or args.magic!="full" or args.banned
            or args.observations!="menus" or args.events is not None or args.loot):
        parser.error(f"{args.map} uses a fixed faction, hero, Warrior lord, full magic, gear and events.")
    if previous and args.events is not None:
        parser.error("Resume restores the scenario saved with the run")
    args.events = (previous.get("scenario_events", {}) if previous else march.event_rules.read(args.events))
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
        leader,_=march.DEFAULT_BOARD.roster.leader_spec(args.faction,args.lord,args.hero)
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
                or march.DEFAULT_BOARD.GAME[leader]!=previous["hero"]
                or set(args.banned)!=set(book.get("disabled",())) or args.terrain!=previous.get("terrain",book.get("terrain","mixed"))):
            parser.error("Resuming requires the same magic rules, leader, lord and terrain.")
        compatible = old_view == args.observations or (
            old_view in march.HEALER_SUPPLY_VIEWS and args.observations in march.HEALER_SUPPLY_VIEWS)
        if not (compatible and previous["faction"] == args.faction
                and (args.map == march.WILD or (previous["days"], previous["limit"]) == (args.days, args.limit))):
            parser.error("Resuming requires compatible episode limits, the same faction and policy inputs.")
        if args.seed == previous["seed"]:
            parser.error("Choose a fresh training seed when resuming.")
    return args


def resume_metadata(folder):
    final=folder/"final.json"
    if final.exists():
        return json.loads(final.read_bytes())
    meta=json.loads((folder/"clock.json").read_bytes())
    state=json.loads((folder/"checkpoint.json").read_bytes())
    if state.get("signature")!=meta["signature"] or state.get("update",0)<=0:
        raise ValueError("Invalid intermediate PPO checkpoint")
    meta.update(arena_signature=state["signature"],weights_sha256=state["weights_sha256"],
                adam_sha256=state.get("adam_sha256"),updates=state["update"],
                training={"steps":state["steps"]},before_final_check=state["elapsed"],
                intermediate=True)
    return meta


def restore_run(g, folder, parent_signature):
    """Continue the last iterate. Legacy runs saved only the two weight matrices."""
    meta = resume_metadata(folder)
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
    upgrade=bool(march.WILD_ROUTES and not meta.get("wild_routes"))
    defense_upgrade=bool(march.WILD_DEFENSE and not meta.get("wild_defense"))
    if upgrade:
        march.init_route_weights(w)
    if defense_upgrade:
        march.init_defense_weights(w)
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
                if upgrade:
                    march.init_route_weights(a)
                if defense_upgrade:
                    march.init_defense_weights(a)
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
                parent_update=meta["updates"],parent_intermediate=meta.get("intermediate",False),
                resumed_adam=bool(meta.get("adam_sha256")), initialized_routes=upgrade,
                initialized_defense=defense_upgrade,
                initial_adam_step=g.step.value, prior_seconds=meta.get("prior_seconds", 0)+meta["before_final_check"],
                prior_steps=meta.get("prior_steps", 0)+meta["training"]["steps"])


def main():
    # Keep the original CUDA-only path independent of JAX/Flax imports.
    backend = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    backend.add_argument("--profile", choices=("native", "jax"), default="native")
    selected, argv = backend.parse_known_args()
    if selected.profile == "jax":
        from jax_profile import main as train_reference
        return train_reference(argv)
    args = parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    salt = args.map in march.CAMPAIGNS
    wild = args.map==march.WILD
    seal = args.map==march.SEAL
    standalone = args.map in march.STANDALONE
    prefix = args.map+"_" if standalone else "seal_" if seal else "wild_" if wild else "salty_" if salt else "beast_" if args.map == "beast" else ""
    if args.check_only:
        prefix = "check_"+prefix
    out = args.output or train.ROOT / "runs" / f"pure_ppo_{prefix}{args.faction}_{stamp}"

    def report(value):
        # The existing CUDA ABI shares the same counter slots for both bosses.
        # Keep external metrics tied to the actual opponent on this map.
        if args.map != "beast" or not isinstance(value, dict):
            return value
        return {key.replace("mizrael", "beast").replace("guardian_", "beast_")
                   .replace("empire_goals", "beast_goals"): (v if key in ("scenario_events","events") else report(v))
                for key,v in value.items()}

    def save(name, value):
        (out / name).write_text(json.dumps(report(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def record(row):
        with (out / "curve.jsonl").open("a", encoding="utf-8") as file:
            print(json.dumps(report(row)), file=file)

    setup = perf_counter()
    if args.resume:
        parent = march.configure_run(args.resume)
        if march.PLANTERS != args.planters:
            raise ValueError("The checkpoint and clock.json disagree about rod planters.")
        parent_signature = march.signature(train.cuda_source(march))
        if parent["signature"] != parent_signature:
            raise ValueError("The simulation no longer matches the original run.")
        layout = (march.PHASES, march.features().tobytes(), march.action_mask().tobytes())
    # Wild Mountains can extend the episode without changing the policy layout.
    march.configure_mission(args.map, args.days, args.limit, args.min_wins, args.observations, args.faction,
                            branch_entropy=args.branch_entropy, reward_scale=args.reward_scale,
                            shaping=args.shaping, gate_stats=not salt, magic=args.magic!="off",
                            lord=args.lord, hero=args.hero, banned=args.banned, terrain=args.terrain,
                            equipment=args.equipment=="price",loot=args.loot,equipment_skills=args.equipment_skills,
                            events=args.events, planters=args.planters)
    if args.resume and layout != (march.PHASES, march.features().tobytes(), march.action_mask().tobytes()):
        raise ValueError("Source and destination policy inputs or actions disagree.")
    p = train.parse(["--arena", "march", "--seed", str(args.seed)], defaults=dict(
        batch=64 if args.check_only else args.batch, updates=min(1000000, (2**32-1)//max(1,args.batch)),
        interval=16, control=64 if args.check_only else 2048, holdout=args.holdout,
        epochs=args.epochs, gamma=args.gamma, gae=args.gae, vf=args.vf, clip=args.clip,
        lr=args.lr, final_lr=args.final_lr, entropy=args.entropy, final_entropy=args.final_entropy))
    p.uniform_start = args.observations in march.PPO_VIEWS and not args.resume
    out.mkdir(parents=True, exist_ok=False)
    sig = march.signature(train.cuda_source(march))
    extra_cuda = ""
    if wild:
        import wild_records
        extra_cuda = wild_records.kernel()
    g = train.Run(p, arena=march, extra_cuda=extra_cuda)
    try:
        if standalone:
            from cuda_driver import S, REF
            stack=S()
            g.gpu.call("cuCtxGetLimit",REF(stack),0)
            if stack.value<65536:
                g.gpu.call("cuCtxSetLimit",0,S(65536))
        if wild:
            g.wild_controls = wild_records.Controls(g.gpu, g.dist, g.greedy, g.counts, p.control)
        g.start()
        resumed = restore_run(g, args.resume, parent_signature) if args.resume else {}
        if p.uniform_start:
            mask = march.action_mask()
            probs = g.gpu.download(g.old, mask.shape, np.float32)
            if not np.allclose(probs, mask / mask.sum(1, keepdims=True), atol=1e-7, rtol=0):
                raise RuntimeError("Initial distribution is not uniform over valid actions")
        if not salt:
            boss = march.board.UNITS[march.board.ID[march.board.GUARDIAN_KEY]]
        meta = dict(objective=args.map, map_name=march.board.MAP_NAMES[args.map],
                    target=march.board.target_metadata() if salt else dict(unit=boss.key, name=boss.name, hp=boss.hp, armor=boss.armor,
                                terrain_armor=march.board.EMPIRE_ARMOR, position_yx=march.board.PLACES[march.board.MIZRAEL]),
                    faction=args.faction, hero=march.board.UNITS[march.board.ACADEMY.hero].key,
                    lord=args.lord, lord_bonuses=march.magic_rules.LORDS[args.lord],
                    start=march.board.start_metadata(), terrain=args.terrain,
                    landscape=march.board.terrain_metadata(), scenario_events=march.scenario_config(),
                    merchant=march.board.SHOPS if standalone else march.board.MARKETS if salt else march.gear_rules.sale_metadata(march.GEAR,march.board),
                    potions=march.board.potion_metadata() if standalone else dict(keys=march.board.POTIONS, stock=dict(zip(march.board.WARES,march.board.STOCK)),
                                 initial=march.board.INITIAL, chests=march.board.LOOT),
                    magic=march.MAGIC.metadata() if march.MAGIC else None,
                    equipment=march.board.equipment_metadata(march.GEAR) if salt else (
                        march.GEAR.metadata(march.board) if march.GEAR else None),
                    territory=march.board.territory_metadata(),
                    warrior_regen_pct=march.WARRIOR_REGEN, days=march.MAX_DAYS, limit=march.LIMIT,
                    min_wins=march.MIN_WINS, gate_stats=not salt, observations=march.OBSERVATIONS, profile="pure_ppo",
                    seed=args.seed, initialization="fresh", signature=sig, duration=args.seconds,
                    initial_policy="uniform_legal" if p.uniform_start else "random_logits",
                    algorithm="PPO", observation_rows=march.STATES, decision_heads=march.BANKS,
                    branch_entropy=args.branch_entropy, reward_scale=args.reward_scale,
                    device=g.gpu.name, args=vars(p), initial_sha256=hashlib.sha256(g.initial.tobytes()).hexdigest(),
                    schedule="linear decay during the first 90% of the budget")
        title = {march.TRADE:"Trade Train",march.CHARMED:"S117"}.get(args.map,
                    'Simpler Times' if standalone else 'S100' if seal else 'S143' if wild else 'S103' if salt else 'Solo leader')
        print(f"{title}: {meta['start']['name']} in slot {meta['start']['slot']}, "
              f"capital {meta['start']['at_yx']}, lord {args.lord}, terrain {args.terrain}",flush=True)
        if salt:
            print("Party", meta["start"]["formation"],meta["start"]["health"],
                  "capital garrison",meta["start"]["garrison"],flush=True)
        if seal or standalone:
            meta["planters"]=march.PLANTERS
            print("Rod planters", march.PLANTERS, flush=True)
        if standalone:
            meta["wild_routes"]=march.CONTEXT_ROUTES
            meta["fog_of_war"]=dict(persistent="terrain_and_sites",live="armies_and_hostile_rods",
                                    quest="scouted_gates" if march.board.CITY_GOALS else "currently_visible_only")
            if march.board.PERSONAL_WINS:
                meta["fog_of_war"]["quest"]="scouted_gate_after_personal_wins"
                print("Mizrael requires", march.MIN_WINS, "personal Duke victories", flush=True)
        if seal:
            meta["fog_of_war"]=dict(vision=march.board.VISION, persistent="terrain_and_sites",
                                    live="armies_and_hostile_rods",quest="currently_visible_only",
                                    discovery_reward=2,contextual_routes=march.CONTEXT_ROUTES)
            print("Human fog active. QUEST needs live sight. Exploration and navigation use PPO.",flush=True)
        if wild:
            meta["wild_routes"]=march.WILD_ROUTES
            meta["wild_defense"]=march.WILD_DEFENSE
            meta["wild_neutral_gap"]=march.WILD_NEUTRAL_GAP
            if march.WILD_NEUTRAL_GAP:
                meta["neutral_gap_penalty"]=dict(grace_days=march.board.NEUTRAL_GRACE,
                    daily_cap=march.board.NEUTRAL_DAILY_CAP,increment=1)
                print("Neutral victory gap penalty:",meta["neutral_gap_penalty"],flush=True)
            if march.WILD_DEFENSE:
                meta["approach_rewards"]=dict(march.board.APPROACH)
                print("Garrison threat context enabled. First approach bonuses:",march.board.APPROACH,flush=True)
            print(f"Episode limits: {march.MAX_DAYS} days, {march.LIMIT} decisions", flush=True)
        if march.EVENTS:
            print(f"Scenario: {len(march.EVENTS.events)} events, {len(march.EVENTS.stacks)} reserves, "
                  f"{len(march.EVENTS.patches)} terrain changes", flush=True)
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
        if args.check_only:
            if args.map == march.TRADE:
                from trade_checks import check
            elif args.map == march.CHARMED:
                from charmed_checks import check
            else:
                from simpler_checks import check
            meta.update(check_only=True, duration=0)
            save("clock.json",meta)
            checks=check(g)
            save("checks.json",checks)
            print(f"{args.map} CUDA checks passed, no optimizer updates. {out}", flush=True)
            return
        if args.observations in march.SUSTAIN_VIEWS:
            meta["roster"] = [dict(name=march.board.UNITS[i].name, number=march.board.UNITS[i].number)
                              for i in march.roster_ids()]
        holdout = (args.seed ^ 0xE9A4F73D) | (1 << 31)
        print("PPO resume" if resumed else "PPO from scratch", meta["map_name"], out, args.faction, args.seed,
              args.seconds, "s", meta["target"]["description"] if salt else f"gate after {march.MIN_WINS} wins", flush=True)
        contact_counter="quest_seen" if standalone else "gymner_contact" if seal else "shornhelm_contact" if wild else "approach_key" if salt else "mizrael_episodes"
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
                if salt:
                    print(f"{t:.2f}s {updates} updates {steps:,} steps {steps/max(active,1.e-9)/1.e6:.2f} M/s",flush=True)
                    for mode in modes:
                        z=pair[mode]
                        if standalone:
                            progress=(f"armies defeated {z['fights_won']:.2f}/6, mercs {z['mercenaries']:.2f}"
                                      if args.map==march.TRADE else
                                      f"target towns {z['city_peak']:.2f}/{len(march.board.CITY_GOALS)}" if march.board.CITY_GOALS else
                                      f"boss fights {z['boss_fights']:.2f}, peak damage {z['boss_peak']:.1f}%")
                            print(f"  {mode} win {z['win_rate']:.3%}, target seen {z['contact']:.2%}, "
                                  f"{progress}, hero level {z['duke_level']:.2f}, days {z['days']:.1f}, "
                                  f"AI battles {z['army_battles']:.2f}", flush=True)
                            if march.board.PERSONAL_WINS:
                                counts, n = z["totals"], z["episodes"]
                                print(f"    personal wins {z['direct_duke']:.2f}, "
                                      f"gate open {counts['assault_ready']/n:.2%}, "
                                      f"leadership {counts['leadership_parties']/n:.2%}, "
                                      f"incubus {counts['incubus_parties']/n:.2%}, "
                                      f"personal assaults {counts['assault_personal']}", flush=True)
                            continue
                        if seal:
                            print(f"  {mode} win {z['win_rate']:.3%}, Gymner {z['gymner_rate']:.2%}, "
                                  f"seen {z['fog']['seen_rate']:.2%}, QUEST {z['fog']['quest_rate']:.2%}, "
                                  f"charted {z['fog']['mapped']:.0f}, "
                                  f"ritual losses {z['ritual_loss_rate']:.2%}, Duke {z['duke_wins']:.2f} wins, "
                                  f"hero {z['hero_level']:.2f}, days {1+z['nights']:.1f}, "
                                  f"Clans {z['clans']['wins']:.2f} wins / {z['clans']['rods']:.2f} rods, "
                                  f"timeout {z['timeout_rate']:.2%}",flush=True)
                            continue
                        if wild:
                            stats=z["records"]
                            print(f"  {mode} win {z['win_rate']:.3%}, Shornhelm {z['shornhelm_rate']:.2%}, "
                                  f"Allemon {z['allemon_rate']:.2%}, Gumtik {z['gumtik_rate']:.2%}, "
                                  f"capital lost {z['capital_loss_rate']:.2%}, defenses {z['defenses']:.2f}, "
                                  f"wins {z['fights_won']:.2f} (max {stats['most_wins']['wins_in_combat']}), "
                                  f"Duke {stats['mean']['duke']:.2f} (max {stats['most_duke_wins']['duke']}), "
                                  f"hero {z['hero_level']:.2f}, days {stats['mean']['day']:.1f} "
                                  f"(max {stats['longest']['day']}), day 200+ {stats['reached']['200']/z['episodes']:.3%}, "
                                  f"both waves {stats['waves']['both']/z['episodes']:.2%}, "
                                  f"timeout {z['timeout_rate']:.2%}",flush=True)
                            continue
                        print(f"  {mode} win {z['win_rate']:.3%}, key {z['key_rate']:.2%}, "
                              f"dragon {z['beat_dragon']:.2%}, garrison fights {z['defenses']:.2f}, "
                              f"capital lost {z['capital_loss_rate']:.3%}, battles won {z['fights_won']:.2f}, "
                              f"hero {z['hero_level']:.2f}, days {1+z['nights']:.1f}, timeout {z['timeout_rate']:.2%}",
                              flush=True)
                else:
                    print(f"{t:.2f}s {updates} updates {steps:,} steps",
                          "win, gate unlocked, reached, fights, damage", [[round(pair[k][field], 4)
                          for field in ("win_rate", "gate_rate", "reached_mizrael", "fights_won", "mizrael_damage")]
                          for k in modes], flush=True)
                    skills=pair["sampled"]["skills"]
                    print(f"  sampled hero skills per episode {skills['picks']:.2f}, "
                          f"leadership ranks {skills['learned']['leadership']:.2f}",flush=True)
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
                    if wild:
                        # Make the optimizer restorable even if a segment is
                        # stopped deliberately before the final holdout.
                        np.savez(out/"adam.tmp.npz",step=g.step.value,
                                 m=g.gpu.download(g.m,g.initial.size,np.float32),
                                 v=g.gpu.download(g.v,g.initial.size,np.float32))
                        (out/"adam.tmp.npz").replace(out/"adam.npz")
                        save("checkpoint.tmp.json", dict(signature=sig,update=updates,steps=steps,elapsed=t,
                             control=checks,weights_sha256=hashlib.sha256((out/"agent.npz").read_bytes()).hexdigest(),
                             adam_sha256=hashlib.sha256((out/"adam.npz").read_bytes()).hexdigest()))
                        (out/"checkpoint.tmp.json").replace(out/"checkpoint.json")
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
            if first_contact is None and m["totals"][contact_counter]:
                first_contact = dict(update=updates, elapsed=perf_counter()-start,
                                     steps=steps, visits=m["totals"][contact_counter],
                                     episodes=m["episodes"])
                print("First target sighting" if standalone else "First training window with a battle", first_contact, flush=True)
            if first_win is None and m["totals"]["wins"]:
                first_win = dict(update=updates, elapsed=perf_counter()-start,
                                 steps=steps, wins=m["totals"]["wins"], episodes=m["episodes"])
                print("First training window with a win", first_win, flush=True)
            record(dict(phase="ppo", update=updates, elapsed=perf_counter()-start, steps=m["steps"],
                        seconds=m["seconds"], lr=lr, entropy=entropy,
                        contacts=m["totals"][contact_counter], wins=m["totals"]["wins"],
                        train={k: v for k,v in m.items() if k != "totals"}))
        # Always report the final iterate, even when a previous check was better.
        wall = perf_counter() - start
        g.save(out)
        np.savez(out / "adam.npz", step=g.step.value,
                 m=g.gpu.download(g.m,g.initial.size,np.float32), v=g.gpu.download(g.v,g.initial.size,np.float32))
        # A single cached argmax per base state cannot represent a contextual route.
        actions_file="base_actions.npy" if march.CONTEXT_ROUTES else "actions.npy"
        np.save(out / actions_file, g.gpu.download(g.greedy, march.STATES, np.int32), allow_pickle=False)
        final = {k: evaluate(g, mode, p.holdout, holdout) for k, mode in zip(modes, (1, 0))}
        total = train.metrics(totals, p.batch * updates, active, march)
        assert steps == total["steps"]
        # Separate the skill and spell policies from the value and hidden weights.
        params = g.gpu.download(g.weights,g.initial.shape,np.float32)
        def policy(w):
            return w.reshape(g.banks,-1)[:,1024:].reshape(g.banks,32,16)[:,:,:9]
        changes = np.linalg.norm(policy(params)-policy(g.initial),axis=(1,2))
        weights_changed = dict(zip(march.PHASES,map(float,changes),strict=True))
        if march.CONTEXT_ROUTES:
            diff=(params-g.initial).reshape(g.banks,-1)[:,1024:].reshape(g.banks,32,16)
            meta["route_actor_weight_changes"]={str(march.PHASES[b]):float(np.linalg.norm(diff[b,:20,12:16]))
                                                for b in march.route_banks()}
            if march.WILD_DEFENSE:
                meta["defense_actor_weight_changes"]={str(march.PHASES[b]):float(np.linalg.norm(diff[b,:28,12:16]))
                                                     for b in march.defense_banks()}
        meta["skill_actor_weight_changes"] = {str(s):weights_changed[s] for s in march.SKILLS.banks}
        if march.MAGIC:
            meta["magic_actor_weight_changes"] = {str(s):weights_changed[s] for s in march.MAGIC.banks}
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
