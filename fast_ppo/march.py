"""Observations, masks, training counters and CUDA inputs for the faction campaign."""
from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np

from expedition import M_COST, C_COST, OPTIONS, PATHS
import march_map as board
from march_roster import hit_limit
import march_land as land
import march_magic as magic_rules
import march_equipment as gear_rules
import march_events as event_rules
import march_skills as skill_rules
from stoix.envs import number_grid_enemy_rules as enemy_rules

NAME = "march"
DEFAULT_BOARD = board
SALTY = "the_salty_dungeon"
SEAL = "the_broken_seal"
WILD = "wild_mountains"
WILD_ROUTES = False
CONTEXT_ROUTES = False
WILD_DEFENSE = False
WILD_NEUTRAL_GAP = False
SIMPLER_TIMES = ("default", "default-blue-dragon", "default-capital")
CHARMED = "the_charmed_child"
TRADE = "trade_train"
STANDALONE = (*SIMPLER_TIMES, CHARMED, TRADE)
SAGA = tuple(f"saga_{i}" for i in range(2,8)) + STANDALONE
CAMPAIGNS = (SALTY, WILD, SEAL, *SAGA)
PLANTER_MODES = ("both", "none", "agent", "ai")
DEFAULT_PLANTERS = "none"
PLANTERS = DEFAULT_PLANTERS
TRACE_WORDS = 29
OBJECTIVE = "clear"
OBJECTIVES = ("clear", "mizrael")
BOSS_OBJECTIVES = tuple(board.MAP_NAMES)
FACTIONS = tuple(board.FACTIONS)
WARRIOR_REGEN = 15
MAGIC = None
GEAR = None
EVENTS = None


def default_planters(objective):
    # S100–S106 and standalone maps share the same rod rules.
    return DEFAULT_PLANTERS if objective == SEAL or objective in SAGA else "both"


def add_planters_argument(parser, *, default=DEFAULT_PLANTERS):
    parser.add_argument("--planters", choices=PLANTER_MODES, default=default,
                        help="Enable rod planters in the Legions saga or standalone scenarios for neither side "
                             "(none, default), both sides, the Agent only or enemies only")


def scenario_config():
    if OBJECTIVE in CAMPAIGNS:
        return board.scenario_config()
    return EVENTS.spec if EVENTS else {}


def set_objective(name, events=None):
    """Select one mission per process, before compiling either backend."""
    if name not in OBJECTIVES and name not in BOSS_OBJECTIVES and name not in CAMPAIGNS:
        raise ValueError(f"Unknown march objective: {name}")
    global OBJECTIVE, SQUADS
    variant = name if name in BOSS_OBJECTIVES else "mizrael"
    if name not in CAMPAIGNS and (board.MAP != variant or board.EVENTS is not events):
        board.select_map(variant,events)
    if SQUADS is not board.SQUADS or OBJECTIVE != name or events is not None:
        SQUADS = board.SQUADS
        inputs.cache_clear()
        _static_buffers.cache_clear()
    OBJECTIVE = name


def configure_run(folder, *, days=None, min_wins=None):
    """Use the same victory condition for CPU proposals and GPU rollouts."""
    import json
    settings = json.loads((folder/"clock.json").read_text(encoding="utf-8"))
    book = settings.get("magic") or {}
    items = settings.get("equipment") or {}
    configure_mission(settings.get("objective", "clear"),
                      settings.get("days", 360) if days is None else days,
                      settings.get("limit"),
                      settings.get("min_wins", 0) if min_wins is None else min_wins,
                      settings.get("observations","standard"),settings.get("faction","legions"),
                      branch_entropy=settings.get("branch_entropy", 1.),
                      reward_scale=settings.get("reward_scale", 1.),
                      shaping=settings.get("shaping"), gate_stats=settings.get("gate_stats", False),
                      magic=bool(book), lord=settings.get("lord",book.get("lord", "warrior")),
                      hero=settings.get("hero","auto"),
                      banned=book.get("disabled", ()), terrain=settings.get("terrain",book.get("terrain", "mixed")),
                      equipment=bool(items),loot=items.get("layout"),
                      equipment_skills=items.get("require_skills",True), events=settings.get("scenario_events",{}),
                      wild_routes=settings.get("wild_routes",False),
                      wild_defense=settings.get("wild_defense",False),
                      wild_neutral_gap=settings.get("wild_neutral_gap",False), carry=settings.get("duke"),
                      planters=settings.get("planters", "both"))
    restore_navigation(settings)
    return settings


def restore_navigation(settings):
    if "patrol_preferences" in settings:
        set_patrol_preferences(settings["patrol_preferences"])
    if OBSERVATIONS=="planning":
        set_goal_contexts(settings["goal_contexts"])

SOURCE = "march.cu"
HEADERS = ("march_gear.cuh","march_land.cuh","march_party.cuh","march_skills.cuh","march_magic.cuh","march_battle.cuh","march_events.cuh")
DEFAULT_HEADERS = HEADERS
SALTY_HEADERS = ("march_gear.cuh","salty_land.cuh","march_party.cuh","march_skills.cuh",
                 "march_magic.cuh","march_battle.cuh","campaign_world.cuh","salty_world.cuh","salty_fort.cuh")
WILD_HEADERS = (*SALTY_HEADERS[:-2],"wild_world.cuh","wild_fort.cuh")
SEAL_HEADERS = ("march_gear.cuh","rod_land.cuh","seal_land.cuh",*SALTY_HEADERS[2:-2],
                "salty_fort.cuh","seal_ai.cuh","seal_baroness.cuh","seal_world.cuh")
SAGA_CORE = ("march_gear.cuh", "rod_land.cuh", "saga_land.cuh", *SALTY_HEADERS[2:6],
             "saga_world.cuh", "saga_events.cuh", "saga_battle.cuh", "saga_ai.cuh", "saga_orders.cuh")
SAGA_HEADERS = (*SAGA_CORE, "saga_checks.cuh")
SQUADS = board.SQUADS
# Paired horizon comparison against the same actor is in march_limits.py.
MAX_DAYS = 360
LIMIT = 9600
MAX_MAP_STEPS = MAX_BATTLE_STEPS = LIMIT
MIN_WINS = 0
OBSERVATIONS = "standard"
BRANCH_ENTROPY = 1.
REWARD_SCALE = 1.
# Experimental PPO profiles share the earlier encodings in this sequence.
# Only the standalone trainer opts into uniform initialization.
SUSTAIN_FACTIONS = ("empire", "elves", "mountain_clans")
ENLISTMENT_VIEWS = ("enlistment",)
FOCUSED_XP_VIEWS = ("focused_xp", *ENLISTMENT_VIEWS)
ATTRITION_XP_VIEWS = ("attrition_xp", *FOCUSED_XP_VIEWS)
ATTRITION_VIEWS = ("attrition", *ATTRITION_XP_VIEWS)
SECTOR_VIEWS = ("sectors", *ATTRITION_VIEWS)
FORMATION_VIEWS = ("formation", *SECTOR_VIEWS)
# Training coefficients live in named device buffers. A different reward
# schedule affects the signature but does not require recompiling CUDA.
FORMATION_DEFAULTS = dict(reserve_weight=1.8, experience_weight=.008,
                          departure_cost=.10, hire_entropy=40., protection_weight=7.,
                          development_weight=.75, survival_weight=1., dot_weight=1.)
SHAPING = {}
ASSAULT_DEFAULTS = dict(hire_kl=0.)
SECTOR_DEFAULTS = dict(patrol_entropy=8., training_cost=0., supply_weight=0.)
ATTRITION_DEFAULTS = dict(growth_weight=.45, early_armor_cost=16., endurance_weight=32.,
                          damage_weight=220., victory_weight=250., potion_entropy=12.)
ATTRITION_XP_DEFAULTS = dict(personal_xp_weight=.035, tempo_weight=2., late_win_weight=5.,
                             camp_weight=.012, enlist_entropy=6., double_armor_weight=55.)
FOCUSED_XP_DEFAULTS = dict(company_weight=16., reserve_armor_weight=16.)
ENLISTMENT_DEFAULTS = dict(early_hire_cost=180.)
FIELD_XP_VIEWS = ("field_xp", *FORMATION_VIEWS)
EXPERIENCE_VIEWS = ("experience", *FIELD_XP_VIEWS)
ENDURANCE_VIEWS = ("endurance", *EXPERIENCE_VIEWS)
HEALER_PACE_VIEWS = ("healer_pace",)
HEALER_GROWTH_VIEWS = ("healer_growth", *HEALER_PACE_VIEWS)
HEALER_SUPPLY_VIEWS = ("healer_supply", *HEALER_GROWTH_VIEWS)
PAIR_VIEWS = ("healer_pair", *HEALER_SUPPLY_VIEWS)
PAIR_DEFAULTS = dict(pair_weight=1.6, pair_arrival=45., pair_damage=32., pair_victory=96.,
                     hire_entropy=32.)
HEALER_SUPPLY_DEFAULTS = dict(supply_weight=7., protection_weight=14., experience_weight=.003,
                              potion_entropy=12., training_cost=0., survival_weight=1.)
HEALER_GROWTH_DEFAULTS = dict(level_weight=1., late_win_weight=5., recovery_weight=1.,
                              route_entropy=1., lesson_weight=0.)
HEALER_PACE_DEFAULTS = dict(field_weight=8., tempo_weight=2., patrol_entropy=6.)
RECOVERY_VIEWS = ("recovery", *PAIR_VIEWS, *ENDURANCE_VIEWS)
CALENDAR_VIEWS = ("calendar", *RECOVERY_VIEWS)
MIXED_VIEWS = ("mixed", *CALENDAR_VIEWS)
BALANCED_VIEWS = ("balanced", *MIXED_VIEWS)
SUSTAIN_VIEWS = ("sustain", *BALANCED_VIEWS)
TIERS_VIEWS = ("tiers", *SUSTAIN_VIEWS)
FOCUS_VIEWS = ("focus", *TIERS_VIEWS)
DEPTH_VIEWS = ("depth", *FOCUS_VIEWS)
PROVISION_VIEWS = ("provision", *DEPTH_VIEWS)
READY_VIEWS = ("readiness", *PROVISION_VIEWS)
STUDY_VIEWS = ("study", *READY_VIEWS)
MASTERY_VIEWS = ("mastery", *STUDY_VIEWS)
SIEGE_VIEWS = ("siege", *MASTERY_VIEWS)
LINEAGE_VIEWS = ("lineage", *SIEGE_VIEWS)
# The order also defines nesting of the optional CUDA blocks.
NATIVE_FEATURES = (
    ("LINEAGE_VIEW", LINEAGE_VIEWS), ("SIEGE_VIEW", SIEGE_VIEWS),
    ("MASTERY_VIEW", MASTERY_VIEWS), ("STUDY_VIEW", STUDY_VIEWS),
    ("READY_VIEW", READY_VIEWS), ("PROVISION_VIEW", PROVISION_VIEWS),
    ("DEPTH_VIEW", DEPTH_VIEWS), ("FOCUS_VIEW", FOCUS_VIEWS),
    ("TIERS_VIEW", TIERS_VIEWS), ("SUSTAIN_VIEW", SUSTAIN_VIEWS),
    ("BALANCED_VIEW", BALANCED_VIEWS), ("MIXED_VIEW", MIXED_VIEWS),
    ("CALENDAR_VIEW", CALENDAR_VIEWS),
    ("RECOVERY_VIEW", RECOVERY_VIEWS),
    ("HEALER_PAIR_VIEW", PAIR_VIEWS),
    ("HEALER_SUPPLY_VIEW", HEALER_SUPPLY_VIEWS),
    ("HEALER_GROWTH_VIEW", HEALER_GROWTH_VIEWS),
    ("HEALER_PACE_VIEW", HEALER_PACE_VIEWS),
    ("ENDURANCE_VIEW", ENDURANCE_VIEWS),
    ("EXPERIENCE_VIEW", EXPERIENCE_VIEWS),
    ("FIELD_XP_VIEW", FIELD_XP_VIEWS),
    ("FORMATION_VIEW", FORMATION_VIEWS),
    ("SECTOR_VIEW", SECTOR_VIEWS),
    ("ATTRITION_VIEW", ATTRITION_VIEWS),
    ("ATTRITION_XP_VIEW", ATTRITION_XP_VIEWS),
    ("FOCUSED_XP_VIEW", FOCUSED_XP_VIEWS),
    ("ENLISTMENT_VIEW", ENLISTMENT_VIEWS),
)
SUPPLY_VIEWS = ("supplies", "menus", "assault", "tempo", *LINEAGE_VIEWS)
SURVIVAL_VIEWS = ("survival", *SUPPLY_VIEWS)
BINARY_VIEWS = ("branches", *SURVIVAL_VIEWS)
RESERVE_VIEWS = ("reserve", *BINARY_VIEWS)
QUEST_VIEWS = ("quest", *RESERVE_VIEWS)
TIMED_VIEWS = ("horizon", *QUEST_VIEWS)
PPO_VIEWS = ("progress", *TIMED_VIEWS)
VIEWS = ("standard","economy","campaign","planning",*PPO_VIEWS)
ROUTED = ("campaign","planning")
CAMPAIGN_VIEWS = (*ROUTED, *PPO_VIEWS)
_patrol_ranks = None
_goal_contexts = None


def set_goal_contexts(values):
    """Policy inputs by victory count, then thresholds for study and purchases."""
    global _goal_contexts
    if values is None:
        _goal_contexts=None
        return
    v=np.asarray(values)
    count=len(SQUADS)
    if (v.shape!=(count+5,) or v.dtype.kind not in "ui" or np.any(v<0) or
            np.any(v[:count]>10) or np.any(v[count:]>65535)):
        raise ValueError("Invalid goal context table")
    _goal_contexts=np.ascontiguousarray(v,dtype=np.int32)


def set_patrol_preferences(values):
    """Freeze the navigation parameters for subsequent PPO and replay."""
    global _patrol_ranks
    _patrol_ranks = None if values is None else np.stack([
        board.destination_ranks(board.geography(stage)["distance"],values) for stage in board.stages()])


def policy_source(src, *, wild_guide=False, cuda_profile=False):
    """Omit unused observation code before hashing and compiling either backend.

    This keeps NVRTC and the CPU replay cache independent of work on an
    optional encoding. Strip the inner blocks first. Each block must have
    a matching, named end marker and may not nest another with the same name.
    """
    import re
    src = src.replace("// MARCH_EVENT_PROGRAM", EVENTS.program if EVENTS else "")
    for header in ("march_enemy_ai.cuh", "march_gear_battle.cuh", "salty_episode.cuh", "wild_episode.cuh",
                   "seal_episode.cuh","saga_episode.cuh","saga_trace.cuh","campaign_episode.cuh","campaign_play.cuh",
                   "wild_routes.cuh", "wild_route_loss.cuh", "wild_defense.cuh", "seal_routes.cuh", "saga_nav.cuh"):
        if f'#include "{header}"' not in src:
            continue
        src=src.replace(f'#include "{header}"', Path(__file__).with_name(header).read_text(encoding="utf-8"))
    def omit(source, name):
        def fallback(match):
            return match.group(1).partition(f"#else // {name}\n")[2]
        return re.sub(rf"(?ms)^#ifdef {name}\n(.*?)^#endif // {name}\n", fallback, source)
    if not cuda_profile:
        # Native replays hash the full generated program. Exclude inactive
        # FFI hooks before compiling and hashing, just like optional views.
        src = omit(src, "CUDA_PROFILE")
        src = re.sub(r"(?ms)^#ifndef CUDA_PROFILE\n(.*?)^#endif // CUDA_PROFILE\n", r"\1", src)
    if OBJECTIVE == "default-capital":
        src="#define SIMPLER_CAPITAL 1\n"+src
    else:
        src=omit(src,"SIMPLER_CAPITAL")
    if OBJECTIVE == TRADE:
        src="#define TRADE_TRAIN 1\n"+src
    else:
        src=omit(src,"TRADE_TRAIN")
    if OBJECTIVE == CHARMED:
        src="#define CHARMED_CHILD 1\n"+src
    else:
        src=omit(src,"CHARMED_CHILD")
    if OBJECTIVE in STANDALONE:
        src="#define SIMPLER_TIMES 1\n"+src
    else:
        src=omit(src,"SIMPLER_TIMES")
    if OBJECTIVE == SEAL or OBJECTIVE in SAGA:
        for side in ("agent", "ai"):
            name = f"NO_{side.upper()}_PLANTERS"
            if PLANTERS in ("both", side):
                src = omit(src, name)
            else:
                src = f"#define {name} 1\n" + src
    if OBJECTIVE not in SAGA:
        src=omit(src,"SAGA_GROWTH")
    if OBJECTIVE=="saga_5" and getattr(board,"TOWN_FINISH",False):
        src="#define TOWN_FINISH 1\n"+src
    else:
        src=omit(src,"TOWN_FINISH")
    if OBJECTIVE=="saga_5" and getattr(board,"TOWN_FOCUS",False):
        src="#define TOWN_FOCUS 1\n"+src
    else:
        src=omit(src,"TOWN_FOCUS")
    if OBJECTIVE=="saga_4" and getattr(board,"SALT_CLEARING",False):
        src="#define SALT_CLEARING 1\n"+src
    else:
        src=omit(src,"SALT_CLEARING")
    if OBJECTIVE=="saga_4" and getattr(board,"SALT_EXPLORATION",False):
        src="#define SALT_EXPLORATION 1\n"+src
    else:
        src=omit(src,"SALT_EXPLORATION")
    if not wild_guide:
        src = omit(src, "WILD_GUIDE")
    if not WILD_NEUTRAL_GAP:
        src = omit(src, "WILD_NEUTRAL_GAP")
    if not WILD_DEFENSE:
        src = omit(src, "WILD_DEFENSE")
    if not CONTEXT_ROUTES:
        src = omit(src, "WILD_ROUTES")
    if REWARD_SCALE == 1.:
        src = omit(src, "SCALE_REWARDS")
    if OBJECTIVE != "beast":
        src = omit(src, "BEAST_MAP")
    if OBSERVATIONS != "assault":
        src = omit(src, "ASSAULT_VIEW")
    if "hire_kl" not in SHAPING:
        src = omit(src, "HIRE_KL")
    if "gate_unlocked" not in EXTRA_COUNTERS:
        src = omit(src, "GATE_STATS")
    for name, profiles in reversed(NATIVE_FEATURES):
        if OBSERVATIONS not in profiles:
            src = omit(src, name)
    if OBSERVATIONS != "tempo":
        src = omit(src, "TEMPO_VIEW")
    if OBSERVATIONS not in SUPPLY_VIEWS:
        src = omit(src, "SUPPLY_VIEW")
    if OBSERVATIONS not in SURVIVAL_VIEWS:
        src = omit(src, "SURVIVAL_VIEW")
    if OBSERVATIONS not in BINARY_VIEWS:
        src = omit(src, "BINARY_VIEW")
    if OBSERVATIONS not in RESERVE_VIEWS:
        src = omit(src, "RESERVE_VIEW")
        src = omit(src, "STRATEGY_VIEW")
    if OBSERVATIONS not in QUEST_VIEWS:
        src = omit(src, "QUEST_VIEW")
    if OBSERVATIONS not in TIMED_VIEWS:
        src = omit(src, "HORIZON_VIEW")
    if OBSERVATIONS not in PPO_VIEWS:
        src = omit(src, "PROGRESS_VIEW")
    if OBSERVATIONS=="planning":
        return src
    src=re.sub(r"(?ms)^#ifdef PLANNING_VIEW\n.*?^#endif // PLANNING_VIEW\n","",src)
    if OBSERVATIONS in CAMPAIGN_VIEWS:
        return src
    return re.sub(r"(?ms)^#ifdef CAMPAIGN_VIEW\n.*?^#endif // CAMPAIGN_VIEW\n","",src)


def configure_mission(objective, days=360, limit=None, min_wins=0, observations="standard", faction=None,
                      *, branch_entropy=1., reward_scale=1., shaping=None, gate_stats=False,
                      magic=False, lord="warrior", hero="auto", banned=(), terrain="mixed", equipment=False, loot=None,
                      equipment_skills=True, events=None, wild_routes=True, wild_defense=True,
                      wild_neutral_gap=True, carry=None, planters=None):
    """Set one immutable set of mission parameters before building either backend."""
    global board, HEADERS, SOURCE, TRACE_WORDS, WILD_ROUTES, WILD_DEFENSE, CONTEXT_ROUTES
    global WILD_NEUTRAL_GAP, PLANTERS
    if planters is None:
        planters = default_planters(objective)
    if planters not in PLANTER_MODES:
        raise ValueError(f"Unknown rod planter mode: {planters}")
    if planters != "both" and objective != SEAL and objective not in SAGA:
        raise ValueError("Rod planter modes only apply to the Legions saga and standalone maps")
    PLANTERS = planters
    WILD_NEUTRAL_GAP = objective == WILD and wild_neutral_gap
    WILD_ROUTES = objective == WILD and wild_routes
    CONTEXT_ROUTES = WILD_ROUTES or objective == SEAL or (objective in SAGA and wild_routes)
    WILD_DEFENSE = WILD_ROUTES and wild_defense
    campaign = objective in CAMPAIGNS
    if campaign:
        if objective == TRADE:
            from trade_train import Board
            if carry is not None or planters != "none":
                raise ValueError("Trade Train uses a fresh Duke and has no rod planters or mines")
            scenario_board=Board(days)
            HEADERS,SOURCE,TRACE_WORDS=(*SAGA_CORE,"trade_checks.cuh"),"saga.cu",88
        elif objective == CHARMED:
            from charmed_child import Board
            if carry is not None:
                raise ValueError("The Charmed Child starts with its own Royal Guard")
            scenario_board=Board(days)
            HEADERS,SOURCE,TRACE_WORDS=(*SAGA_CORE,"charmed_checks.cuh"),"saga.cu",88
        elif objective in SIMPLER_TIMES:
            from simpler_times import Board
            if carry is not None:
                raise ValueError("Simpler Times starts with its own Duke")
            scenario_board=Board(objective,days)
            # The campaign's scenario probes use specific S101–S106 event IDs.
            HEADERS,SOURCE,TRACE_WORDS=(*SAGA_CORE,"simpler_checks.cuh"),"saga.cu",88
        elif objective in SAGA:
            from saga_map import Board
            scenario_board=Board(int(objective[-1]),days,carry)
            HEADERS,SOURCE,TRACE_WORDS=SAGA_HEADERS,"saga.cu",88
        elif objective == WILD:
            import wild_map as scenario_board
            HEADERS, SOURCE, TRACE_WORDS = WILD_HEADERS, "wild.cu", 54
        elif objective == SEAL:
            import seal_map as scenario_board
            HEADERS, SOURCE, TRACE_WORDS = SEAL_HEADERS, "seal.cu", 116
        else:
            import salty_map as scenario_board
            HEADERS, SOURCE, TRACE_WORDS = SALTY_HEADERS, "salty.cu", 38
        personal_wins = getattr(scenario_board, "PERSONAL_WINS", 0)
        fixed_hero = getattr(scenario_board, "HERO", "duke")
        if (faction not in (None,scenario_board.FACTION) or lord!="warrior" or hero not in (fixed_hero,"auto")
                or terrain!="mixed" or observations not in ("standard","menus") or loot is not None
                or banned or not equipment_skills or gate_stats or min_wins not in (0,personal_wins) or shaping):
            raise ValueError(f"{objective} uses {fixed_hero}, Warrior, {scenario_board.FACTION}, mixed terrain and fixed loot")
        if events and events != scenario_board.scenario_config():
            raise ValueError(f"{objective} uses the events from its campaign JSON")
        board = scenario_board
        min_wins = personal_wins
        observations, hero, magic, equipment = "menus", fixed_hero, True, True
        if limit is None:
            limit = board.SCENARIO["max_steps"]
        elif objective != WILD:
            limit = min(limit, board.SCENARIO["max_steps"])
    else:
        board, HEADERS, SOURCE, TRACE_WORDS = DEFAULT_BOARD, DEFAULT_HEADERS, "march.cu", 29
        if limit is None:
            limit = 9600
    if not (1 <= days <= 4095 and 32 <= limit <= 32768):
        raise ValueError("Days must be in [1,4095], decisions in [32,32768]")
    if not 0 <= min_wins < len(DEFAULT_BOARD._ORIGINAL_SQUADS) or (not campaign and objective not in BOSS_OBJECTIVES and min_wins):
        raise ValueError("A win threshold is only supported for boss missions (0..79)")
    global MAX_DAYS, LIMIT, MAX_MAP_STEPS, MAX_BATTLE_STEPS, MIN_WINS, OBSERVATIONS
    global STATES, PHASES, BANKS, BRANCH_ENTROPY, EXTRA_COUNTERS, REWARD_SCALE
    global SHAPING, MAGIC, GEAR, SKILLS, WARRIOR_REGEN, EVENTS
    defaults = FORMATION_DEFAULTS if observations in FORMATION_VIEWS else {}
    if observations == "assault":
        defaults = ASSAULT_DEFAULTS
    if observations in PAIR_VIEWS:
        defaults = PAIR_DEFAULTS
    if observations in HEALER_SUPPLY_VIEWS:
        defaults = {**defaults, **HEALER_SUPPLY_DEFAULTS}
    if observations in HEALER_GROWTH_VIEWS:
        defaults = {**defaults, **HEALER_GROWTH_DEFAULTS}
    if observations in HEALER_PACE_VIEWS:
        defaults = {**defaults, **HEALER_PACE_DEFAULTS}
    if observations in SECTOR_VIEWS:
        defaults = {**defaults, **SECTOR_DEFAULTS}
    if observations in ATTRITION_VIEWS:
        defaults = {**defaults, **ATTRITION_DEFAULTS}
    if observations in ATTRITION_XP_VIEWS:
        defaults = {**defaults, **ATTRITION_XP_DEFAULTS}
    if observations in FOCUSED_XP_VIEWS:
        defaults = {**defaults, **FOCUSED_XP_DEFAULTS}
    if observations in ENLISTMENT_VIEWS:
        defaults = {**defaults, **ENLISTMENT_DEFAULTS}
    if shaping and set(shaping) - defaults.keys():
        raise ValueError(f"Unknown coefficients for {observations}: {sorted(set(shaping) - defaults.keys())}")
    SHAPING = {**defaults, **(shaping or {})}
    if observations == "assault" and SHAPING["hire_kl"] == 0:
        del SHAPING["hire_kl"]
    if any(not (0 <= v <= 256) for v in SHAPING.values()):
        raise ValueError("PPO shaping coefficients must be finite values in [0,256]")
    if not 0.0001 <= reward_scale <= 1. or (observations not in PPO_VIEWS and reward_scale != 1.):
        raise ValueError("A reward scale in [0.0001, 1] requires a PPO profile")
    REWARD_SCALE = reward_scale
    if not 0 <= branch_entropy <= 100 or (observations not in BINARY_VIEWS and branch_entropy != 1.):
        raise ValueError("A branch entropy multiplier in [0,100] requires a separate branch decision")
    BRANCH_ENTROPY = branch_entropy
    if observations not in VIEWS or (observations!="standard" and objective not in BOSS_OBJECTIVES and not campaign):
        raise ValueError("Enhanced observations require a guardian mission")
    if faction is None:
        faction=board.FACTION
    if faction not in FACTIONS:
        raise ValueError(f"Unknown faction: {faction}")
    if observations in ATTRITION_VIEWS and faction != "mountain_clans":
        raise ValueError("The attrition profile uses Mountain Clans development lines")
    if observations in SUSTAIN_VIEWS:
        if faction not in SUSTAIN_FACTIONS:
            raise ValueError(f"{observations} requires one of {SUSTAIN_FACTIONS}")
    elif observations in LINEAGE_VIEWS and faction != "undead_hordes":
        raise ValueError(f"The {observations} profile is for the Undead Hordes")
    if not magic and banned:
        raise ValueError("Spell restrictions require magic")
    academy=board.ACADEMY if campaign else board.roster.academy(faction,lord,hero)
    base_rows = DURATION + (256 if observations in TIMED_VIEWS else 0)
    if loot is not None and not equipment:
        raise ValueError("Custom loot requires price-based hero equipment")
    script = None if campaign else event_rules.scenario(objective,events,board)
    gifts = script.gifts if script else ()
    if campaign:
        gear = gear_rules.Equipment.from_sources(board.SOURCES,base_rows)
        book = magic_rules.Book(faction,lord,banned,gear.end,terrain,shop_spells=board.SPELLS,
                                compact=objective==WILD or objective in SAGA,
                                level_cap=board.MAX_SPELL if objective==SEAL or objective in SAGA else None,
                                paraseus=objective in SAGA)
    else:
        gear = gear_rules.Equipment(loot,base_rows,require_skills=equipment_skills,gifts=gifts) if equipment else None
        book = magic_rules.Book(faction,lord,banned,gear.end if gear else base_rows,terrain) if magic else None
    EXTRA_COUNTERS = BASE_COUNTERS
    if campaign:
        EXTRA_COUNTERS += board.COUNTERS
    if objective in SAGA and CONTEXT_ROUTES:
        EXTRA_COUNTERS+=("nav_choices",)
    if WILD_ROUTES:
        EXTRA_COUNTERS += ("nav_choices","return_detours","return_blocked")
    if WILD_DEFENSE:
        EXTRA_COUNTERS += ("fort_choices","fort_alerts","fort_early_alerts",
                           *(f"approach_{d}" for d, _ in board.APPROACH))
    if WILD_NEUTRAL_GAP:
        EXTRA_COUNTERS += ("neutral_wins","neutral_wins_20","duke_wins_20","neutral_gaps",
                           "neutral_gap_episodes","neutral_penalty_days","neutral_penalty",
                           "longest_neutral_gap")
    if gear:
        EXTRA_COUNTERS += gear.counters
    if book:
        EXTRA_COUNTERS += (*magic_rules.COUNTERS, *(f"learned_{i}" for i in range(len(book.rows))),
                           *(f"cast_{i}" for i in range(len(book.rows))))
        if campaign:
            EXTRA_COUNTERS += tuple(f"event_learned_{i}" for i in range(len(book.rows)))
    if observations in SUSTAIN_VIEWS:
        EXTRA_COUNTERS += SUSTAIN_COUNTERS
    elif observations in LINEAGE_VIEWS:
        EXTRA_COUNTERS += HORDE_COUNTERS
    if observations in READY_VIEWS and observations not in SUSTAIN_VIEWS:
        EXTRA_COUNTERS += ("first_accuracy", "first_accurate_controllers", "first_armored_spectral",
                           "first_base_four", "first_base_five")
    if gate_stats or observations in HEALER_PACE_VIEWS:
        EXTRA_COUNTERS += ("field_wins_33", "field_wins_40", "field_wins_45", "gate_unlocked",
                           "gate_nights", "gate_early_contacts")
    if observations in ATTRITION_VIEWS:
        EXTRA_COUNTERS += ("field_growth", "early_armor", "first_stock_armor", "first_dot_level",
                           "first_dot_armor", "first_dot_iron", "first_dot_strength", "first_dot_hp",
                           "first_dot_turns", "first_dot_4", "first_dot_5", "first_dot_6",
                           "first_dot_7", "first_dot_8", "first_dot_9plus", "wins_dot", "wins_dot_armor")
    if observations in ENLISTMENT_VIEWS:
        EXTRA_COUNTERS += ("reinforcement_gap", "declined_offers", "second_hire", "wins_before_second",
                           "wins_with_second", "wins_before_second_success", "wins_single_recruit")
    if observations in FOCUSED_XP_VIEWS:
        EXTRA_COUNTERS += ("company_credit", "armor_reserve", "successful_entry_wins", "successful_entry_units",
                           "successful_entry_level", "successful_dot_damage", "successful_rounds",
                           "successful_dot_strength", "successful_fight_count", "entry_nights", "successful_entry_nights",
                           "successful_entry_focus_xp", "successful_entry_camp_xp",
                           *(f"successful_roster_{i}" for i in range(ROSTER_SIZE)))
    if observations in ATTRITION_XP_VIEWS:
        EXTRA_COUNTERS += ("personal_xp", "student_lessons", "field_time", "first_dot_both",
                           "first_dot_best", "first_dot_6plus", "first_dot_7plus", "first_dot_8plus",
                           "wins_dot_both", "wins_dot_6plus", "wins_dot_7plus", "wins_dot_8plus",
                           "dot_attacks", "dot_guards", "dot_active_guards", "max_guardian_hit_rounds",
                           "max_guardian_rounds")
    if observations in PAIR_VIEWS:
        EXTRA_COUNTERS += ("pair_development", "field_healer_pair", "first_healer_pair",
                           "first_safe_pair", "wins_healer_pair", "wins_safe_pair")
    if observations in HEALER_SUPPLY_VIEWS:
        EXTRA_COUNTERS += ("first_healer_hp", "first_healer_rank", "first_healer_iron",
                           "first_healer_damage_buff", "first_healer_ready", "first_healer_ready_pair",
                           "first_stock_armor", "field_healer_xp", "lesson_healer_xp")
    if observations in HEALER_PACE_VIEWS:
        EXTRA_COUNTERS += ("field_headroom", "field_wins_1", "nights_1", "nights_40", "nights_50", "nights_55",
                           "wins_two_healers", "wins_5_6", "wins_both_6plus")
    if observations in HEALER_GROWTH_VIEWS:
        EXTRA_COUNTERS += ("field_wins_50", "field_wins_55", "field_healer_growth", "field_pair_ready", "field_healer_6",
                           "first_level_4", "first_level_5", "first_level_6", "first_level_7plus",
                           "first_4_5", "first_5_5", "first_4_6", "first_5_6", "first_both_6plus",
                           "first_healer_xp_to_6", "wins_level_6", *MAX_COUNTERS)
    if (observations != OBSERVATIONS or academy is not board.ACADEMY or terrain!=board.TERRAIN
            or book or MAGIC or gear or GEAR):
        GEAR = gear
        MAGIC = book
        WARRIOR_REGEN = magic_rules.LORDS[lord]["regeneration"]
        if not campaign:
            board.select_faction(faction,lord,hero,terrain)
        OBSERVATIONS=observations
        PHASES = BASE_PHASES + ((DURATION,) if observations in TIMED_VIEWS else ())
        if observations in BINARY_VIEWS:
            PHASES += (BRANCH,)
        if observations in SURVIVAL_VIEWS:
            # Keep positioning, elixir targeting and combat healing separate.
            PHASES = tuple(sorted((*PHASES, SLOT+448*4, SLOT+448*8, SLOT+448*9)))
        if observations in ("menus", "assault") or observations in LINEAGE_VIEWS:
            # Split the goal head at the gate and give each
            # location independent policy and value outputs.
            PHASES = tuple(sorted((*PHASES, GOAL+512*8,
                                   *(FIELD+256*6*j for j in range(1,6)))))
        STATES = base_rows
        if campaign:
            # Siege, early expedition, pursuit from day 20 and key delivery.
            # The menus profile already splits GOAL at +4096.
            PHASES = tuple(sorted((*PHASES,GOAL+2048,GOAL+6144,
                                   LANDMARK+2048,LANDMARK+4096,LANDMARK+6144)))
        if objective==WILD:
            PHASES = tuple(sorted((*PHASES,3328,3584,4096,5120,LANDMARK+7168)))
        if objective==SEAL:
            PHASES = tuple(sorted((*PHASES,4096,4352,4608,4864,LANDMARK+6144+7*256)))
        if objective in SAGA:
            PHASES = tuple(sorted((*PHASES,2048,4096,4352,4608,4864,5120)))
        if observations in STUDY_VIEWS:
            # Learn late patrol selection separately from the opening,
            # and merchant trips with valuables separately from other visits.
            PHASES = tuple(sorted((*PHASES, GOAL+6*512, GOAL+7*512, LANDMARK+8*512)))
        if observations in FOCUS_VIEWS:
            PHASES = tuple(sorted((*PHASES, STALLED, STALLED+512)))
        if observations in SUSTAIN_VIEWS:
            PHASES = tuple(sorted((*PHASES, GUARD_TURN, GUARD_TURN+256)))
        if observations in SECTOR_VIEWS:
            # Separate home timing and the early, mid and late destination
            # contexts. A trip back for a hire should not dominate the next
            # patrol as a side effect of sharing logits across all goals.
            PHASES = tuple(sorted({*PHASES, MOVE+4096, LANDMARK+4*512, LANDMARK+12*512,
                                   *(GOAL+512*i for i in range(16))}))
        if observations in ATTRITION_XP_VIEWS:
            # Separate the first hire from the decision to keep recruiting.
            PHASES = tuple(sorted((*PHASES, *(FIELD+256*i for i in range(7,12)))))
        if gear:
            PHASES += gear.banks
            STATES = gear.end
        if book:
            PHASES += tuple(book.banks)
            STATES = book.end
        SKILLS = skill_rules.Menus(STATES)
        PHASES += SKILLS.banks
        STATES = SKILLS.end
        BANKS = len(PHASES)
        inputs.cache_clear()
        _static_buffers.cache_clear()
    set_objective(objective,script)
    EVENTS = script.compile(book,gear,element) if script else None
    if EVENTS:
        # collect() reduces the trailing peak counters by max, the rest by sum.
        first_peak = next((i for i,k in enumerate(EXTRA_COUNTERS) if k in MAX_COUNTERS), len(EXTRA_COUNTERS))
        EXTRA_COUNTERS = EXTRA_COUNTERS[:first_peak] + EVENTS.counters + EXTRA_COUNTERS[first_peak:]
    set_patrol_preferences(None)
    set_goal_contexts(None)
    MAX_DAYS = days
    LIMIT = MAX_MAP_STEPS = MAX_BATTLE_STEPS = limit
    MIN_WINS = min_wins

PATH_BYTES = 8  # Worst case for replay buffers, including conditional decisions.

def joint_capacity(limit):
    return limit if MAGIC else min(limit, skill_rules.LAST_LEVEL-1)


def reward_capacity(limit):
    # One 32-bit Duke reward per decision, independent of joint samples.
    return limit if OBJECTIVE in SAGA else 0

COMBAT_HEAD = 0
COMBAT_OUTPUTS = 9
# Each range is a finite set of observations of one decision. Unused rows
# still have a valid mask. No Cartesian product of phases or game states.
MOVE = 0
# Rows 0..2047 retain the original compass. Four additional blocks
# describe a detour, an enemy ahead and a critically depleted party.
GOAL = MOVE+256*24
LANDMARK = GOAL+512*16
FIELD = LANDMARK+512*16
SLOT = FIELD+256*36
HIRE = SLOT+64*7*11
TONIC = HIRE+64*13
# Five families, then five four-choice pages in eight contexts.
SHOP = TONIC+8*(32+5*16)
CIVIC = SHOP+1280
TOWN = CIVIC+256
TRAINER = TOWN+1024
BUILD = TRAINER+128
COPY = BUILD+128*4*10
# Five presence bits in native construction use 32 of 40 blocks. Reuse
# the last 1,024 rows for two 512-way masks without widening path tokens.
STALLED = BUILD+128*32
GUARD_TURN = BUILD+32*32
CAPITAL = COPY+256
NAV = CAPITAL+256
# Area attacks (flags 30 and 31) only use offset 65: target 1, hint 1.
# Fit six 64-row healing menus between them without growing the path format.
POST_HEAL = NAV+30*448+128
EQUIP = NAV+64*7*32
USE = EQUIP+512
SPECIAL = USE+3200
DURATION = SPECIAL+64*8
BRANCH = DURATION+192
SKILLS = skill_rules.Menus(DURATION)
STATES = SKILLS.end
BASE_PHASES = (MOVE,GOAL,LANDMARK,FIELD,SLOT,HIRE,TONIC,SHOP,CIVIC,TOWN,TRAINER,BUILD,COPY,CAPITAL,NAV,EQUIP,USE,SPECIAL)
PHASES = BASE_PHASES + SKILLS.banks
BANKS = len(PHASES)
assert all(a%64==0 for a in (*PHASES,STATES))
assert DURATION+256<=65536

EXTRA_COUNTERS = BASE_COUNTERS = (
    *skill_rules.COUNTERS,
    "upgrades","houses","spent","swaps","waits","retreat_orders","escaped","retreats","forced",
    "potion_50","potion_100","potion_200","potion_life","temple_heal","temple_revive",
    "temple_cost","bag0","bag1","artifact","bag3","bag4","bag5","bag6","bag7","bag8","artifact_hits","returns","hires","big_hires",
    *gear_rules.SALE_COUNTERS,
    "hire_0","hire_1","hire_2","hire_3","hire_4","hire_5","leadership_4","leadership_5","hero_levels",
    "deaths","armored_victories","armored_damage_blocked","large_victories","dragon_wins",
    "white_wins","blue_wins","black_wins","red_wins","dragon_encounters","goals","walks","field_orders",
    "decision_limit","loss_start","loss_middle","loss_heavy","loss_outer","loss_boss",
    "early","middle","heavy","outer","bosses","repeat_battles","full_formation",
    "fear_routes","fear_escapes","fear_stuns","fear_party","fear_party_exits",
    "ai_attacks","ai_guards","ai_copies",
    "alive_leader","battle_count","move_toward","xp","big_kills","big_hits",
    "first_recruit_win","revival_win","chest_win","artifact_win","boss_ready","sword_blocked",
    "hire_cost","potion_healed","temple_healed","first_promotion","paladins","fire_casters",
    "swapped_win","waited_win","retreated_win","paid_win","level_six_win",
    "illegal_service",*(f"left_{k}" for k in board.POTIONS),
    "temple_built","town0_upgrades","town1_upgrades","town_cost","town0_maxed","town1_maxed",
    *(f"upgrade_from_{i}" for i in range(1,5)),
    "guard0","guard1","city0","city1","city_hires","city_revives","city_heals",
    "master_wins","elite_wins","master_fights","elite_fights","loss_master","loss_elite","loss_city",
    "summons","large_summons","merchant_visits","purchases",*(f"buy_{k}" for k in board.WARES),
    "shop_cost",*(f"use_{k}" for k in board.POTIONS[4:]),"potion_wards",
    "ruin0","ruin1","ruin_income","merc_visits","equipped",
    "combat_50","combat_100","combat_200","combat_life","combat_hp","combat_user","combat_saves",
    "start_solo","master_xp","rank_mp","initial_recruits","initial_load","rankups","degraded","last_loss","damage_done","item_wins","merc_wins",
    *(f"built_{i}" for i in range(board.MAX_HOUSES)),
    "elite_ready","elite_ready_wins","buffed_fights","buffed_wins","elite_entry_count",
    "trainer_visits","lessons","training_xp","training_cost","hero_lessons",
    "empire_goals","mizrael_episodes","mizrael_fights","mizrael_wins","loss_mizrael",
    "mizrael_retreats","mizrael_first_wins","mizrael_first_level","mizrael_first_units",
    "mizrael_first_incubi","mizrael_first_armor","mizrael_first_armored_incubi",
    "mizrael_first_accuracy_incubi","mizrael_first_protected_pair","mizrael_first_damage",
    "mizrael_peak_damage","mizrael_rounds","mizrael_half","mizrael_last","other_clear",
    "end_incubi","end_knights","end_two_incubi","wins_two_incubi",
    "patriarch_revives","allied_summons","allied_damage_boosts","alchemist_turns",
    "healed_by_units","guardian_party_hp","guardian_party_levels",
    "guardian_skips","guardian_dot","guardian_hits","guardian_kills",
    *(f"walk_{kind}" for kind in board.terrain.KINDS),"walk_mp","walk_flying",
    "land_tiles","foreign_tiles","own_land_rests","foreign_land_rests","mine_gold","gold_overflow","final_gold",
    "mines_lost","mines_gained","territory_errors",
    *("foreign_"+kind for kind in land.RESOURCE_KINDS),
    *("owned_"+kind for kind in land.RESOURCE_KINDS),
    *("mana_"+kind for kind in land.MANA_KINDS),
)
HORDE_COUNTERS = (
    "first_ghosts", "first_shades", "first_spectral_warriors", "first_dark_lords",
    "first_armored_controllers", "first_pair_controllers", "first_pair_spectral",
    "wins_pair_controllers", "wins_pair_spectral", "wins_both_pairs",
)
ROSTER_SIZE = 32
# The GPU and segment totals must reduce these with max, not addition.
MAX_COUNTERS = ("max_healer_level", "max_first_healer_level", "max_guardian_hit_rounds", "max_guardian_rounds")
SUSTAIN_COUNTERS = (
    "first_accuracy", "first_group_healers", "first_safe_healers", "first_safe_units",
    "first_heal_power", "first_safe_heal_power", "first_damage_power",
    "first_regenerating", "first_iron_skin", "first_strength", "first_armor_base",
    "first_damage_over_time", "first_dot_power", "first_large", "first_rank_four",
    "first_rank_five", "first_warded_healers", "guardian_restored", "wins_regenerating",
    *(f"first_roster_{i}" for i in range(ROSTER_SIZE)),
)


def roster_ids():
    """Hero, native recruit/upgrade IDs and the goblin, ignoring numeric ranks."""
    ids = [board.ACADEMY.hero, *(i for i, line in enumerate(board.ACADEMY.line) if line),
           board.ACADEMY.offers[-1]]
    if len(ids) > ROSTER_SIZE or len(set(ids)) != len(ids):
        raise ValueError("Invalid first-encounter roster")
    return ids


def extra_metrics(a,n):
    if OBJECTIVE == WILD:
        return board.metrics(a,n,MAGIC,LIMIT)
    if PLANTERS != "both" and (OBJECTIVE == SEAL or OBJECTIVE in SAGA):
        # Rival AI factions can remove each other's rods without a Baroness.
        forbidden = ["rod_lost", "rod_replaced", "rods_removed", "removed_rods"]
        if PLANTERS != "agent":
            forbidden.extend(("baroness", "baroness_offers", "baroness_mp", "rod_count", "rods", "rod_income"))
        if PLANTERS != "ai":
            forbidden.extend(("clans_rods", "ai_rods", "ai_rod_hires", "ai_removed_rods"))
        unexpected = {key:a[key] for key in forbidden if a.get(key)}
        if unexpected:
            raise RuntimeError(f"Unexpected rod activity in {PLANTERS} mode: {unexpected}")
    if OBJECTIVE in CAMPAIGNS:
        return board.metrics(a,n,MAGIC)
    gate = {}
    combat_potions=sum(a["combat_"+k] for k in ("50","100","200","life"))
    combat_items=combat_potions+a.get("gear_orbs",0)+a.get("gear_talisman",0)
    item_revives=a.get("gear_raised",0)
    if "gate_unlocked" in a:
        unlocked = a["gate_unlocked"]
        if not (a["mizrael_episodes"] <= unlocked <= n and a["gate_early_contacts"] == 0
                and a["gate_nights"] <= unlocked*MAX_DAYS
                and 0 <= a["field_wins_45"] <= a["field_wins_40"] <= a["field_wins_33"] <= n):
            raise RuntimeError("Invalid gate progression or early guardian contact")
        gate = dict(gate_rate=unlocked/n, mean_nights_to_gate=a["gate_nights"]/unlocked if unlocked else None)
    learned = {s.key:a["learned_"+s.key] for s in skill_rules.SKILLS}
    if not (a["skill_picks"] == sum(learned.values())
            and a["skill_picks"]+a["skill_pending"] <= min(a["hero_levels"]-n, (skill_rules.LAST_LEVEL-1)*n)
            and learned["leadership"] == a["leadership_4"]+a["leadership_5"]
            and a["leadership_5"] <= a["leadership_4"] <= n
            and all(v<=n for key,v in learned.items() if key!="leadership")):
        raise RuntimeError("Hero skills, ranks and party capacity disagree")
    gate["skills"] = dict(picks=a["skill_picks"]/n, pending=a["skill_pending"]/n,
                          learned={k:v/n for k,v in learned.items()}, master_xp=a["master_xp"]/n,
                          critical_damage=a["skill_critical_damage"]/n, ward_blocks=a["skill_ward_blocks"]/n,
                          healing=a["skill_healing"]/n, revealed=a["skill_reveals"]/n,
                          thief_blocks=a["skill_thief_blocks"]/n)
    if MAGIC:
        gate["magic"] = MAGIC.metrics(a,n)
    if GEAR:
        gate["equipment"] = GEAR.metrics(a,n)
    gate["sales"] = gear_rules.sale_metrics(a,n,GEAR)
    if EVENTS:
        gate["events"] = EVENTS.metrics(a,n)
    if a["fear_escapes"]>a["fear_routes"] or a["fear_party_exits"]>a["fear_party"]:
        raise RuntimeError("Fear escapes exceed the number of affected units")
    gate["fear"]=dict(routes=a["fear_routes"]/n,escapes=a["fear_escapes"]/n,
                      protected_stuns=a["fear_stuns"]/n,party_routes=a["fear_party"]/n,
                      party_escapes=a["fear_party_exits"]/n)
    gate["enemy_ai"]=dict(attacks=a["ai_attacks"]/n,defends=a["ai_guards"]/n,copies=a["ai_copies"]/n)
    if "first_healer_pair" in a:
        if not (a["wins_safe_pair"] <= a["wins_healer_pair"] <= min(a["wins"], a["first_healer_pair"])
                and a["wins_safe_pair"] <= a["first_safe_pair"] <= a["first_healer_pair"] <= a["mizrael_episodes"]
                and 2*a["first_healer_pair"] <= a["first_group_healers"]
                and 2*a["first_safe_pair"] <= a["first_safe_healers"]
                and a["field_healer_pair"] <= n and a["pair_development"] <= 100*n):
            raise RuntimeError("Invalid group healer pair counts")
        gate.update(pair_progress=a["pair_development"]/n, field_pair_rate=a["field_healer_pair"]/n,
                    first_pair_rate=a["first_healer_pair"]/n, safe_pair_rate=a["first_safe_pair"]/n)
    if "first_healer_ready" in a:
        if not (a["first_safe_healers"] <= a["first_healer_ready"] <= a["first_group_healers"]
                and a["first_safe_pair"] <= a["first_healer_ready_pair"] <= a["first_healer_pair"]
                and a["field_healer_xp"] <= a["xp"] and a["lesson_healer_xp"] <= a["training_xp"]
                and max(a["first_healer_iron"], a["first_healer_damage_buff"]) <= a["first_group_healers"]):
            raise RuntimeError("Invalid group healer readiness, XP or potion counts")
        gate["ready_pair_rate"] = a["first_healer_ready_pair"]/n
    if "first_dot_level" in a:
        count = a["first_damage_over_time"]
        if not (sum(a["first_dot_"+k] for k in ("4","5","6","7","8","9plus")) == count
                and max(a["first_dot_armor"], a["first_dot_iron"], a["first_dot_strength"]) <= count
                and a["early_armor"] <= a["use_invulnerability"]
                and a["wins_dot_armor"] <= a["wins_dot"] <= a["wins"]):
            raise RuntimeError("Invalid attrition counters")
        gate["mean_frost_level"] = a["first_dot_level"]/max(1, count)
    if "first_dot_best" in a:
        if "company_credit" in a:
            if not (a["company_credit"] <= 4000*n and a["armor_reserve"] <= 120*n
                    and a["successful_entry_units"] == sum(a[f"successful_roster_{i}"] for i in range(ROSTER_SIZE))
                    and a["successful_entry_units"] <= a["mizrael_first_units"]
                    and a["successful_entry_wins"] <= a["mizrael_first_wins"]
                    and a["successful_dot_damage"] <= a["guardian_dot"]):
                raise RuntimeError("Invalid winning party or field reward counters")
        if not (a["wins_dot_8plus"] <= a["wins_dot_7plus"] <= a["wins_dot_6plus"] <= a["wins_dot"]
                and a["first_dot_8plus"] <= a["first_dot_7plus"] <= a["first_dot_6plus"] <= a["mizrael_episodes"]
                and a["first_dot_both"] <= min(a["first_dot_armor"],a["first_dot_iron"])
                and a["personal_xp"] <= a["xp"] and a["student_lessons"] <= a["training_xp"]):
            raise RuntimeError("Invalid combat XP or status counters")
        gate.update(max_damage=a["max_guardian_hit_rounds"] >> 8,
                    rounds_at_max=a["max_guardian_hit_rounds"] & 255,
                    longest_guardian_fight=a["max_guardian_rounds"])
    if "max_healer_level" in a:
        if not (0 <= a["field_wins_55"] <= a["field_wins_50"] <= n
                and a["max_healer_level"] >= a["max_first_healer_level"]
                and a["wins_level_6"] <= a["wins"] and a["field_pair_ready"] <= n
                and a["first_level_4"]+a["first_level_5"]+a["first_level_6"]+
                a["first_level_7plus"] <= a["first_group_healers"]):
            raise RuntimeError("Invalid group healer level counts")
        gate.update(wins_50_rate=a["field_wins_50"]/n, wins_55_rate=a["field_wins_55"]/n,
                    max_healer_level=a["max_healer_level"], max_first_healer_level=a["max_first_healer_level"],
                    max_damage=a["max_guardian_hit_rounds"] >> 8,
                    rounds_at_max=a["max_guardian_hit_rounds"] & 255,
                    longest_guardian_fight=a["max_guardian_rounds"],
                    healer_six_rate=a["field_healer_6"]/n, field_ready_rate=a["field_pair_ready"]/n)
    if "field_headroom" in a:
        if not (a["field_headroom"] <= 60*MIN_WINS*n
                and a["wins_5_6"]+a["wins_both_6plus"] <= a["wins_two_healers"] <= a["wins_healer_pair"]
                and a["wins_5_6"] <= a["first_5_6"] and a["wins_both_6plus"] <= a["first_both_6plus"]):
            raise RuntimeError("Invalid field progress or winning group healer counts")
        for wins in (1, 40, 50, 55):
            count, nights = a[f"field_wins_{wins}"], a[f"nights_{wins}"]
            if count > n or nights > count*MAX_DAYS:
                raise RuntimeError("Invalid time to field victory")
            gate[f"mean_nights_to_{wins}"] = nights/count if count else None
    if OBSERVATIONS in SUSTAIN_VIEWS:
        if not (sum(a[f"first_roster_{i}"] for i in range(ROSTER_SIZE)) == a["mizrael_first_units"]
                and a["first_safe_healers"] <= a["first_group_healers"] <= a["mizrael_first_units"]
                and a["wins_regenerating"] <= min(a["wins"], a["first_regenerating"])
                and a["first_regenerating"] <= a["mizrael_episodes"]):
            raise RuntimeError("Invalid sustain or first-encounter counters")
    elif OBSERVATIONS in LINEAGE_VIEWS:
        for field in ("pair_controllers", "pair_spectral"):
            if not (a["wins_both_pairs"] <= a["wins_"+field] <= min(a["wins"], a["first_"+field])
                    and a["first_"+field] <= a["mizrael_episodes"]):
                raise RuntimeError("Invalid first-contact totals")
    defeated_by_kind=("early","middle","heavy","outer","bosses","guard0","guard1",
                      "city0","city1","master_wins","elite_wins","mizrael_wins","ruin0","ruin1")
    losses=("loss_start","loss_middle","loss_heavy","loss_outer","loss_boss","loss_master",
            "loss_elite","loss_city","loss_mizrael")
    if a["illegal_service"]:
        raise RuntimeError("Paid healing without a temple")
    if a["start_solo"]!=n:
        raise RuntimeError("Solo leader missing at the capital before first management")
    if not (a["walks"]==sum(a["walk_"+k] for k in board.terrain.KINDS)
            and a["walks"]<=a["walk_mp"]<=12*a["walks"]
            and a["walk_flying"]<=int(board.ACADEMY.flying)*a["walks"]):
        raise RuntimeError("Inconsistent terrain or travel cost")
    purchases=[a["buy_"+k] for k in board.WARES]
    ordinary = a["wins"]-a.get("event_wins",0)
    required = ordinary if OBJECTIVE == "clear" and not EVENTS else 0
    if OBJECTIVE in BOSS_OBJECTIVES and ordinary != a["mizrael_wins"]:
        raise RuntimeError("Boss mission must finish exactly on defeating its target")
    if not (a["defeated"]==sum(a[k] for k in defeated_by_kind)+a.get("vacant0",0)+a.get("vacant1",0)
            and a["lost"]==sum(a[k] for k in losses)+a.get("event_losses",0)
            and all(required<=a[f"city{i}"]+a.get(f"vacant{i}",0)<=a[f"guard{i}"]<=n for i in range(2))
            and required<=a["master_wins"]<=min(n,a["master_fights"]+a.get("magic_master",0))
            and required<=a["elite_wins"]<=min(n,a["elite_fights"]+a.get("magic_elite",0))
            and required<=a["mizrael_wins"]<=a["mizrael_half"]<=a["mizrael_episodes"]<=min(n,a["mizrael_fights"])
            and required<=a["other_clear"]<=n
            and a["mizrael_last"]<=min(a["other_clear"],a["mizrael_episodes"])
            and a["loss_mizrael"]+a["mizrael_wins"]<=a["mizrael_episodes"]
            and a["mizrael_retreats"]+a["loss_mizrael"]+a["mizrael_wins"]<=a["mizrael_fights"]
            and MIN_WINS*a["mizrael_episodes"]<=a["mizrael_first_wins"]<=a["mizrael_episodes"]*(len(SQUADS)-1)
            and a["mizrael_first_damage"]<=a["mizrael_peak_damage"]<=board.UNITS[board.ID[board.GUARDIAN_KEY]].hp*a["mizrael_episodes"]
            and a["mizrael_wins"]*board.UNITS[board.ID[board.GUARDIAN_KEY]].hp<=a["mizrael_peak_damage"]
            and a["mizrael_first_armored_incubi"]<=min(a["mizrael_first_incubi"],a["mizrael_first_armor"])
            and a["wins_two_incubi"]<=min(a["wins"],a["end_two_incubi"])
            and a["elite_ready_wins"]<=min(a["elite_ready"],a["elite_wins"])
            and a["elite_ready"]<=a["elite_fights"] and a["elite_entry_count"]<=6*a["elite_fights"]
            and a["elite_wins"]-a["elite_ready_wins"]<=a["elite_fights"]-a["elite_ready"]+a.get("magic_elite",0)
            and a["large_summons"]<=a["summons"]
            and a["hires"]==sum(a[f"hire_{i}"] for i in range(6))
            and a["hires"]+a["big_hires"]<=3*n+a["leadership_4"]+a["leadership_5"]
            and a["bosses"]>=sum(a[k] for k in ("dragon_wins","blue_wins","white_wins","black_wins","red_wins"))
            and all(q<=n for q in gear_rules.pickups_by_chest(a))
            and a["spent"]+a["final_gold"]+a["gold_overflow"]==
                400*n+land.base_income(board.FACTION)[0]*a["nights"]+a["mine_gold"]+a["ruin_income"]+a["gear_sale"]+a.get("event_gold",0)
            and a["final_gold"]<=land.MAX_RESOURCE*n
            and a["mine_gold"]<=land.MINE_INCOME*a["nights"]
            and a["mine_gold"]%land.MINE_INCOME==0
            and a["own_land_rests"]+a["foreign_land_rests"]<=a["nights"]
            and a["territory_errors"]==0
            and len(board.CAPITAL)*n<=a["land_tiles"]
            and len(board.EMPIRE)*n<=a["foreign_tiles"]<=(board.N*n if board.EMPIRE else 0)
            and a["land_tiles"]+a["foreign_tiles"]<=board.N*n
            and all(a["owned_"+k]+a["foreign_"+k]<=n for k in land.RESOURCE_KINDS)
            and a["mines_gained"]-a["mines_lost"]==sum(a["owned_"+k] for k in land.RESOURCE_KINDS)
            and all(a["mana_"+k]<=land.MAX_RESOURCE*n for k in land.MANA_KINDS)
            and sum(purchases)==a["purchases"]
            and all(q<=n*s for q,s in zip(purchases,board.STOCK,strict=True))
            and sum(q*c for q,c in zip(purchases,board.COSTS,strict=True))==a["shop_cost"]+a.get("gear_discount",0)
            and a["shop_cost"]+a["temple_cost"]+a["hire_cost"]+a["training_cost"]<=a["spent"]
            and a["hero_lessons"]<=a["lessons"]<=a["training_xp"]
            and 4*a["training_xp"]<=a["training_cost"]<=7*a["training_xp"]
            and a["city_hires"]<=a["hires"] and a["city_revives"]<=a["temple_revive"]
            and a["deaths"]-a["temple_revive"]-a["potion_life"]-a["patriarch_revives"]-a.get("gear_raised",0)==n+a["hires"]-a["survivors"]
            and a["ruin_income"]==sum(a[f"ruin{i}"]*q[0] for i,q in enumerate(board.RELICS))
            and all(required<=a[f"ruin{i}"]<=n for i in range(2))
            and a["hire_5"]<=n and a["merc_wins"]<=a["hire_5"]
            and a["initial_load"]<=3*n and a["initial_recruits"]<=a["hires"]
            and a["houses"]==sum(a[f"built_{i}"] for i in range(len(board.BUILDINGS)))+a.get("tower_built",0)+a["temple_built"]
            and a["temple_built"]<=n and a["houses"]<=n+a["nights"]
            and a["town_cost"]==sum(a[f"upgrade_from_{i}"]*board.city_prices()[i] for i in range(1,5))
            and a["town0_upgrades"]+a["town1_upgrades"]==sum(a[f"upgrade_from_{i}"] for i in range(1,5))
            and all(a[f"town{i}_upgrades"]<=a[f"city{i}"]*(5-c.level) for i,c in enumerate(board.CITIES))
            and a["town0_maxed"]+a["town1_maxed"]==a["upgrade_from_4"]
            and all(a[f"town{i}_maxed"]*(5-c.level)<=a[f"town{i}_upgrades"] for i,c in enumerate(board.CITIES))
            and all(a[f"built_{i}"]==0 for i in range(len(board.BUILDINGS),board.MAX_HOUSES))
            and all(a[f"built_{i}"]<=n for i in range(len(board.BUILDINGS)))
            and a["spent"]==a["shop_cost"]+a["temple_cost"]+a["hire_cost"]+a["training_cost"]+
                sum(a[f"built_{i}"]*b["gold"] for i,b in enumerate(board.BUILDINGS))+
                a["temple_built"]*board.ACADEMY.temple+a["town_cost"]+
                (a["tower_built"]*MAGIC.tower["gold"] if MAGIC else 0)
            and a["hire_cost"]==sum(a[f"hire_{i}"]*v for i,v in enumerate(board.PRICES))
            and a["combat_user"]<=n and a["item_wins"]<=a["combat_user"]
            and a["combat_user"]<=combat_items and combat_potions<=a["equipped"]
            and a["equipped"]+a.get("gear_reserved",0)<=n+a["nights"]
            and all(a["combat_"+k]<=a["potion_"+k] for k in ("50","100","200","life"))
            and a["map"]+a["battle"]<=LIMIT*n):
        raise RuntimeError(f"Inconsistent frontier totals: {a}")
    consumed=("potion_50","potion_100","potion_200","potion_life",
              *("use_"+k for k in board.POTIONS[4:]))
    for i,k in enumerate(consumed):
        found=sum(a[f"bag{j}"]*loot[i] for j,loot in enumerate(board.LOOT) if j!=2)
        found+=sum(a[f"ruin{j}"] for j,(_,idx) in enumerate(board.RELICS) if idx==i)
        bought=a.get("buy_"+board.POTIONS[i],0)
        received = a.get("event_gain_"+board.POTIONS[i],0)
        removed = a.get("event_spent_"+board.POTIONS[i],0)
        if a[k]+a["left_"+board.POTIONS[i]]+removed!=n*board.INITIAL[i]+found+bought+received:
            raise RuntimeError(f"Inventory accounting mismatch for {board.POTIONS[i]}")
    reached=max(1,a["mizrael_episodes"])
    territory = dict(tiles=a["land_tiles"]/n, own_land_rests=a["own_land_rests"]/n,
                     mine_gold=a["mine_gold"]/n, overflow=a["gold_overflow"]/n, gold=a["final_gold"]/n,
                     foreign_tiles=a["foreign_tiles"]/n, foreign_land_rests=a["foreign_land_rests"]/n,
                     mines_lost=a["mines_lost"]/n, mines_gained=a["mines_gained"]/n,
                     owned={k:a["owned_"+k]/n for k in land.RESOURCE_KINDS},
                     foreign={k:a["foreign_"+k]/n for k in land.RESOURCE_KINDS},
                     mana={k:a["mana_"+k]/n for k in land.MANA_KINDS})
    gate["travel"]=dict(tiles={k:a["walk_"+k]/n for k in board.terrain.KINDS},
                        flight=a["walk_flying"]/n,spent=a["walk_mp"]/n,level_gain=a["rank_mp"]/n)
    gate["settlements"]=dict(temple_rate=a["temple_built"]/n,
                             upgrades=[a[f"town{i}_upgrades"]/n for i in range(2)],
                             maxed_per_capture=[a[f"town{i}_maxed"]/max(1,a[f"city{i}"]) for i in range(2)],
                             upgrade_gold=a["town_cost"]/n,heal=a["temple_heal"]/n,
                             revive=a["temple_revive"]/n)
    return dict(**gate,territory=territory,ruins=(a["ruin0"]+a["ruin1"])/n,mercenary=a["hire_5"]/n,
                combat_potions=combat_potions/n,combat_item_uses=combat_items/n,
                combat_revives=(a["combat_life"]+item_revives)/n,combat_users=a["combat_user"]/n,
                starting_load=a["initial_load"]/n,rankups=a["rankups"]/n,
                beat_mizrael=a["mizrael_wins"]/n,reached_mizrael=a["mizrael_episodes"]/n,
                cleared_others=a["other_clear"]/n,mizrael_damage=a["mizrael_peak_damage"]/reached,
                mizrael_entry=a["mizrael_first_wins"]/reached,mizrael_armor=a["mizrael_first_armor"]/reached,
                mizrael_incubi=a["mizrael_first_incubi"]/reached,
                mizrael_protected_pair=a["mizrael_first_protected_pair"]/reached,
                lessons=a["lessons"]/n,training_xp=a["training_xp"]/n,cities=(a["city0"]+a["city1"])/n,merchant_purchases=a["purchases"]/n,
                beat_master=a["master_wins"]/n,beat_elite=a["elite_wins"]/n,
                invulnerability_used=a["use_invulnerability"]/n,houses=a["houses"]/n,upgrades=a["upgrades"]/n,beat_dragon=a["dragon_wins"]/n,
                beat_black=a["black_wins"]/n,level=a["hero_levels"]/n,
                hires=a["hires"]/n,revivals=(a["potion_life"]+a["temple_revive"]+a["patriarch_revives"]+item_revives)/n,
                artifact=a["artifact"]/n,waits=a["waits"]/n,swaps=a["swaps"]/n,
                retreats=a["retreats"]/n,decision_limit=a["decision_limit"]/n)


@lru_cache(maxsize=1)
def inputs():
    # Each phase uses its own MLP. A constant input and 24 context features per row.
    x=np.zeros((STATES,32),np.float32)
    allowed=np.zeros(STATES,np.uint16)
    def rows(start,end,phase):
        x[start:end,phase]=2.
        return x[start:end],np.arange(end-start),allowed[start:end]
    def bits(f,start,value,width):
        f[:,start:start+width]=(value[:,None]>>np.arange(width))&1

    f,q,m=rows(MOVE,GOAL,0)
    m[:]=(q&255)|256
    bits(f,8,m,8)
    f[:,8:16]*=.25
    severity=(q>>8)&3
    f[q,16+severity]=1.
    contact=(q>>10)&1
    f[:,20]=contact
    f[:,21]=1-contact
    detour=q>=2048
    weak=q>=4096
    f[:,22]=detour
    f[:,23]=weak
    f[:,28]=weak & (contact==1)
    f[:,29]=detour & ~weak & (contact==1)
    f[:,30]=weak & (contact==0)
    f[:,31]=detour & ~weak & (contact==0)
    f[:,24]=severity/3.
    f[:,25]=1.-f[:,24]
    f[:,26]=(severity>0)&(contact==1)
    f[:,27]=(severity==0)
    if OBSERVATIONS!="standard":
        # At our own gate the primary compass direction is legal. The low
        # seven bits hold the other directions, the next four encode gold.
        # The capital observation is used while the leader is below level III.
        home=q>=4096
        m[home]=257+2*(q[home]&127)
        f[home,8:]=0
        bits(f,8,m,8)
        f[:,8:16]*=.25
        f[home,23]=1.
        cash=(q[home]-4096)//128
        f[home,28]=cash/15.
        f[home,30]=1.-cash/15.
        if OBSERVATIONS in PPO_VIEWS:
            # A separate time signal makes it possible to distinguish waiting
            # in an empty treasury from waiting indefinitely at the day limit.
            f[home, 16:] = 0
            f[home, 16 + cash] = 1.5
            f[home, 7] = (cash % 8) / 3.
            f[home, 6] = cash >= 8
        if OBSERVATIONS in QUEST_VIEWS:
            # Relative controls for the selected destination. A tile remains
            # one PPO decision. At a blocked gate keep every legal sidestep.
            straight = (m & 1) != 0
            m[straight] &= np.where((detour & ~home)[straight], 259, 257).astype(m.dtype)
            f[home, 5] = 2.
    for start,end,phase in ((GOAL,LANDMARK,1),(LANDMARK,FIELD,2)):
        f,q,m=rows(start,end,phase)
        m[:]=np.maximum(q&511,1)
        bits(f,8,m,9)
        bits(f,17,q>>9,4)
        f[:,21]=1-((q>>9)&1)
        if OBSERVATIONS in CAMPAIGN_VIEWS and phase==1:
            # One recovery context, four opening contexts, eleven progress
            # bands. The final band is the reference (all zeros).
            f[:,17:]=0
            ctx=q>>9
            idx=ctx<15
            f[q[idx],17+ctx[idx]]=1
            if OBSERVATIONS in PPO_VIEWS:
                f[:, 1] = .5
                f[:, 8:17] *= .25
                f[:, 17:] *= 2.
                f[:, 2] = ctx >= 10
                f[:, 3] = np.maximum(0, ctx - 5) / 5.
            if OBSERVATIONS in QUEST_VIEWS:
                # The opening of the gate is observable even when the party
                # needs a revival or the treasury permits a purchase.
                f[:, 1:8] = 0
                f[:, 1] = .25
                f[:, 2] = (ctx >= 8) * 2.
                f[:, 3] = (ctx < 8) * .75
                f[:, 16:] = 0
                f[q, 16 + ctx] = 2.
                f[:, 4] = (m & 256) != 0
                f[:, 4] *= .25
    f,q,m=rows(FIELD,SLOT,3)
    m[:]=1+2*(q&255)
    bits(f,8,m>>1,8)
    flags=q>>8
    f[q,16+flags%3]=1  # health bands
    f[:,19]=(flags//3)%2
    f[q,20+flags//6]=1 # field, settlement, shop, trainer, special encounter
    f[:,26]=(m&14)!=0
    f[:,27]=(m&16)!=0
    if OBSERVATIONS in CAMPAIGN_VIEWS:
        service=(flags//6)==1
        f[service,16:20]=0
        # The last category covers returning to town with no legal hire.
        for j in range(4):
            f[service,28+j]=(flags[service]%6)>j
    if OBSERVATIONS in RESERVE_VIEWS:
        f[:,3] = .5
        f[:,20:26] *= 3.
    f,q,m=rows(SLOT,HIRE,4)
    m[:]=np.maximum(q&63,1)
    bits(f,8,m,6)
    f[q,14+(q//64)%7]=1
    f[q,21+q//448]=1
    f,q,m=rows(HIRE,TONIC,5)
    m[:]=np.maximum(q&63,1)
    bits(f,8,m,6)
    c=q>>6
    f[:,14]=(c==12)
    f[q,15+c%6]=1
    f[:,21]=c>=6
    f[:,22]=c<6
    if OBSERVATIONS in ENDURANCE_VIEWS or OBSERVATIONS in PAIR_VIEWS:
        # 1+2+3+3+3 possible (occupied capacity, support count)
        # contexts and one separate context for paid treatment.
        f[:,14:]=0
        f[q,14+c]=2.
        if OBSERVATIONS in ENLISTMENT_VIEWS:
            # Action 6 leaves the hiring screen. Keep the two paid treatment
            # choices in context 12 and every original recruit mask intact.
            m[c < 12] |= 64
    # Each row exposes only legal options. Singleton family/item choices
    # are resolved without recording a redundant action in the trajectory.
    def potion_menu(start,end,phase,items,width,contexts):
        x[start:end,phase]=1.
        allowed[start:end]=1
        groups=len(items)//width
        pos=start
        for group in range(-1,groups):
            n=groups if group<0 else width
            length=contexts<<n
            f,q,m=rows(pos,pos+length,phase)
            m[:]=np.maximum(q&((1<<n)-1),1)
            bits(f,8,q,n)
            bits(f,14,q>>n,contexts.bit_length()-1)
            f[:,18+group+1]=1.
            if group>=0:
                for j,k in enumerate(items[group*width:(group+1)*width]):
                    item=board.POTION_BY_KEY[k]
                    f[:,24+j]=f[:,8+j]*(item["price"]/800.)
            pos+=length
        assert pos<=end
    potion_menu(TONIC,SHOP,6,board.TONICS,4,8)
    potion_menu(SHOP,CIVIC,7,board.WARES,6,4)
    f,q,m=rows(CIVIC,TOWN,1)
    m[:]=1+2*(q&3)
    bits(f,8,q,8)
    f[q,16+((q>>2)&3)]=1
    f,q,m=rows(TOWN,TRAINER,2)
    m[:]=3
    bits(f,8,q,10)
    level=1+((q>>1)&3)
    f[q,18+level]=1
    f[:,23]=np.asarray(board.city_prices())[level]/750.
    f[:,24]=np.asarray(land.CITY_GROWTH)[level+1]/25.
    f[:,25]=((q>>3)&7)/7.
    f,q,m=rows(TRAINER,BUILD,0)
    m[:]=np.maximum(q&63,1)
    bits(f,8,m,6)
    f[:,14]=q>>6
    f,q,m=rows(BUILD,COPY,0)
    m[:]=1+2*(q&127)
    bits(f,8,m>>1,7)
    f[q,15+((q>>7)&3)]=1
    f[q,19+q//512]=1
    if OBSERVATIONS in RESERVE_VIEWS and board.FACTION == "legions":
        # Two line-presence bits plus the most recent spellcaster building.
        # Legal choices alone cannot distinguish the two successive forks.
        f[:, 0] = .5
        f[:, 15:19] *= 1.5
        f[:, 19:29] *= 2.
        bits(f, 29, (q >> 7) & 3, 2)
    elif OBSERVATIONS in PPO_VIEWS and board.FACTION == "legions":
        f[:, 15:] = 0
        bits(f, 15, q >> 7, 5)
        f[:,20:25] = 1 - f[:,15:20]
    if OBSERVATIONS in LINEAGE_VIEWS:
        # Five bits encode the lines with recruits, independent of the order
        # of purchases. A separate binary head handles mutually exclusive paths.
        f[:, 0] = .5
        f[:, 15:] = 0
        bits(f, 15, q >> 7, 5)
        f[:, 20:25] = 1 - f[:, 15:20]
        f[:, 25:30] = f[:, 15:20] * f[:, 8:13]
        if OBSERVATIONS in SUSTAIN_VIEWS:
            # Only five native building lines. Repack the 32 legal masks
            # per context to make room for an independent guardian turn.
            src = BUILD+128*np.repeat(np.arange(32),32)+np.tile(np.arange(32),32)
            x[BUILD:GUARD_TURN] = x[src]
            allowed[BUILD:GUARD_TURN] = allowed[src]
            turn = np.arange(512)
            sl = slice(GUARD_TURN, GUARD_TURN+len(turn))
            allowed[sl] = (turn & 63) | 64 | 256 | (128*(1-((turn >> 6) & 1)))
            x[sl] = 0.
            x[sl, 0] = 1.
            bits(x[sl], 1, turn, 9)
            x[sl, 10] = (turn & 63) != 0
        if OBSERVATIONS in FOCUS_VIEWS:
            for j in range(2):
                dst = slice(STALLED+512*j, STALLED+512*(j+1))
                src = GOAL+512*(4+8*j)
                x[dst] = x[src:src+512]
                allowed[dst] = allowed[src:src+512]
    elif board.FACTION!="legions":
        # Five construction lines and a choice between two affordable
        # successors after selecting a branching line.
        m[(q&127)==96]=192
    f,q,m=rows(COPY,CAPITAL,1)
    # Six allies, enemy submenu, skip. Enemy list uses the second half.
    m[:]=np.where(q<128,(q&127)|128,np.maximum(1,q&63))
    bits(f,8,m,8)
    f[:,16]=q>=128
    # Destination 7 opens this menu only when both capitals are reachable.
    # In the guardian mission the last two flags describe experienced allies,
    # otherwise they encode two clearance milestones.
    f,q,m=rows(CAPITAL,NAV,3)
    m[:]=3
    bits(f,8,q,8)
    f[:,16:24]=1-f[:,8:16]
    f,q,m=rows(NAV,EQUIP,2)
    # Six distinct enemies, defend, wait once, withdraw. AOE uses one attack.
    flags=q//448
    m[:]=(q&63)|64|256|(128*(1-(flags&1)))
    bits(f,8,m,6)
    f[q,14+((q>>6)%7)]=1.  # lethal target or top priority, 0 if unreachable
    bits(f,21,flags,5)
    f[:,27]=(m&63)!=0
    f[:,28]=(m&63)==0
    f[:,29]=1-f[:,25]
    f[:,30]=1-f[:,21]
    f[:,31]=1.
    # One native healer action after victory. The six target bits include
    # the healer, so the lowest-HP hint always names a real party slot.
    f,q,m=rows(POST_HEAL,POST_HEAL+6*64,2)
    m[:]=(q&63)|128  # target or skip, never defend/retreat
    f[:,8:]=0.
    bits(f,8,q,6)
    f[q,15+q//64]=1.
    f[:,26]=1.  # post-victory phase
    # Equip one of four kinds. Zero always defers without consuming a dose.
    f,q,m=rows(EQUIP,USE,5)
    m[:]=1+2*(q&15)
    bits(f,8,q,4)
    bits(f,12,q>>4,5)
    # Choose the normal tactical menu, left hand or right hand.
    f,q,m=rows(USE,SPECIAL,6)
    m[:]=1+2*(q&3)
    left,right=(q//4)%5,(q//20)%5
    f[q,8+left]=1
    f[q,13+right]=1
    bits(f,18,q,2)
    bits(f,20,q//100,5)
    f[:,25]=((q&1)>0)&(left==4)
    f[:,26]=((q&2)>0)&(right==4)
    f[:,27]=((q&1)>0)&(left<4)
    f[:,28]=((q&2)>0)&(right<4)
    f,q,m=rows(SPECIAL,DURATION,7)
    m[:]=np.maximum(q&63,1)
    bits(f,8,q,6)
    bits(f,14,q>>6,3)
    base_rows = GEAR.start if GEAR else MAGIC.study if MAGIC else SKILLS.root
    if OBSERVATIONS in TIMED_VIEWS:
        f,q,m=rows(DURATION,BRANCH if OBSERVATIONS in BINARY_VIEWS else base_rows,0)
        m[:]=511
        days=q&15
        gold=q>>4
        f[:,1]=days/7.5-1
        f[:,2]=gold/7.5-1
        f[q,3+days]=1.
        f[q,19+np.minimum(gold,12)]=1.
    if OBSERVATIONS in BINARY_VIEWS:
        # A separate, symmetric decision for each fork. No initial preference
        # for either building. Only the identity of the parent is visible.
        f,q,m=rows(BRANCH,base_rows,0)
        m[:] = 3
        f[:,0] = 0.
        f[q,q % 32] = 2.
    if GEAR:
        GEAR.inputs(x,allowed)
    if MAGIC:
        MAGIC.inputs(x,allowed)
    SKILLS.inputs(x,allowed)
    if OBJECTIVE in CAMPAIGNS:
        board.inputs(x,allowed,GOAL,LANDMARK)
    return x,allowed

def features():
    return inputs()[0]

def route_banks():
    rows=[0,3328,3584,*(GOAL+2048*j for j in range(4)),LANDMARK+6144+5*256+64]
    if OBJECTIVE==SEAL:
        rows=[0,4352,4608,4864,*(GOAL+2048*j for j in range(4))]
    if OBJECTIVE in SAGA:
        rows=[0,2048,*(GOAL+2048*j for j in range(4)),LANDMARK+2048,LANDMARK+4096]
        if getattr(board,"TOWN_FINISH",False):
            rows.append(LANDMARK+6144)
    ids=np.unique(np.searchsorted(PHASES,rows,side="right")-1)
    if ids[-1]>=16:
        raise ValueError("Route heads exceed the CUDA gradient workspace")
    return ids

def init_route_weights(flat):
    """Reserve otherwise unused W2 columns. Old action logits and values stay intact."""
    layer=flat.reshape(BANKS,-1)[:,1024:].reshape(BANKS,32,16)
    layer[route_banks(),:20,12:16]=0.

def defense_banks():
    rows=[5120, LANDMARK+2048, LANDMARK+4096]
    ids=np.unique(np.searchsorted(PHASES,rows,side="right")-1)
    if ids[-1]>=16 or np.intersect1d(ids,route_banks()).size:
        raise ValueError("Invalid S143 defense context layout")
    return ids

def init_defense_weights(flat):
    layer=flat.reshape(BANKS,-1)[:,1024:].reshape(BANKS,32,16)
    layer[defense_banks(),:28,12:16]=0.

def action_mask():
    return (inputs()[1][:,None]&(1<<np.arange(9)))!=0

SOURCES = ("weapon","fire","death","earth","mind","air","water","life")

def long_disables(row):
    """Bit 0 for the main attack, bit 1 for the secondary (GAttacks)."""
    data = row.get("game_data") or {}
    mask = 0
    for bit, field in enumerate(("primary_attack", "secondary_attack")):
        attack = data.get(field) or {}
        if (int(attack.get("CLASS") or 0) in (3, 9)
                and (attack.get("INFINITE") or "").upper() in ("Y", "T")):
            mask |= 1 << bit
    return mask

def element(name):
    return 1<<SOURCES.index(name) if name in SOURCES else 0
def unit_arrays():
    out={}
    def table(name,values):
        values=list(values)
        if min(values)<0 or max(values)>=65536:
            raise ValueError(f"{name} outside unsigned range")
        out[name]=np.asarray(values,np.uint8 if max(values)<256 else np.uint16)
    u=board.UNITS
    meta=[board._data.get(v.key,{}) for v in u]
    table("unit_subrace",(int((row.get("game_data") or {}).get("SUBRACE") or 5) for row in meta))
    table("unit_long_disable",map(long_disables,meta))
    table("unit_damage_limit",(hit_limit(v.number) for v in u))
    # Keep target valuation independent of the action encoding used by PPO.
    out["unit_ai"]=np.asarray([enemy_rules.form(row,v.size,row.get("unit_type")=="Profit" and
                               row.get("name") in ("Аббатиса","Прорицательница","Matriarch","Prophetess"))
                               for row,v in zip(meta,u,strict=True)],np.int32)
    out["unit_class_immune"]=np.asarray([sum(1<<int(c) for c in row.get("attack_class_immunities",()))
                                        for row in meta],np.uint32)
    table("unit_copy_forbidden",((row.get("game_data") or {}).get("UNIT_CAT")=="8"
          or row.get("name") in ("Драллиаан","Лаклаан","Drulliaan","Laclaan") for row in meta))
    for field in ("hp","threshold","damage","accuracy","armor","size","role","level","initiative",
                  "exp","heal","revive","regen","base","number","secondary","chance"):
        table("unit_"+field,(getattr(v,field) for v in u))
    for name,key in (("primary","attack_class"),("second","secondary_attack_class"),
                     ("twice","double_attack"),("reach","attack_reach")):
        table("unit_"+name,(v.get(key,0) for v in meta))
    for name,key in (("source","attack_type"),("source2","secondary_attack_type")):
        table("unit_"+name,(element(v.get(key,"")) for v in meta))
    for name,key in (("ward","protections"),("immune","immunities")):
        table("unit_"+name,(sum(element(k) for k in v.get(key,())) for v in meta))
    for idx,wards in getattr(board,"WARD_OVERRIDES",{}).items():
        out["unit_ward"][idx]=sum(element(k) for k in wards)
    table("unit_antitoxin",(12 in v.get("attack_class_immunities",()) or "poison" in v.get("immunities",()) for v in meta))
    if GEAR:
        table("unit_neutral",(v.get("faction")=="neutral" for v in meta))
    table("unit_lower",board.LOWER)
    table("unit_shatterproof",(25 in v.get("attack_class_immunities",()) for v in meta))
    table("training_price",board.TRAINING_PRICES)
    table("next_rank",board.NEXT_RANK)
    for j in range(2):
        pairs=[list(board.TRANSITIONS.get(i,()))+[(0,0)]*2 for i in range(len(u))]
        table("next_build"+str(j),(row[j][0].bit_length() for row in pairs))
        out["next_type"+str(j)]=np.asarray([row[j][1] for row in pairs],np.uint16)
    a=board.ACADEMY
    if OBSERVATIONS in SUSTAIN_VIEWS:
        indices = {k: i for i, k in enumerate(roster_ids())}
        table("roster_slot", (indices.get(v.base, ROSTER_SIZE-1) for v in u))
    # Fixed dimensions let all five armies share one compiled simulator.
    out["army"]=np.array([a.hero,u[a.hero].hp,a.movement,a.capacity,a.hire_gate,
                          FACTIONS.index(board.FACTION),a.slot,a.flying],np.int32)
    for name,values in (("offer",a.offers),("price",a.prices),("unit_line",a.line),
                        ("branch_links",a.options),("fork_code",a.fork_codes)):
        out[name]=np.asarray(values,np.int32).ravel()
    for name,values in (("construction_cost",[v["gold"] for v in a.buildings]),
                        ("requires_bits",a.requires),("conflicts",a.blocks)):
        out[name]=np.zeros(board.MAX_HOUSES,np.int32)
        out[name][:len(values)]=values
    return out

# The two rollout constraints and the gate are shared read-only by all
# episodes in a launch. Changing one setting must not force a new JIT build.
def buffers():
    base = _static_buffers()
    if SHAPING:
        base = dict(base, **{"ppo_"+k:np.array([v],np.float32) for k,v in SHAPING.items()})
    if REWARD_SCALE != 1.:
        base = dict(base, return_scale=np.array([REWARD_SCALE], np.float32))
    if OBSERVATIONS in BINARY_VIEWS:
        base = dict(base, branch_entropy=np.array([BRANCH_ENTROPY], np.float32))
    if _patrol_ranks is not None:
        base = dict(base, ranks=_patrol_ranks)
    if OBSERVATIONS=="planning":
        ctx=_goal_contexts if _goal_contexts is not None else np.zeros(len(SQUADS)+5,np.int32)
        base=dict(base,goal_contexts=ctx)
    # Campaign gates use the scenario's own counters. The arena parameter
    # controls the total-win features of the solo boss policies only.
    if not MIN_WINS or OBJECTIVE in CAMPAIGNS:
        return base
    return dict(base, mission_settings=np.array([MIN_WINS, MAX_DAYS, LIMIT], np.uint32))


@lru_cache(maxsize=1)
def _static_buffers():
    if OBJECTIVE in CAMPAIGNS:
        return dict(legal=inputs()[1],capital_income=np.array(land.base_income(board.FACTION),np.int32),
                    **board.buffers(),**MAGIC.buffers(board,element),**unit_arrays(),
                    **(board.route_buffers() if WILD_ROUTES else {}),
                    **(board.defense_buffers() if WILD_DEFENSE else {}))
    geos=[board.geography(t) for t in board.stages()]
    def layers(name):
        return np.stack([m[name] for m in geos]) if len(geos)>1 else geos[0][name]
    geo=geos[0]
    extra = MAGIC.buffers(board,element) if MAGIC else {}
    if EVENTS:
        extra.update(EVENTS.buffers(geos))
    extra["travel_terrain"] = np.stack([board.travel_terrain(t) for t in board.stages()])
    return dict(legal=inputs()[1],site_at=layers("site"),zone_at=layers("zone"),
                pickups=layers("bags"),field=layers("traffic"),ranks=layers("ranks"),
                capital_income=np.array(land.base_income(board.FACTION),np.int32),
                **board.territory(),
                **extra,
                shop_access=geo["shop"],trainer_access=geo["trainer"],merc_access=geo["merc"],gated_steps=layers("gates"),danger_at=layers("danger"), **unit_arrays())

def upload(gpu):
    for name,data in buffers().items():
        gpu.upload_global(name,data)

def signature(source):
    """Include uploaded map data and features, not only the NVRTC binary."""
    digest=hashlib.sha256(source.encode())
    digest.update(features().tobytes())
    for data in buffers().values():
        digest.update(data.tobytes())
    return digest.hexdigest()

def pack_enemy_hp(camp):
    # Six 10-bit lanes, with four unused upper bits available for the
    # first combatant. Unit IDs and the other five HP lanes never move.
    hp = [board.UNITS[idx].hp for idx, _ in camp]
    if OBJECTIVE in SAGA and len(hp)>2:
        if hp[2]>=16384 or any(x>=1024 for x in hp[:2]+hp[3:]):
            raise ValueError(f"Saga enemy health exceeds packed format: {hp}")
        return board.pack([*hp[:2],hp[2]&1023,*hp[3:]],10) | ((hp[2]>>10)<<60)
    if OBJECTIVE==WILD and len(hp)>1:
        # Gumtik occupies the second packed lane. Preserve the source slots
        # and extend that lane alone into the four unused high bits.
        if hp[1]>=16384 or any(x>=1024 for x in hp[:1]+hp[2:]):
            raise ValueError(f"S143 enemy health exceeds packed format: {hp}")
        return board.pack([hp[0],hp[1]&1023,*hp[2:]],10) | ((hp[1]>>10)<<60)
    if hp[0] >= (16384 if OBJECTIVE == "beast" else 1024) or any(x >= 1024 for x in hp[1:]):
        raise ValueError(f"Enemy health exceeds the packed format: {hp}")
    return board.pack([hp[0] & 1023, *hp[1:]], 10) | ((hp[0] >> 10) << 60)

def tables():
    campaign = OBJECTIVE in CAMPAIGNS
    pack=board.pack
    u=board.UNITS
    const=dict(STATES=STATES,TRAJECTORY=LIMIT,NAV=NAV,POST_HEAL_ID=POST_HEAL,STATE_BITS=16,TRACE_WORDS=TRACE_WORDS,
               GOAL_ID=GOAL,LANDMARK_ID=LANDMARK,FIELD_ID=FIELD,SLOT_ID=SLOT,HIRE_ID=HIRE,
               TONIC_ID=TONIC,SHOP_ID=SHOP,CIVIC_ID=CIVIC,TOWN_ID=TOWN,TRAINER_ID=TRAINER,BUILD_ID=BUILD,COPY_ID=COPY,CAPITAL_ID=CAPITAL,
               EQUIP_ID=EQUIP,USE_ID=USE,SPECIAL_ID=SPECIAL,
               HOME=board.cell(board.HOME),DAYS=MAX_DAYS,CAMPS=len(board.CAMPS),NCELLS=board.N,
               DRAGONS=board.DRAGONS,MASTER=board.MASTER,
               RUIN_FIRST=board.RUIN_FIRST,MIZRAEL=board.MIZRAEL,
               U_MIZRAEL=board.ID[board.GUARDIAN_KEY] if board.MIZRAEL>=0 else 0,
               EMPIRE_GATE=board.cell(board.PLACES[board.MIZRAEL]) if board.MIZRAEL>=0 else -1,EMPIRE_ARMOR=board.EMPIRE_ARMOR,
               BATTLES=len(SQUADS),VETERAN_LEVEL=board.VETERAN_LEVEL,
               N_BAGS=len(board.CHESTS),COUNTER_N=len(EXTRA_COUNTERS),N_TOWNS=len(board.CITIES),
               START_INVENTORY=pack(board.INITIAL,4))
    if campaign:
        const.update(board.constants())
    else:
        const.update(MAP_STAGES=len(board.stages()), ELITE=board.ELITE, CITY_FIRST=board.CITY_FIRST,
                     RANK_STRIDE=5*len(board.RANK_GROUPS), START_STOCK=board.shop_stock(),
                     START_BAGS=gear_rules.chest_mask(GEAR,board),GEM_FIRST=len(board.GEAR_CHESTS),
                     GATE_GOAL=board.GOAL_COUNT-4,SHOP_GOAL=board.GOAL_COUNT-3,TRAINER_GOAL=board.GOAL_COUNT-2,
                     MERC_GOAL=board.GOAL_COUNT-1, FIELD_STRIDE=board.GOAL_COUNT*board.N,
                     LAND_WIDTH=board.territory()["land_links"].shape[1],
                     LAND_BLOCKS=board.territory()["land_available"].shape[2],
                     FOREIGN_GROWTH=board.land_layout().foreign_growth,START_FOREIGN_LAND=len(board.EMPIRE),
                     LAST_SOLO_DAY=len(board.territory()["land_daily"])-1,START_LAND=len(board.CAPITAL))
    const.update({"P_"+k.upper():1<<i for i,k in enumerate(board.POTIONS[4:])})
    const["P_PERMANENT"]=sum(1<<i for i,k in enumerate(board.POTIONS[4:])
                              if board.POTION_BY_KEY[k]["duration"]=="permanent")
    const["P_WARDS"]=sum(1<<i for i,k in enumerate(board.POTIONS[4:])
                         if board.POTION_BY_KEY[k]["effect"].startswith("ward_"))
    const.update(MAX_HOUSES=board.MAX_HOUSES,WARRIOR_REGEN=WARRIOR_REGEN,
                 T_FOREST=board.terrain.FOREST,T_WATER=board.terrain.WATER,
                 START_LEVELS=pack([k.level for k in board.CITIES],3),TEMPLE_PRICE=board.ACADEMY.temple,
                 CAPITAL_GROWTH=land.CAPITAL_GROWTH,CAPTURE_PERCENT=land.CITY_CAPTURE_PERCENT,
                 MAX_RESOURCE=land.MAX_RESOURCE,MINE_INCOME=land.MINE_INCOME,
                 F_LEGIONS=0, F_UNDEAD=1, F_EMPIRE=2, F_ELVES=3, F_CLANS=4)
    const["MIZRAEL_ONLY"] = int(OBJECTIVE in BOSS_OBJECTIVES)
    const["ECONOMY_VIEW"] = int(OBSERVATIONS!="standard")
    if MIN_WINS and OBJECTIVE not in CAMPAIGNS:
        const.pop("DAYS")
        const.pop("TRAJECTORY")
    else:
        const["MIZRAEL_MIN_WINS"] = 0
    const.update({"S_"+n.upper():element(n) for n in SOURCES})
    const.update({"AI_"+name:getattr(enemy_rules,name) for name in
                  ("PLAIN","CLOSE","HITS","HARMS","MASS_CURE","WEIGHT","IMP","SPAN","GROUPS")})
    const["U_OCCULTMASTER"]=board.ID["occultmaster"]
    const["U_SMALL_IMP"]=board.NUM[5034]
    const["U_LARGE_IMP"]=board.NUM[6004]
    const["U_FENRIR"]=board.NUM[190]
    const["U_AIR_ELEMENTAL"]=board.NUM[6103]
    out=[f"#define FRONTIER 1\n#define POLICY_BANKS {BANKS}\n",
         "constexpr int "+", ".join(f"{k}={v}" for k,v in const.items())+";\n",
         "enum Metrics {"+", ".join("M_"+k for k in EXTRA_COUNTERS)+"};\n"]
    if CONTEXT_ROUTES:
        out.append("#define WILD_ROUTES 1\n")
    if WILD_DEFENSE:
        speeds=board.defense_buffers()["wild_eta"].shape[1]
        out.append(f"#define WILD_DEFENSE 1\nconstexpr int WILD_MARKS={len(board.APPROACH)},WILD_SPEEDS={speeds};\n")
    for name,arr in buffers().items():
        typ="int" if arr.dtype==np.int32 else {1:"unsigned char",2:"unsigned short",4:"unsigned int",
                                               8:"unsigned long long"}[arr.itemsize]
        if arr.dtype==np.float32:
            typ="float"
        out.append(f'extern "C" {{ __device__ {typ} {name}[{arr.size}]; }}\n')
    if MIN_WINS and OBJECTIVE not in CAMPAIGNS:
        for index,key in enumerate(("MIZRAEL_MIN_WINS","DAYS","TRAJECTORY")):
            out.append(f"#define {key} (int(mission_settings[{index}]))\n")
    def lut(name,values,typ="int"):
        if typ=="double":
            items=",".join(repr(float(v)) for v in values)
        else:
            items=",".join(str(int(v))+("ull" if typ=="unsigned long long" else "") for v in values)
        # A scenario can have no towns, mines, bags or scripted entry zones.
        if not items and OBJECTIVE == TRADE:
            items="0"
        out.append(f"__device__ __constant__ {typ} {name}[]={{"+items+"};\n")
    if WILD_DEFENSE:
        lut("wild_radius",(d for d,_ in board.APPROACH))
        lut("wild_bonus",(v for _,v in board.APPROACH))
    if WILD_NEUTRAL_GAP:
        out.append(f"#define WILD_NEUTRAL_GAP 1\nconstexpr int WILD_GRACE={board.NEUTRAL_GRACE},"
                   f"WILD_DAILY_CAP={board.NEUTRAL_DAILY_CAP};\n")
        lut("wild_neutrals",(sum(1<<(g%64) for g in board.NEUTRAL_IDS if g//64==j)
                             for j in range(3)),"unsigned long long")
    if board.TERRAIN=="mixed" or (EVENTS and EVENTS.changes_costs):
        out.insert(0,"#define MIXED_TERRAIN 1\n")
    if EVENTS:
        out.insert(0,EVENTS.tables(lut))
    lut("ai_cell",enemy_rules.CELL)
    out.append(f"constexpr float AI_WARD_FACTOR={enemy_rules.WARD_FACTOR}f;\n")
    lut("tile_cost",(v for profile in board.paths.PROFILES for v in profile))
    lut("delta",(dy*board.WIDTH+dx for dy,dx in board.MOVES[:8]))
    if MAGIC:
        out.insert(0,MAGIC.tables(lut,board,element))
    if GEAR:
        out.insert(0,GEAR.tables(lut,board,element))
    out.insert(0,SKILLS.tables(lut,board.ACADEMY.skills,MAGIC))
    lut("bank_first",PHASES)
    lut("tile_bank",np.searchsorted(PHASES,np.arange(0,STATES,64),side="right")-1)
    if campaign:
        out.insert(0,"#define MARCH_CAMPAIGN 1\n"+board.tables(lut,MAGIC))
    else:
        lut("rotate_action",(a for row in board.TURN for a in row))
        lut("bag_items",(pack(q[:12],4) for q in board.LOOT),"unsigned long long")
        lut("bag_more",(pack(q[12:],4) for q in board.LOOT),"unsigned long long")
        lut("bag_tonics",map(board.tonic_mask,board.LOOT))
        if len(board.CHESTS)!=gear_rules.N_CHESTS or gear_rules.START>=16:
            raise ValueError("Treasures and the recorded source mask disagree")
    sale_mask=gear_rules.sale_tables(GEAR,lut)
    if OBJECTIVE!=WILD and OBJECTIVE not in SAGA:
        out.append(f"constexpr int SALE_SOURCES={sale_mask};\n")
    order=[board.POTIONS.index(k)-4 for k in board.TONICS]
    lut("tonic_index",order)
    lut("tonic_page",(sum(1<<j for j in order[i:i+4]) for i in range(0,20,4)))
    for stat in ("damage","accuracy","initiative"):
        lut("elixir_"+stat,board.potion_factors(stat),"double")
    lut("shop_item",(board.POTIONS.index(k) for k in board.WARES))
    lut("shop_price",board.COSTS)
    lut("city_gate",(board.cell(k.gate) for k in board.CITIES))
    lut("city_bonus",(land.CITY_BONUS[k.level] for k in board.CITIES))
    lut("city_cost",board.city_prices())
    lut("city_quota",land.CITY_GROWTH)
    lut("city_rest",land.CITY_BONUS)
    if not campaign:
        lut("ruin_gold",(g for g,_ in board.RELICS))
        lut("ruin_loot",(i for _,i in board.RELICS))
    # Columns in these tables are legal branches, not preselected decisions.
    lut("advance_c",(n for options in OPTIONS for n in options))
    lut("caster_house",(-1,4,5,7,6,8,10,9,11,12))
    lut("pit_left",(15,16,17,19,20,-1,-1,-1))
    lut("pit_right",(-1,-1,18,-1,21,-1,-1,-1))
    if not campaign:
        lut("region_end",(b for a,b in board.REGIONS))
        # Restrict fear by the site's role even when fortification grants no armour.
        lut("fear_protected",(i>=board.CITY_FIRST and (i!=board.MIZRAEL or bool(board.EMPIRE))
                              for i in range(len(board.ENEMIES))))
    armored = (lambda i:board.FORT[i]>=0) if campaign else (
        lambda i:board.CITY_FIRST<=i<board.RUIN_FIRST or (i==board.MIZRAEL and board.EMPIRE_ARMOR>0) or i>=len(board.CAMPS))
    lut("enemy_copiers",(sum(1<<j for j,(idx,_) in enumerate(camp) if board._data.get(u[idx].key,{}).get("attack_class")==20) for camp in board.ENEMIES))
    lut("enemy_id",(pack([idx for idx,pos in camp],10) for camp in board.ENEMIES),"unsigned long long")
    lut("enemy_slot",(pack([pos for idx,pos in camp],4) for camp in board.ENEMIES))
    lut("enemy_health",map(pack_enemy_hp,board.ENEMIES),"unsigned long long")
    lut("enemy_large",(any(u[idx].size==2 for idx,pos in camp) for camp in board.ENEMIES))
    lut("enemy_armored",(armored(i)
                         or any(u[idx].armor>0 for idx,pos in camp) for i,camp in enumerate(board.ENEMIES)))
    for size in (1,2):
        pools=[tuple(k for k in board.SUMMONS.get(v.number,()) if u[k].size==size) for v in u[:max(board.NUM.values())+1]]
        # Up to six possible small units fit in 60 bits.
        if max(map(len,pools))>6:
            raise ValueError("Summon pool overflow")
        lut(f"conjure{size}",(pack(q,10) for q in pools),"unsigned long long")
        lut(f"conjure_count{size}",map(len,pools),"unsigned char")
    if OBJECTIVE == "beast":
        out.insert(0, "#define BEAST_MAP 1\n")
    if OBSERVATIONS == "assault":
        out.insert(0, "#define ASSAULT_VIEW 1\n")
    if "hire_kl" in SHAPING:
        out.insert(0, "#define HIRE_KL 1\n")
    if OBSERVATIONS in CAMPAIGN_VIEWS:
        out.insert(0,"#define CAMPAIGN_VIEW 1\n")
    if OBSERVATIONS in PPO_VIEWS:
        out.insert(0, "#define PROGRESS_VIEW 1\n")
    if OBSERVATIONS in TIMED_VIEWS:
        out.insert(0, f"#define HORIZON_VIEW 1\n#define DURATION_ID {DURATION}\n")
        lut("rest_days", (1, 2, 4, 8, 16, 24, 40, 64, 96))
    if OBSERVATIONS in QUEST_VIEWS:
        out.insert(0, "#define QUEST_VIEW 1\n")
    if OBSERVATIONS in RESERVE_VIEWS:
        out.insert(0, "#define STRATEGY_VIEW 1\n")
        out.insert(0, "#define RESERVE_VIEW 1\n")
    if OBSERVATIONS in BINARY_VIEWS:
        out.insert(0, f"#define BINARY_VIEW 1\n#define BRANCH_ID {BRANCH}\n")
    if OBSERVATIONS in SURVIVAL_VIEWS:
        out.insert(0, "#define SURVIVAL_VIEW 1\n")
    if OBSERVATIONS in SUPPLY_VIEWS:
        out.insert(0, "#define SUPPLY_VIEW 1\n")
    if OBSERVATIONS == "tempo":
        out.insert(0, "#define TEMPO_VIEW 1\n")
    if OBSERVATIONS in SUSTAIN_VIEWS:
        out.insert(0, f"#define GUARD_TURN_ID {GUARD_TURN}\n")
    for name, profiles in NATIVE_FEATURES:
        if OBSERVATIONS in profiles:
            out.insert(0, f"#define {name} 1\n")
            if name == "FOCUS_VIEW":
                out.insert(1, f"#define STALLED_ID {STALLED}\n")
    if REWARD_SCALE != 1.:
        out.insert(0, "#define SCALE_REWARDS 1\n")
    if "gate_unlocked" in EXTRA_COUNTERS:
        out.insert(0, "#define GATE_STATS 1\n")
    if OBSERVATIONS=="planning":
        out.insert(0,"#define PLANNING_VIEW 1\n")
    return "".join(out)
