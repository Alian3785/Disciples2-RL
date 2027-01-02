"""Shared NumberGrid PPO profile and compile-time projection for March."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

import march
import march_ppo
import march_skills
from stoix.envs.number_grid import NumberGrid, action_names, load_map

ROOT = Path(__file__).resolve().parent
METRICS = (
    "reward", "done", "win", "lost", "return", "length", "victories", "personal",
    "squads", "towns", "level", "days", "hires", "kill", "key", "fresh", "bags",
    "walks", "spells", "engaged", "party", "skill", "guard", "error", "kind", "journal",
)
MAPS = (march.CHARMED, march.SALTY)
MENUS = ("direction", "commander", "fort", "route", "field", "slot", "hire",
         "tonic", "store", "civic", "town", "training", "build", "copy", "capital",
         "target", "gear", "use", "other")


def configure(name: str):
    """Use March's own campaign defaults, including carry, fog, AI and lord."""
    if name not in MAPS:
        raise ValueError(f"No tested reference bridge for {name}. Choose one of {MAPS}")
    a = march_ppo.parse_args(["--map", name, "--seconds", "600"])
    march.configure_mission(
        name, a.days, a.limit, a.min_wins, a.observations, a.faction,
        branch_entropy=a.branch_entropy, reward_scale=a.reward_scale,
        shaping=a.shaping, gate_stats=False, magic=a.magic != "off", lord=a.lord,
        hero=a.hero, banned=a.banned, terrain=a.terrain, equipment=a.equipment == "price",
        loot=a.loot, equipment_skills=a.equipment_skills, events=a.events,
        planters=a.planters, wild_routes=False,
    )
    b = march.board
    if name == march.SALTY:
        assert b.LEVELS[1] == 4 and b.START_KEYS[1] == "duke"
        assert b.ACADEMY.skills.initial & march_skills.bit("leadership")
    if name == march.CHARMED:
        assert len(b.CONTROL) == 1 and march.PLANTERS == "none"
    return b


@dataclass
class Profile:
    game_map: dict
    actions: list[str]
    reference_actions: int
    layout: dict[str, tuple[int, int]]
    reference_size: int
    source: str
    constants: dict

    @property
    def size(self):
        return self.constants["OBS"]


def build(name: str, seed: int) -> Profile:
    b = configure(name)
    game_map = load_map(name)
    # This object is only used for metadata. No JAX reset/step or JAX game
    # state is involved in sampling a CUDA trajectory.
    ref = NumberGrid(map_config=game_map, episode_reports=False)
    assert game_map["reward_profile"] == "python_reference"
    assert b.WIDTH == game_map["size"] and b.N == b.WIDTH**2
    assert march.LIMIT == game_map["max_steps"]
    actions = list(action_names(game_map))
    n_ref = len(actions)
    assert actions[:8] == ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    assert actions[14:18] == ["defend", "wait", "retreat", "continue"]
    assert actions[43] == "rest" and actions[44] == "heal_0" and actions[50] == "revive_0"
    assert actions[56] == "transform_fenrir" and actions[57] == "copy_ally_0"
    const = dict(PROFILE_SEED=seed, PROFILE_HP=int(ref.hero_hp),
                 PROFILE_ENEMIES=int(ref.reference_enemy_count),
                 PROFILE_EXIT=b.cell(game_map.get("objective_position", b.HOME)),
                 PROFILE_MINES=len(b.MINES), PROFILE_GOALS=int(getattr(b, "TARGET_SUM", 0)))
    data = []

    def table(key, items, dtype="int"):
        def encode(v):
            return f"{float(v)!r}f" if dtype == "float" else str(int(v))
        values = ",".join(encode(v) for v in items) or "0"
        data.append(f"__device__ const {dtype} profile_{key}[]={{{values}}};")

    def index(label):
        if label not in actions:
            actions.append(label)
        return actions.index(label)

    def extend(key, labels):
        const[key] = len(actions)
        actions.extend(labels)

    # Same action IDs for a movement delta even though CUDA enumerates the
    # neighbourhood in scan order rather than clockwise.
    dirs = [tuple(x) for x in np.asarray(ref.directions).tolist()]
    table("dirs", [dirs.index(tuple(m)) for m in b.MOVES[:8]] + [43])
    table("swap", (index(f"swap_{i}_{j}") if i < j else -1 for i in range(6) for j in range(6)))
    raw = json.dumps(b.SCENARIO, default=str)
    available = {k for i, k in enumerate(b.POTIONS) if b.INITIAL[i] or f'"{k}"' in raw}
    available.update(row["key"] for row in ref.potion_rules.items)
    table("potions", (index(f"potion_{k}_{i}") if k in available else -1
                      for k in b.POTIONS for i in range(6)))
    table("train", (index(f"train_{i}") for i in range(6)))
    table("hire", (index(f"hire_{i}") for i in range(6)))
    table("cast", (index("cast_" + v["id"]) for v in march.MAGIC.rows))
    table("study", (index("learn_" + v["id"]) for v in march.MAGIC.rows))
    buildings = {v["original_id"]: index(f"build_{i}") for i, v in enumerate(ref.construction.rows)}
    temple = next(row["original_id"] for row in ref.construction.rows if row["name"] == "Храм")
    table("civic", [17, buildings[temple], buildings[march.MAGIC.tower["original_id"]]])
    table("build", (buildings[row["original_id"]] for row in b.ACADEMY.buildings))
    const["PROFILE_BUILDINGS"] = len(b.ACADEMY.buildings)
    table("town", (index(f"upgrade_city_{i}") for i in range(len(b.CITIES))))
    tools = tuple(getattr(march.GEAR, "tool_keys", ()))
    table("equip", [17] + [index("equip_"+k) if k in available else -1 for k in b.POTIONS[:4]]
          + [index("equip_"+k) for k in tools])
    const["PROFILE_TOOLS"] = len(tools)
    if len(tools) > 27:
        raise ValueError("This equipment menu needs a wider CUDA bitset")
    table("garrison_hire", (index(f"garrison_hire_{i}") for i in range(5)))
    table("take", (index(f"capital_to_party_{i}") for i in range(6)))
    table("store", (index(f"party_to_capital_{i}") for i in range(6)))
    table("restore", (index(f"garrison_capital_{kind}_{i}") for kind in ("heal", "revive")
                      for i in range(6)))
    table("garrison_swap", (index(f"capital_swap_{i}_{j}") if i < j else -1
                            for i in range(6) for j in range(6)))
    table("item", (index(f"item{hand}_{side}_{i}") for side in ("ally", "enemy")
                   for hand in (1, 2) for i in range(6)))
    offers = [i for i, label in enumerate(actions) if label.startswith("buy_")]
    table("buy", (offers[i] if i < len(offers) else -1 for i in range(24)))
    if name == march.SALTY:
        shop_indices = [index(f"buy_{j}_{b.POTIONS[k]}") for j, goods in enumerate(b.MARKET_GOODS)
                        for k, price, count in goods]
        shop_indices += [index("buy_2_talisman_of_icefall"), -1, -1, -1]
        shop_indices.extend(index("buy_spell_"+spell) for spell in b.SPELLS)
    else:
        shop_indices = [index(f"buy_{j}_{key}") for j, shop in enumerate(b.SHOPS)
                        for key, stock, price in shop["goods"]]
    table("market", shop_indices)
    extend("A_SKILL", ("skill_" + row.key for row in march_skills.SKILLS))
    # Native-only submenus are mutually exclusive. Their context is one-hot
    # in the observation, so nine shared outputs suffice for all of them.
    extend("A_MENU", (f"cuda_option_{i}" for i in range(9)))
    const["ACTIONS"] = len(actions)
    if len(set(actions)) != len(actions):
        raise ValueError("Duplicate action labels")

    ids = {str(v): i for i, v in enumerate(game_map.get("reference_enemy_ids", []))}
    slots = []
    spare = int(ref.num_opponents)
    for i, key in enumerate(b.IDS):
        slot = ids.get(str(key))
        # Charmed uses numeric reference IDs and has roaming CUDA parties
        # absent from the JAX scenario. Align common spawns in stable order.
        if slot is None:
            slot = next((j for j, pos in enumerate(game_map["opponent_positions"])
                         if j not in slots and tuple(pos) == tuple(b.PLACES[i])), None)
        if slot is None or slot in slots:
            slot = spare
            spare += 1
        slots.append(slot)
    assert len(slots) == len(b.CAMPS) and len(set(slots)) == len(slots)
    table("opponent", slots)
    const["PROFILE_GROUPS"] = spare
    unit_ids = {row.get("game_id"): i for i, row in enumerate(ref.progression.rows) if row}
    table("unit", (unit_ids.get(f"g000uu{row.number:04d}", 0) for row in b.UNITS))
    const["PROFILE_TYPES"] = len(ref.progression.rows) - 1
    ground = np.asarray(ref.terrain.grid, np.int32).reshape(-1)
    blocked = np.asarray(ref.territory.blocked_grid, np.int32).reshape(-1)
    table("ground", ground + blocked*4, "unsigned char")
    # Native IDs are different on S117. Join static loot by position and
    # keep the native picked/looted flag, fog and ownership on the device.
    chest_at = {tuple(p): j for j, p in enumerate(np.asarray(ref.chest_rules.positions).tolist())}
    chest_index = [chest_at[tuple(c["pos"] if isinstance(c, dict) else c)] for c in b.CHESTS]
    chests = np.asarray(ref.chest_rules.features)[chest_index]
    if ref.items_enabled:
        loot = np.asarray(ref.item_rules.chest_loot)[:, np.asarray(ref.item_rules.loot_kinds)]
        chests = np.concatenate((chests, loot[chest_index]), axis=1)
    const["PROFILE_CHEST"] = chests.shape[1]+1
    table("chest_info", chests.flat, "float")
    gates = {tuple(v): j for j, v in enumerate(np.asarray(ref.ruins.entrances).tolist())}
    entrances = [r.get("entrance", r.get("gate")) for r in b.RUINS]
    ruins = np.asarray(ref.ruins.features)[[gates[tuple(v)] for v in entrances]]
    const["PROFILE_RUIN"] = ruins.shape[1]+1
    table("ruin_info", ruins.flat, "float")
    table("ruin_gate", (b.cell(v) for v in entrances))
    # Match the twenty-five neighbourhood cells and the ordered move costs
    # in TerrainRules. Prices and remaining stock come from the CUDA market.
    shops = [b.cell(s.get("position", s.get("pos"))) for s in b.SHOPS]
    const["PROFILE_SHOPS"] = len(shops)
    table("shops", shops)
    const["PROFILE_FORTS"] = len(b.FORTS) if name in march.SAGA else len(b.CITIES)+1
    if name == march.SALTY:
        table("defender", (g[-1] if g else -1 for g in b.GUARDS))
    mines = [b.cell(m.get("position", m.get("pos"))) for m in b.MINES]
    table("mines", mines)
    table("kind", (m["resource"] if "resource" in m else march.land.RESOURCE_KINDS.index(m["kind"])
                   for m in b.MINES))
    services = np.zeros(b.N, np.uint8)
    services[mines] = 1
    if ref.sites_enabled:
        for y, x in np.asarray(ref.site_rules.approach_tiles).reshape(-1, 2):
            if 0 <= y < b.WIDTH and 0 <= x < b.WIDTH:
                services[int(y)*b.WIDTH+int(x)] = 1
    table("service", services, "unsigned char")

    blocks = dict(position=4, enemies=5*spare, units=9*12, traits=4*12, growth=5*12,
                  effects=18*12, context=29, skills=27, build=25, potions=24, buffs=120,
                  spells=4*len(march.MAGIC.rows), gear=135 if name in march.SAGA else 31,
                  chests=const["PROFILE_CHEST"]*len(b.CHESTS),
                  ruins=const["PROFILE_RUIN"]*len(b.RUINS), terrain=35, local_land=25,
                  garrisons=29*const["PROFILE_FORTS"], wounds=2*spare,
                  sites=len(shops)*2, item_charges=len(tools)*2,
                  towns=6*len(b.CITIES), mines=5*len(mines), goal=5, menu=len(MENUS)+12,
                  day=1, grid=b.N)
    layout = {}
    offset = 0
    for block, count in blocks.items():
        const["O_" + block.upper()] = offset
        layout[block] = (offset, count)
        offset += count
    const["OBS"] = offset
    opts = dict(NEW=("new_cell_reward", .08), TURN=("turn_penalty", .01),
                REST=("rest_with_moves_penalty", .2), VACANCY=("leadership_step_penalty", .05),
                CAST=("spell_cast_reward", .005), EQUIP=("battle_item_equip_reward", .02),
                USE=("battle_item_use_reward", .05), MAGIC_KILL=("magic_enemy_defeat_reward", 0.),
                LOST=("defeat_reward", -6.), TIMEOUT=("timeout_reward", -8.),
                TRACKED=("tracked_enemy_defeat_reward", 0.))
    rewards = {"R_" + k: float(game_map.get(key, default)) for k, (key, default) in opts.items()}
    rewards["R_KEY"] = float(game_map.get("item_pickup_rewards", {}).get("runic_key", 0.))
    rewards["R_WIN"] = float(0 if ref.territory.objective_cities else
                             game_map.get("objective_position_reward", game_map.get("campaign_victory_reward", 8.)))
    if name == march.SALTY:
        assert int(game_map["tracked_enemy"]) == b.DRAGONS
        assert game_map["objective_item"] == "runic_key"
    data.append("enum ProfileMetrics {" + ",".join("PM_"+k.upper() for k in METRICS) + ",PM_COUNT};")
    data.extend(f"constexpr int {key}={value};" for key, value in const.items())
    data.extend(f"constexpr float {key}={value!r}f;" for key, value in rewards.items())
    files = ("agent.cuh", *(f for f in march.HEADERS if not f.endswith("_checks.cuh")), march.SOURCE)
    body = march.policy_source("\n".join((ROOT/f).read_text(encoding="utf-8") for f in files),
                               cuda_profile=True)
    main = ("profile_session.cuh", "profile_actions.cuh", "profile_rewards.cuh",
            "profile_observation.cuh", "profile_step.cu")
    src = "\n".join([march.tables(), *data, (ROOT/"profile_step.cuh").read_text(),
                     body, *((ROOT/f).read_text(encoding="utf-8") for f in main)])
    return Profile(game_map, actions, n_ref, layout, ref.observation_space().shape[0],
                   src, dict(const, **rewards))
