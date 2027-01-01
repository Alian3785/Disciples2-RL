"""Compile S100 for March from a day-one save and the observed Clans opening.

No installation is needed for training. Do not copy player flags, spy, revealed
human fog, names of the local profile, dialogues or the opponent's later path.
"""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "fast_ppo"), str(ROOT / "scripts")]

from sg_stream import Obj, Reader
from extract_land import sg_tiles
from inspect_unit_sources import dbf
from march_map import GAME
from march_land import RESOURCE_KINDS
from march_equipment import ITEMS
from stoix.envs.number_grid_potion_catalog import POTIONS

EMPTY = "G000000000"
PLAYER, CLANS = "S100PL0000", "S100PL0001"
KEYS = {p["game_id"].upper(): p["key"] for p in (*POTIONS, *ITEMS.values()) if p["game_id"]}
POTS = {p["key"] for p in POTIONS}


def point(a, dx=0, dy=0):
    return a["POS_Y"] + 1 + dy, a["POS_X"] + 1 + dx


def rectangle(a, w, h):
    return [point(a, x, y) for y in range(h) for x in range(w)]


def formation(a, units):
    keys, levels, hp, names = [None]*6, [0]*6, [0]*6, [""]*6
    seen = set()
    leader = -1
    for j in range(6):
        idx = a[f"POS_{j}"]
        if idx < 0 or idx in seen:
            continue
        seen.add(idx)
        v = units[a[f"UNIT_{idx}"]]
        slot = j//2 + (j % 2)*3
        keys[slot] = GAME[int(v["TYPE"][-4:])]
        levels[slot], hp[slot], names[slot] = v["LEVEL"], v["HP"], v["NAME_TXT"]
        if v["UNIT_ID"] == a.get("LEADER_ID"):
            leader = slot
    return dict(roster=keys, levels=levels, hp=hp, leader=leader, names=names)


def build(game, saves):
    reader = Reader(game/"Scens")
    reader.types[b"OBJECT_TXT"] = ["s"]

    def table(name):
        return dbf(game/"Globals"/f"{name}.dbf", encoding="cp866")

    def snapshot(day):
        b = (saves/f"Legions AI {day:02d}.sg").read_bytes()
        objects = defaultdict(list)
        for ent in reader.objects(b):
            if "fields" not in ent:
                raise ValueError(f"Unparsed record {str(ent)[:100]}")
            objects[ent["cls"]].append(Obj(ent))
        info, = objects["CScenarioInfo"]
        if info["OBJ_ID"] != "S100IF0000" or info["CUR_TURN"] != day:
            raise ValueError("Expected the first Legions campaign, at the beginning of a human turn")
        return b, objects

    data, c = snapshot(1)
    info, = c["CScenarioInfo"]
    player, ai = (next(v for v in c["CMidPlayer"] if v["PLAYER_ID"] == who) for who in (PLAYER, CLANS))
    if (player["LORD_ID"], ai["LORD_ID"], info["DIFFGAME"]) != ("G000LR0007", "G000LR0004", 1):
        raise ValueError("Expected warrior lords on normal difficulty")
    units = {v["UNIT_ID"]: v for v in c["CMidUnit"]}
    items = {v["ITEM_ID"]: v["ITEM_TYPE"] for v in c["CMidItem"]}
    spells = {v["SPELL_ID"].upper(): v for v in table("GSpells")}
    inventory = {v["ITEM_ID"].upper(): v for v in table("GItem")}
    unit_db = {v["UNIT_ID"].upper(): v for v in table("GUnits")}
    lm = {v["LMARK_ID"].upper(): v for v in table("GLmark")}

    def loot(gids):
        pots, goods, scrolls = Counter(), Counter(), []
        for gid in gids:
            if gid == EMPTY:
                continue
            if gid.startswith("G000IG5"):
                scrolls.append(inventory[gid]["SPELL_ID"].lower())
            else:
                key = KEYS[gid]
                (pots if key in POTS else goods)[key] += 1
        return dict(potions=dict(pots), items=dict(goods), scrolls=scrolls)

    def contents(a):
        return loot(items[v] for v in a.all("ITEM_ID"))

    size = info["MAP_SIZE"]
    cells = {(y+1, x+1): code for y, row in enumerate(sg_tiles(data, size)) for x, code in enumerate(row)}
    cliffs = {p for p, code in cells.items() if (code >> 3) & 7 == 4}
    blocked = set(cliffs)
    for mark in c["CMidLandmark"]:
        spec = lm[mark["TYPE"]]
        blocked.update(rectangle(mark, int(spec["CX"]), int(spec["CY"])))
    forts = {}
    for typ, n, dx, dy in (("CCapital", 5, 4, 2), ("CMidVillage", 4, 3, 3)):
        for f in c[typ]:
            tiles, pos = rectangle(f, n, n), point(f, dx, dy)
            blocked.update(tiles)
            blocked.discard(pos)
            forts[f["OBJ_ID"]] = dict(source_id=f["OBJ_ID"], name=f["NAME_TXT"], position=pos,
                                      footprint=tiles, neutral=f["OWNER"] not in (PLAYER, CLANS),
                                      level=f.get("SIZE", 0), **contents(f))
    home, rival = forts["S100FT0000"], forts["S100FT0001"]
    cities = [forts[v["OBJ_ID"]] for v in c["CMidVillage"]]
    managed = set()
    ruins, stores, towers = [], [], []
    for kind in ("CMidRuin", "CMidSiteMerchant", "CMidSiteMage"):
        for v in c[kind]:
            managed.update(rectangle(v, 3, 3))
            site = dict(source_id=v["OBJ_ID"], position=point(v), name=v.get("TITLE") or v.get("TXT_TITLE"))
            if kind == "CMidRuin":
                ruins.append(dict(site, entrance=point(v, 1, 2), gold=int(v["CASH"][1:5]), **loot([v["ITEM"]])))
            elif kind == "CMidSiteMerchant":
                goods = [gid for gid, n in zip(v.all("ITEM_ID"), v.all("ITEM_COUNT"), strict=True) for _ in range(n)]
                prices = {KEYS[gid]: int(inventory[gid]["VALUE"][1:5]) for gid in goods}
                stores.append(dict(site, prices=prices, **loot(goods)))
            else:
                towers.append(dict(site, spells=[dict(spell=s.lower(), gold=int(spells[s]["BUY_C"][1:5]))
                                                for s in v.all("SPELL_ID")]))
    blocked -= managed
    terrain = {name: [p for p, v in cells.items() if (v >> 3) & 7 == k and p not in blocked | managed]
               for name, k in (("forest", 1), ("water", 3))}
    terrain["road"] = []
    mines = [dict(position=point(m), kind=RESOURCE_KINDS[m["RESOURCE"]]) for m in c["CMidCrystal"]]
    bags = [dict(source_id=b["OBJ_ID"], position=point(b), **contents(b)) for b in c["CMidBag"]]
    stack = {v["OBJ_ID"]: v for v in c["CMidStack"]}
    duke = formation(stack.pop("S100KC0000"), units)
    garrison = formation(next(f for f in c["CCapital"] if f["OWNER"] == PLAYER), units)
    armies = []
    for s in (*stack.values(), *c["CMidVillage"], *c["CCapital"], *c["CMidRuin"]):
        if s.get("OWNER") == PLAYER or s["UNIT_0"] == EMPTY:
            continue
        form = formation(s, units)
        site = s.get("INSIDE", s["OBJ_ID"])
        pos = forts[site]["position"] if site in forts else (point(s, 1, 2) if s.get("RUIN_ID") else point(s))
        move, sight = 0, 0
        if s.get("LEADER_ID"):
            u = units[s["LEADER_ID"]]
            rule = unit_db[u["TYPE"]]
            move, sight = int(rule["MOVE"]), int(rule["SCOUT"])
            for mod in u.all("MODIF_ID"):
                if mod == "G000UM9034":
                    # The stationary messenger in days 14..21 has 17 MP.
                    # Each modifier truncates the penalty, not the result.
                    move -= move // 10
                elif mod != "G000UM9032":
                    raise ValueError(mod)
        armies.append(dict(source_id=s["OBJ_ID"], position=pos, order=s.get("ORDER", 2),
                           target=s.get("ORDER_TARG", EMPTY), move=move, scout=sight,
                           clan=s.get("OWNER") == CLANS, **form))
    ids = [a["source_id"] for a in armies]
    rival["guard"] = ids.index(rival["source_id"])
    # Take the *first* observed composition/orders of newly hired groups, not
    # their appearance dates, destinations, XP or subsequent battle results.
    parties = {}
    courier = next(a for a in armies if a["source_id"] == "S100KC002e")
    for day in range(2, 22):
        _, later = snapshot(day)
        pool = {u["UNIT_ID"]: u for u in later["CMidUnit"]}
        for s in later["CMidStack"]:
            if (s["OBJ_ID"] == courier["source_id"] and day >= 14 and s["ORDER"] == 2
                    and s["MOVE"] != courier["move"]):
                raise ValueError("Resting messenger's movement disagrees with the unit modifiers")
            if s["OWNER"] != CLANS or s["OBJ_ID"] in parties:
                continue
            if s["OBJ_ID"] in ids and s["OBJ_ID"] != "S100KC0001":
                continue
            form = formation(s, pool)
            leader = unit_db[pool[s["LEADER_ID"]]["TYPE"]]
            parties[s["OBJ_ID"]] = dict(roster=form["roster"], leader=form["leader"],
                                         order=s["AIORDER"], target=s["AIORDERTAR"],
                                         move=int(leader["MOVE"]), scout=int(leader["SCOUT"]))
    if len(parties) != 4:
        raise ValueError("Expected Alderic, rod planter, thief and engineer")
    events = {q["ID"][-2:]: q for q in c["CMidEvent"]}
    zones = {v["OBJ_ID"]: dict(position=point(v), radius=v["RADIUS"]) for v in c["CMidLocation"]}
    actions = {}
    for k in ("04", "07", "08", "0b", "0c", "0e", "10", "13", "15", "16"):
        q = events[k]
        actions[k] = dict(enabled=bool(q["ENABLED"]), day=q.get("FREQUENCY"), order=q.get("ORDER", 0),
                          stacks=q.all("ID_STACK") + q.all("ID_STKTEMP"), locations=q.all("ID_LOC"),
                          spell=q.get("TYPE_SPELL"), affects=q.all("ID_EVENT"))
    actions["04"].update(order=events["04"].all("ORDER")[-1], destination=events["04"].get("ORDER_TARG"))
    fog = next(v for v in c["CMidgardMapFog"] if v["OBJ_ID"] == ai["FOG_ID"])
    visibility = [((1 << size)-1) ^ int.from_bytes(bytes.fromhex(r), "little") for r in fog.all("FOG")]
    # S100FG0000 in the AI observation saves was opened by the reveal cheat.
    # Rebuild the human view from the actual scouts and fort footprints.
    cities_sight = {int(row["SIZE"]): int(row["SCOUT"]) for row in table("GcityInf")
                    if row["RACE_ID"].upper() == player["RACE_ID"]}
    vision = dict(capital=6, duke=int(unit_db["G000UU0070"]["SCOUT"]),
                  baroness=int(unit_db["G000UU0073"]["SCOUT"]),
                  cities=[cities_sight[i] for i in range(1, info["MAX_CITY"]+1)])
    profile = next(r for r in table("GAI") if int(r["CATEGORY"]) == ai["ATTITUDE"])
    params = {k: int(v) for k, v in profile.items() if v.isdigit()}
    hire = {GAME[n]: int(unit_db[f"G000UU{n:04d}"]["ENROLL_C"][1:5]) for n in (26, 29, 33, 36, 44, 45, 47, 48)}
    bank = [int(x[1:]) for x in player["BANK"].split(":")]
    return dict(display_name="The Broken Seal", scenario_id="S100SC0000", campaign=info["CAMPAIGN"], mission=1,
                source_sha256=hashlib.sha256(data).hexdigest(), size=size+2,
                faction="legions", lord_type="warrior", difficulty=info["DIFFGAME"], max_steps=3000,
                max_hero_level=info["MAX_LEADER"], max_building_level=info["MAX_UNIT"],
                max_spell_level=info["MAX_SPELL"], max_city_level=info["MAX_CITY"],
                starting_gold=bank[0], starting_mana=dict(zip(RESOURCE_KINDS[1:], bank[1:], strict=True)),
                vision=vision, capital=home, capital_position=home["position"], capital_footprint=home["footprint"],
                capital_defender=dict(unit=garrison["roster"][1], level=1), garrison=garrison,
                hero_roster=duke["roster"], hero_initial_levels=duke["levels"], hero_initial_hp=duke["hp"],
                initial_potions=home["potions"], cities=cities, enemy_capitals=[rival],
                enemy_territory_sources=[dict(footprint=rival["footprint"])],
                starting_land=[p for p, code in cells.items() if code & 7 == 3],
                foreign_land=[p for p, code in cells.items() if code & 7 == 2],
                land_blocked=sorted(cliffs), obstacles=sorted(blocked), terrain=terrain,
                mines=mines, chests=bags, ruins=ruins, merchants=stores, spell_shops=towers,
                reference_enemy_ids=ids, opponent_positions=[a.pop("position") for a in armies],
                enemy_rosters=[a.pop("roster") for a in armies],
                enemy_initial_levels=[a.pop("levels") for a in armies],
                enemy_combat_stats=[[dict(name=n) if n else {} for n,h in zip(a.pop("names"),a["hp"]) if h] for a in armies],
                armies=armies, locations=zones, events=actions, ai=dict(lord="warrior", gold=int(ai["BANK"][1:5]),
                    visible_rows=visibility, profile=params, hire=hire, groups=parties))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--saves", type=Path, default=ROOT/"results/disciples-legions-ai-20261231/saves")
    parser.add_argument("--output", type=Path, default=ROOT/"maps/the_broken_seal.json")
    args = parser.parse_args()
    scenario = build(args.game, args.saves)
    args.output.write_text(json.dumps(scenario, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(args.output, len(scenario["armies"]), "forces")
