"""Extract the six remaining Legions scenarios from the user's installed campaign DBFs.

Run from the checkout. The result contains gameplay data, not game scripts, text
boxes, media or saved player actions. No installation is needed for training.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "fast_ppo"), str(ROOT)]
from scripts.inspect_unit_sources import dbf
from scripts.extract_land import decode_block, rows_of
from scripts.extract_salty_dungeon import DEFAULT_GAME
from saga_rules import CONTROLLERS, MAP_DIR, NAMES, TITLES, GOALS, RACES, SIDES, scenario
import march_roster as roster
from march_equipment import ITEMS
from stoix.envs.number_grid_potion_catalog import POTIONS

ITEM_KEYS = {p["game_id"].upper(): p["key"] for p in (*POTIONS, *ITEMS.values()) if p["game_id"]}
NULL = "G000000000"


def key(ref):
    return "" if not ref or ref == NULL else ref[4:].upper()


def xy(row, x=0, y=0):
    return [int(row["POS_Y"]) + 1 + y, int(row["POS_X"]) + 1 + x]


def footprint(row, w, h):
    return {tuple(xy(row, x, y)) for x in range(w) for y in range(h)}


def gid(num):
    return int(num[-4:])


def item(obj):
    if not obj or obj == NULL or obj.upper().startswith(("G000IG5", "G000IG6")):
        return None
    return ITEM_KEYS[obj.upper()]


def modified(value, percent):
    return value + (1 if percent > 0 else -1) * (value * abs(percent) // 100)


class Tables:
    def __init__(self, path):
        self.path = Path(path)
        self.files = {}

    def table(self, name):
        digest, result = self._read(name)
        self.files[name] = digest
        return result

    @lru_cache(None)
    def _read(self, name):
        path = self.path / ((name if "/" in name else "Scens/" + name) + ".dbf")
        return hashlib.sha256(path.read_bytes()).hexdigest(), dbf(path, encoding="cp866")


def read_groups(rows, gates, players, stock, title, controllers=()):
    """Translate original six-position layouts, including double-width units."""
    mods = defaultdict(list)
    for r in rows("SUnitM"):
        mods[r["UNIT_ID"]].append(gid(r["MODIF_ID"]))
    for r in rows("SStkTemM"):
        mods[r["TEMPLAT_ID"], int(r["UNIT_POS"])].append(gid(r["MODIF_ID"]))
    units = {r["UNIT_ID"]:r for r in rows("SUnit")}
    stacks = {r["STACK_ID"]:r for r in rows("SStack")}
    groups = []
    for form in (*rows("SUGroup"), *rows("SStkTemp")):
        template = "ID" in form
        name = form["ID" if template else "GROUP_ID"]
        a = form if template else stacks.get(name)
        fort = gates.get(a["INSIDE"] if a and not template else name)
        cells, seen = [], set()
        for pos in range(6):
            idx = int(form[f"POS_{pos}"])
            if idx<0 or idx in seen:
                continue
            seen.add(idx)
            ref = form[f"UNIT_{idx}"]
            u = None if template else units[ref]
            num = gid(ref if template else u["TYPE"])
            meta = roster.source(num)
            level = int(form[f"UNIT_{idx}_LVL"] if template else u["LEVEL"])
            lead = bool(a) and (ref==a["LEADER"] if template else ref==a["LEADER_ID"])
            mod = mods[(name,pos) if template else ref]
            row = dict(type=num,level=level,slot=pos//2+3*(pos%2),lead=lead,mods=mod)
            if u:
                row.update(hp=int(u["HP"]), xp=int(u["XP"]))
            if lead:
                row["name"] = title(name if template else ref) or meta["name"]
            cells.append(row)
        if not cells:
            if a or not fort:
                raise ValueError(name)
            continue
        if a and sum(v["lead"] for v in cells)!=1:
            raise ValueError(f"{name} has no unique leader")
        lead = next((v for v in cells if v["lead"]),cells[0])
        pos = fort["gate"] if fort else (None if template else xy(a))
        profile = roster.source(lead["type"])["game_data"]
        move, sight, cap = (int(profile[k] or 0) for k in ("MOVE","SCOUT","LEADERSHIP"))
        for mod in lead["mods"]:
            if mod==9034:
                move=modified(move,-10)
            cap += int(mod==9031)-int(mod==9032)
        direct = key(name) in controllers
        if direct:
            owner_name = {70:"Герцог",6001:"Бетрезен",6011:"Астерот",5122:"Гуркенаш"}
            lead["name"]=owner_name.get(lead["type"],lead["name"])
        groups.append(dict(id=key(name), owner=players[a["OWNER"]] if a else fort["owner"],
            name=lead.get("name") or fort["name"], units=sorted(cells,key=lambda x:x["slot"]), pos=pos,
            fort=key(a["INSIDE"]) if a and not template else "",
            order=int(a["ORDER"]) if a else 2, target=key(a["ORDER_TARG"]) if a else "",
            move=move, sight=sight, leadership=cap, water=profile["WATER_ONLY"]=="T",
            flying=profile["UNIT_ID"].lower() in roster.FLYING_HERO_IDS or lead["type"] in (6011,5122,5370,5368,5258,6002),
            items=dict(stock[name]) if a else {}))
    return groups


def build(tables, mission):
    # A preceding mission with a mercenary camp must not change the
    # fingerprint of a scenario which never reads the mercenary DBF.
    tables.files.clear()
    n = mission - 1
    sid = f"S10{n}"
    if sid + "SC0000" not in {r["SCEN_ID"] for r in tables.table("Campaign/CScen") if r["CAMP_ID"] == "C000CC0004"}:
        raise ValueError(f"{sid} is not part of C000CC0004")

    @lru_cache(None)
    def rows(name):
        return [v for v in tables.table(name) if v["NO_SCEN"].upper() == sid + "SC0000"]

    info, = rows("SInfo")
    size = int(info["MAP_SIZE"])
    texts = {(r["ID_OBJECT"], r["ID_STRING"]): r["TEXT"] for r in rows("Tscen") if r["SEQ_NUM"] == "0"}
    classes = {r["OBJ_ID"]: r["WHAT"] for r in rows("SObjMap")}
    players = {r["PLAYER_ID"]: RACES[r["RACE_ID"]] for r in rows("SPlayer")}
    players.update({r["SUBRACE_ID"]: players[r["PLAYER_ID"]] for r in rows("SSubRace")})
    economy = {players[r["PLAYER_ID"]]: int(r["BANK"][1:5]) for r in rows("SPlayer")}
    lord_types = {v["ID"]:v["TEXT"] for v in tables.table("Globals/LLord")}
    lord_class = {v["LORD_ID"].upper():lord_types[v["CATEGORY"]] for v in tables.table("Globals/GLord")}
    # Unowned neutral parties have no faction bonuses.
    warriors = sorted({players[v["PLAYER_ID"]] for v in rows("SPlayer")
                       if players[v["PLAYER_ID"]] and lord_class[v["LORD_ID"].upper()]=="L_WARRIOR"})
    obj = {r["ITEM_ID"]: item(r["ITEM_TYPE"]) for r in rows("SItem")}
    stock = defaultdict(Counter)
    for r in rows("SInventr"):
        if k := obj[r["ITEM_ID"]]:
            stock[r["INV_ID"]][k] += 1
    def title(ref):
        return next((texts[ref, k] for k in ("NAME_TXT","TXT_TITLE","TITLE") if texts.get((ref,k))), "")

    terrain = rows_of([(r["BLOCKID"], decode_block(r["BLOCKDATA"])) for r in rows("SMapBlck")], size)
    hard, mountains, forts, ruins, gates, decorations = set(), set(), [], [], {}, []
    marks = {r["LMARK_ID"].upper(): r for r in tables.table("Globals/GLmark")}
    for y, line in enumerate(terrain, 1):
        for x, code in enumerate(line, 1):
            if (code >> 3) & 7 == 4:
                mountains.add((y,x))
    for r in rows("SLmark"):
        mark = marks[r["TYPE"]]
        w, h = int(mark["CX"]), int(mark["CY"])
        hard |= footprint(r,w,h)
        decorations.append([key(r["LMARK_ID"]), *xy(r), h, w, int(mark["MOUNTAIN"]=="T")])
    for r in rows("SFort"):
        name = r["CITY_ID"]
        capital = classes[name] == ".?AVCCapital@@"
        span = 5 if capital else 4
        gate = xy(r,4,2) if capital else xy(r,3,3)
        hard |= footprint(r, span, span)
        f = dict(id=key(name), name=title(name), gate=gate, pos=xy(r), capital=capital, owner=players[r["OWNER"]],
                 level=int(r["SIZE"] or 0), items=dict(stock[name]))
        gates[name] = f
        forts.append(f)
    for r in rows("SRuin"):
        name = r["RUIN_ID"]
        prize = item(r["ITEM"])
        f = dict(id=key(name), name=title(name), pos=xy(r), gate=xy(r,1,2), gold=int(r["CASH"][1:5]),
                 items={prize:1} if prize else {}, owner=0)
        hard |= footprint(r,3,3)
        gates[name]=f
        ruins.append(f)
    for f in forts:
        hard.discard(tuple(f["gate"]))
        mountains.discard(tuple(f["gate"]))
    shops = []
    spells = {v["SPELL_ID"].upper():v for v in tables.table("Globals/GSpells")}
    items = {v["ITEM_ID"].upper():v for v in tables.table("Globals/GItem")}
    for r in rows("SSite"):
        name = r["SITE_ID"]
        kind = classes[name].removeprefix(".?AVCMidSite").removesuffix("@@").lower()
        hard |= footprint(r,3,3)
        goods = []
        if kind == "merchant":
            goods = [[item(a["ITEM_ID"]), int(a["ITEM_COUNT"]), int(items[a["ITEM_ID"]]["VALUE"][1:5])]
                     for a in rows("SMerch") if a["SITE_ID"] == name and item(a["ITEM_ID"])]
        elif kind == "mage":
            goods = [[a["SPELL_ID"].lower(),1,int(spells[a["SPELL_ID"]]["BUY_C"][1:5])]
                     for a in rows("SMage") if a["SITE_ID"]==name]
        elif kind == "mercs":
            goods = [[gid(a["UNIT_ID"]),int(a["UNIT_LEVEL"]),int(a["UNIT_UNIQ"]=="T")]
                     for a in rows("SMercs") if a["SITE_ID"]==name]
        elif kind != "trainer":
            raise ValueError(kind)
        shops.append(dict(id=key(name),kind=kind,name=title(name),pos=xy(r),goods=goods))
    mines = [dict(pos=xy(r), resource=int(r["RESOURCE"])) for r in rows("SCrys")]
    hard.update(tuple(m["pos"]) for m in mines)
    bags = [dict(id=key(r["BAG_ID"]),pos=xy(r),items=dict(stock[r["BAG_ID"]])) for r in rows("SBag")
            if stock[r["BAG_ID"]]]
    groups = read_groups(rows, gates, players, stock, title, CONTROLLERS[n])
    locs = {key(v["LOC_ID"]): [*xy(v),int(v["RADIUS"])] for v in rows("SLoc")}
    events = []
    for e in sorted(rows("SEvent"), key=lambda v:(int(v["ORDER"]),v["ID"])):
        event = key(e["ID"])
        def args(table, event_id=e["ID"]):
            return sorted((v for v in rows(table) if v["ID"]==event_id),key=lambda v:int(v["NUM"] or 0))
        conditions, effects = [], []
        if not any(int(v["CATEGORY"]) not in (11,12,16,17) for v in args("SEvEffec")):
            continue
        for c in args("SEvCond"):
            k=int(c["CATEGORY"])
            if k in (8,9):
                continue
            assert k in (0,2,4,5,14,16,17) and not int(c["MISC_INT"] or 0)
            conditions.append(dict(kind=k,period=int(c["FREQUENCY"] or 0),loc=key(c["ID_LOC"]),
                                   obj=key(c["ID_STACK"] or c["ID_CITY"]), item=item(c["TYPE_ITEM"])))
        for v in args("SEvEffec"):
            k=int(v["CATEGORY"])
            if k in (11,12,16,17):
                continue
            assert k in (0,1,2,3,4,5,6,7,9,10,13,14,15,18,19,20)
            effects.append(dict(kind=k, obj=key(v["ID_STACK"] or v["ID_STKTEMP"] or v["ID_LMARK"]),
                                loc=key(v["ID_LOC"]), player=players.get(v["ID_PLAYER1"],-1),
                                spell=gid(v["TYPE_SPELL"]) if v["TYPE_SPELL"] else 0,
                                event=key(v["ID_EVENT"]), value=v["ENABLE"]=="T" or v["WIN_SCEN"]=="T",
                                order=int(v["ORDER"] or 0), target=key(v["ORDER_TARG"]), item=item(v["TYPE_ITEM"])))
        # Without diplomacy, bind the three Imperial reinforcements to Unlluven
        # directly. Keep the independent victory for escorting Bethrezen.
        if mission==3 and event=="EV000D":
            conditions=[dict(kind=4,period=0,loc="",obj="FT0004",item=None)]
        if not effects or not conditions:
            continue
        if int(e["CHANCE"])!=100:
            raise ValueError(f"{event} requires a chance roll")
        events.append(dict(id=event, enabled=e["ENABLED"]=="T", once=e["OCCUR_ONCE"]=="T",
                           players=[i for i,k in enumerate(SIDES) if e[k]=="T"],
                           conditions=conditions,effects=effects))
    inactive={v["id"] for v in events if not v["enabled"]}
    if inactive-{a["event"] for v in events for a in v["effects"] if a["kind"]==7}:
        raise ValueError(inactive)
    if not set(CONTROLLERS[n]).issubset({g["id"] for g in groups}):
        raise ValueError("Missing controlled party")
    if len(events)!=(11,15,8,10,16,14,22)[n]:
        raise ValueError((sid,len(events)))
    return dict(id=sid,name=NAMES[n],mission=mission,title=TITLES[n],original=info["NAME"],goal=GOALS[n],
        size=size+2, max_hero=int(info["MAX_LEADER"]), max_spell=int(info["MAX_SPELL"]),
        max_build=int(info["MAX_UNIT"]), max_city=int(info["MAX_CITY"]), bank=economy, warriors=warriors,
        terrain=[[v&63 for v in line] for line in terrain], roads=[xy(r) for r in rows("SRoad")],
        obstacles=sorted(hard), mountains=sorted(mountains-hard), landmarks=decorations,
        controllers=CONTROLLERS[n], groups=groups, forts=forts, ruins=ruins, shops=shops,
        mines=mines, bags=bags, locations=locs, events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, default=DEFAULT_GAME)
    parser.add_argument("--output", type=Path, default=MAP_DIR)
    parser.add_argument("--mission",type=scenario,nargs="+",default=range(2,8))
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    tables = Tables(args.game)
    for i in args.mission:
        value = build(tables,i)
        value["source_sha256"] = hashlib.sha256(json.dumps(tables.files,sort_keys=True).encode()).hexdigest()
        path=args.output / (value["name"] + ".json")
        path.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8")
        print(value["id"],value["title"],len(value["groups"]),"armies",len(value["events"]),"events",path)


if __name__=="__main__":
    main()
