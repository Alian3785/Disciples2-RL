"""Compile the S117 additions to the JAX map from the local campaign tables."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "fast_ppo")]
from scripts.build_legions_saga import DEFAULT_GAME, Tables, item, key, read_groups, xy

OUTPUT = ROOT / "fast_ppo/maps/the_charmed_child.s117.json"


def events(rows, players):
    result = []
    for e in sorted(rows("SEvent"), key=lambda v: (int(v["ORDER"]), v["ID"])):
        event = key(e["ID"])
        # One player party only. No Uther, no giant transfer and no
        # alternate ending or reveals conditional on Uther's presence.
        if event in {"EV0000", "EV001A", "EV001C", "EV0032", "EV0034"}:
            continue
        def args(table, event_id=e["ID"]):
            return sorted((v for v in rows(table) if v["ID"] == event_id), key=lambda v: int(v["NUM"] or 0))
        effects = []
        for v in args("SEvEffec"):
            k = int(v["CATEGORY"])
            if k in (11, 12, 17):  # presentation
                continue
            if k not in (0, 6, 9, 10, 13, 19, 20):
                raise ValueError((event, k))
            obj = key(v["ID_STACK"] or v["ID_STKTEMP"])
            gift = None
            if k in (9, 19):
                gift = "idun_rune" if v["TYPE_ITEM"] == "G000IG7109" else item(v["TYPE_ITEM"])
                if not gift:  # no staff inventory in March
                    continue
            effects.append(dict(kind=k, obj=obj, loc=key(v["ID_LOC"]), player=players.get(v["ID_PLAYER1"], -1),
                                event=key(v["ID_EVENT"]), value=v["ENABLE"] == "T" or v["WIN_SCEN"] == "T",
                                order=0, target="", spell=0, item=gift))
        if not effects:
            continue
        if e["DWARF"] != "T" or int(e["CHANCE"]) != 100 or e["OCCUR_ONCE"] != "T":
            raise ValueError(event)
        conditions = []
        sides = [1]
        for c in args("SEvCond"):
            k = int(c["CATEGORY"])
            obj = key(c["ID_STACK"] or c["ID_CITY"])
            if k not in (0, 2, 4):
                raise ValueError((event, k))
            conditions.append(dict(kind=k, loc=key(c["ID_LOC"]), obj=obj, item=None, period=int(c["FREQUENCY"] or 0)))
        result.append(dict(id=event, enabled=e["ENABLED"] == "T", once=True, players=sides,
                           conditions=conditions, effects=effects))
    if {v["id"] for v in result} != {"EV0002", "EV0003", "EV0004", "EV0005", "EV0008", "EV001D", "EV001E"}:
        raise ValueError([e["id"] for e in result])
    return result


def build(game):
    tables = Tables(game)
    @lru_cache(None)
    def rows(name):
        return [v for v in tables.table(name) if v["NO_SCEN"].upper() == "S117SC0000"]
    data = json.loads((ROOT / "maps/the_charmed_child.json").read_bytes())
    army = json.loads((ROOT / "docs/maps/the_charmed_child/formations.json").read_bytes())["armies"]
    refs = [key(army[str(j)]["source_id"]) for j in data["reference_enemy_ids"]]
    players = {r["PLAYER_ID"]: {"G000RR0004": 0, "G000RR0001": 1, "G000RR0000": 2}[r["RACE_ID"]]
               for r in rows("SPlayer")}
    players.update({r["SUBRACE_ID"]: players[r["PLAYER_ID"]] for r in rows("SSubRace")})
    gates = {r["CITY_ID"]: dict(name=key(r["CITY_ID"]), owner=players[r["OWNER"]], gate=xy(r))
             for r in rows("SFort")}
    gates.update({r["RUIN_ID"]: dict(name=key(r["RUIN_ID"]), owner=0, gate=xy(r)) for r in rows("SRuin")})
    groups = read_groups(rows, gates, players, defaultdict(Counter), lambda _: "")
    by_id = {g["id"]: g for g in groups}
    if set(refs) != {k for k in by_id if not k.startswith("TM")} - {"FT0001", "KC0001"}:
        raise ValueError("S117 formation list changed")
    result = []
    for ref, i in zip(refs, data["reference_enemy_ids"], strict=True):
        g = by_id[ref]
        slots = [None] * 6
        for u in g["units"]:
            slots[u["slot"]] = [f"G000UU{u['type']:04d}", u["level"]]
        if slots != army[str(i)]["slots"]:
            raise ValueError((ref, slots, army[str(i)]["slots"]))
        # Positions and inventories are taken from the runtime map.
        if not g["fort"] and ref.startswith("KC") and g["pos"] != data["opponent_positions"][i-1]:
            raise ValueError((ref, g["pos"], data["opponent_positions"][i-1]))
        result.append(g)
    for g in result:
        for field in ("pos", "items", "name"):
            g.pop(field)
        for u in g["units"]:
            u.pop("name", None)
        if g["id"].startswith(("RU", "FT")):
            g["move"] = 0
    info, = rows("SInfo")
    empire, = [r for r in rows("SPlayer") if players[r["PLAYER_ID"]] == 2]
    commands = events(rows, players)
    needed = {a["loc"] for e in commands for a in e["conditions"] + e["effects"] if a["loc"]}
    locs = {key(v["LOC_ID"]): [*xy(v), int(v["RADIUS"])] for v in rows("SLoc") if key(v["LOC_ID"]) in needed}
    value = dict(scenario=data["scenario_id"], max_hero=int(info["MAX_LEADER"]), max_spell=int(info["MAX_SPELL"]),
                 max_build=int(info["MAX_UNIT"]), max_city=int(info["MAX_CITY"]), empire_gold=int(empire["BANK"][1:5]),
                 groups=result, locations=locs, events=commands)
    value["source_sha256"] = hashlib.sha256(json.dumps(tables.files, sort_keys=True).encode()).hexdigest()
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, default=DEFAULT_GAME)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    value = build(args.game)
    if args.check:
        if value != json.loads(args.output.read_bytes()):
            raise SystemExit("S117 supplement differs from local tables")
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"S117: {len(value['groups'])} formations, {len(value['events'])} events")


if __name__ == "__main__":
    main()
