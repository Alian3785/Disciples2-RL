"""Source and on-device regression checks for the one-party S117 adaptation."""
import json
import numpy as np
import march as m
import charmed_child as cc
from simpler_checks import run_checks

CHECKS = ("opening", "messenger_and_day_six", "no_joins", "hill_ambush", "rock_ambush",
          "three_towns_and_recapture", "two_layer_sieges", "city_gifts", "fog",
          "land_and_runes", "scripted_empire", "capital_loss", "guard_loss", "level_cap", "planters")


def verify_board(b):
    data = json.loads(cc.SOURCE.read_bytes())
    forms = json.loads((cc.ROOT / "docs/maps/the_charmed_child/formations.json").read_bytes())["armies"]
    if (b.MAP, b.WIDTH, b.HOME, b.CONTROL, b.MAX_HERO, b.MAX_BUILD, b.MAX_SPELL) != (
            cc.MAP, 50, (7, 41), (0,), 5, 3, 3):
        raise ValueError("Unexpected S117 start")
    if (len(b.CITIES), len(b.RUINS), len(b.MINES), len(b.SHOPS), len(b.CHESTS), len(b.PRICES)) != (6,4,11,3,17,12):
        raise ValueError("Invalid S117 sites")
    if (len(b.SOURCE_GROUPS), len(b.EVENTS), b.CITY_GOALS) != (71,7,[4,5,6]):
        raise ValueError("Invalid armies or objectives")
    if any(v["kind"] in (1, 4) for e in b.EVENTS for v in e["effects"]):
        raise ValueError("Player reinforcements are disabled")
    if sum(g["owner"] == 2 for g in b.GROUPS[:b.FIELDS]) != 5 or sum(
            g["order"] == 3 and not g["owner"] for g in b.GROUPS[:b.FIELDS]) != 10:
        raise ValueError("Wrong number of Imperial stacks or patrols")
    geo = b.geography()
    home = b.cell(b.HOME)
    dist = geo["sg_dist"][0, home]
    if np.any(geo["sg_routes"][0,:,home] == 255) or any(dist[b.cell(c["pos"])] == 255 for c in b.CHESTS):
        raise ValueError("Unreachable S117 site")
    for i, g in enumerate(b.SOURCE_GROUPS):
        form = forms[str(i+1)]
        row = [None]*6
        for k, slot in b.ENEMIES[g]:
            u = b.UNITS[k]
            row[slot] = [f"G000UU{u.number:04d}", u.level]
        if (form["source_id"][4:].upper() != b.IDS[g] or form["slots"] != row
                or b.PLACES[g] != tuple(data["opponent_positions"][i])
                or (g < b.RUIN_FIRST and dist[b.cell(b.PLACES[g])] == 255)):
            raise ValueError(f"S117 formation {i+1} mismatch")
    for side, key in enumerate(("starting_land","foreign_land"), 1):
        if set(np.flatnonzero(geo["sg_owner"] == side)) != {b.cell(p) for p in data[key]}:
            raise ValueError(key)
    for terrain, cells in data["terrain"].items():
        if any(geo["travel_terrain"][b.cell(p)] != b.terrain.KINDS.index(terrain) for p in cells):
            raise ValueError(terrain)
    if not all(b.ACADEMY.buildings[j]["level"] <= 3 for j in range(len(b.ACADEMY.buildings)) if b.BUILD >> j & 1):
        raise ValueError("Unavailable Clan buildings")
    if m.MAGIC.primary != 3 or len(m.MAGIC.rows) != 14 or max(v["level"] for v in m.MAGIC.rows) != 3:
        raise ValueError("Incorrect Clan spell book")
    legal = m.inputs()[1]
    if len(legal) != m.STATES or not np.all((0 < legal) & (legal < 512)):
        raise ValueError("Invalid PPO masks")
    return np.array([b.IDS.index(k) for k in ("KC002D","KC002C","KC0004","KC0006","KC0000","KC000C","KC0009")]
                    + [b.LOC.index(k) for k in ("LO0003","LO0002")], np.int32)


def check(g):
    return run_checks(g, "charmed_check", CHECKS, verify_board(m.board))
