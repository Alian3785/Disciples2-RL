"""JAX layout validation and independent device fixtures for Trade Train."""
import json

import numpy as np

import march as m
import simpler_times as st
from simpler_checks import run_checks
import trade_train as tt


CHECKS = ("opening", "static_and_fog", "capital_and_income", "merchant_prices_and_stock",
          "mercenaries_and_limits", "trainer", "victory_any_order", "duke_loss",
          "entry_bonus", "six_personal_battles", "failed_attack")


def verify_board(b):
    data = json.loads(tt.SOURCE.read_bytes())
    if (b.WIDTH, b.HOME, b.CAPITALS, len(b.CITIES), len(b.MINES), len(b.CHESTS),
            len(b.RUINS), len(b.SHOPS), len(b.GROUPS)) != (26,(14,3),1,0,0,0,0,3,8):
        raise ValueError("Invalid Trade Train geography")
    geo = b.geography()
    home = b.cell(b.HOME)
    dist = geo["sg_dist"][0,home]
    if (np.count_nonzero(geo["sg_walk"]) != 541 or np.any(geo["sg_routes"][0,:,home]==255)
            or set(np.flatnonzero(geo["sg_owner"]==1))!={b.cell(p) for p in data["starting_land"]}):
        raise ValueError("Invalid land, blocked cells or service routes")
    for j,key in enumerate(("merchants","mercenaries","trainers"),1):
        y,x = data[key][0]["position"]
        expected = {b.cell((y+a,x+c)) for a,c in ((1,3),(2,3),(3,1),(3,2),(3,3))}
        actual = set(np.flatnonzero(geo["sg_shop"]==j))
        if actual!=expected or any(dist[t]==255 for t in actual):
            raise ValueError(f"Incorrect approaches to {key}: {actual} vs {expected}")
    for i,g in enumerate(b.SOURCE_GROUPS):
        pos = data["opponent_positions"][i]
        if tuple(pos)!=b.PLACES[g] or dist[b.cell(pos)]==255 or b.GROUPS[g]["order"]!=2:
            raise ValueError(f"Invalid target {g}")
        actual = {j:(b.UNITS[k].number,b.UNITS[k].level) for k,j in b.ENEMIES[g]}
        expected = {j:(st.unit_number(k),data["enemy_initial_levels"][i][j])
                    for j,k in enumerate(data["enemy_rosters"][i]) if k}
        if actual!=expected:
            raise ValueError(f"Trade Train formation {g} differs from its source")
    store = data["merchants"][0]
    stock = {**store["potions"], **store["items"]}
    if [q[:2] for q in b.PRICES[:12]]!=[[cost,stock[key]] for key,cost in store["prices"].items()]:
        raise ValueError("Trade Train item cost or availability changed")
    for offer,(cost,qty,k) in zip(data["mercenaries"][0]["roster"], b.PRICES[12:], strict=True):
        key = offer["unit"]
        if (b.UNITS[k].number,b.UNITS[k].level,cost,qty)!=(
                st.unit_number(key),b._data[key]["level"],offer["price"],offer["stock"]):
            raise ValueError(f"Incorrect elite mercenary {key}")
    legal = m.inputs()[1]
    if m.PLANTERS!="none" or len(legal)!=m.STATES or not np.all((0<legal)&(legal<512)):
        raise ValueError("Invalid Trade Train policy masks or planter setting")
    # Only the six-battle fixture uses a veteran formation.
    return np.array([next(k for k,u in enumerate(b.UNITS) if u.number==num and u.level==99)
                     for num in (70,166,172)],np.int32)


def check(g):
    return run_checks(g,"trade_check",CHECKS,verify_board(m.board))
