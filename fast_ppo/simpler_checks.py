"""Structural and device checks for all three CUDA Simpler Times objectives."""
import json
import numpy as np
import march as m
import simpler_times as st
import train

CHECKS = ("opening", "fog", "lose_and_recapture", "boss_identity", "empire_kill",
          "two_layer_sieges", "boss_battle", "territory_and_income", "shops_and_stock",
          "scripted_empire", "planter_switches", "capital_loss", "duke_loss",
          "ruin_rewards", "bag_pickup", "rod_takeover", "dragon_daily_healing")
CAPITAL_CHECKS = ("personal_gate_32_33", "leadership_rewards", "incubus_rewards")


def verify_board(b):
    data = json.loads(st.SOURCE.read_bytes())
    if b.MAP not in st.MAP_NAMES or len(b.SOURCE_GROUPS)!=75 or len(set(b.SOURCE_GROUPS))!=75:
        raise ValueError("Expected the 75 distinct Default formations")
    if (b.WIDTH, b.HOME, len(b.CITIES), len(b.RUINS), len(b.CHESTS), len(b.MINES), len(b.SHOPS)) != (
            50, (28,6), 5, 5, 15, 12, 6):
        raise ValueError("Invalid Simpler Times geography")
    if b.FORT_KEYS[:2]!=[b.GROUPS[b.FIELDS+i]["id"] for i in range(2)] or b.CAPITALS!=2:
        raise ValueError("Invalid capital defenders")
    geo = b.geography()
    tile = b.cell(b.HOME)
    distances = geo["sg_dist"][0, tile]
    routes = geo["sg_routes"][0, :, tile]
    if np.any(routes==255):
        raise ValueError(f"Unreachable location, ruin, shop or mine: {np.flatnonzero(routes==255)}")
    for i, g in enumerate(b.SOURCE_GROUPS):
        pos = data["opponent_positions"][i]
        if tuple(pos)!=b.PLACES[g] or (g<b.RUIN_FIRST and distances[b.cell(pos)]==255):
            raise ValueError(f"Invalid position for formation {i+1}")
        expected = list(data["enemy_rosters"][i])
        if i==30 and b.MAP=="default-blue-dragon":
            expected[1]="g000uu5021"
        actual = [None]*6
        for k, slot in b.ENEMIES[g]:
            u=b.UNITS[k]
            actual[slot]=(u.number,u.level,u.hp)
        if actual!=[(st.unit_number(key),b._data[key]["level"],b._data[key]["max_hp"]) if key else None for key in expected]:
            raise ValueError(f"Formation {i+1} differs from its source")
    for role, count in (("guard",5), ("garrison",3), ("capital",1)):
        defenders = [b.SOURCE_GROUPS[int(j)] for j, r in data["city_defender_roles"].items() if r==role]
        if len(defenders)!=count or any(b.FORT[g]<0 or (g<b.FIELDS)!=(role=="guard") for g in defenders):
            raise ValueError(f"Invalid {role} assignments")
    for kind, positions in data["terrain"].items():
        if any(geo["travel_terrain"][b.cell(p)]!=b.terrain.KINDS.index(kind) for p in positions):
            raise ValueError(f"Lost {kind} terrain")
    for side, key in enumerate(("starting_land","foreign_land"),1):
        if set(np.flatnonzero(geo["sg_owner"]==side))!={b.cell(p) for p in data[key]}:
            raise ValueError(f"Initial land mismatch: {key}")
    if any(distances[b.cell(v["pos"])]==255 for v in b.CHESTS):
        raise ValueError("Unreachable bag")
    if len(m.MAGIC.rows)!=20 or m.MAGIC.trade.bit_count()!=4 or len(b.PRICES)!=25:
        raise ValueError("Invalid spell or product catalogue")
    legal=m.inputs()[1]
    if len(legal)!=m.STATES or not np.all((0<legal)&(legal<512)):
        raise ValueError("Invalid PPO masks")
    gates=[next(i for i,f in enumerate(b.FORTS) if f["gate"]==p) for p in ([34,29],[26,41])]
    goal={"default":-1, "default-blue-dragon":b.SOURCE_GROUPS[30], "default-capital":b.SOURCE_GROUPS[74]}[b.MAP]
    if b.OBJECTIVE!=goal or b.CITY_GOALS!=(gates if goal<0 else []):
        raise ValueError("Wrong victory target")
    # These are high-rank test allies only. Normal reset always starts at level one.
    veterans=[next(k for k,u in enumerate(b.UNITS) if u.number==num and u.level==99) for num in (70,166,172)]
    spec=[*gates,b.IDS.index(st.EDWIN),goal,int(b.MAP!="default-capital"),*veterans]
    if b.MAP=="default-capital":
        if b.PERSONAL_WINS!=33 or m.MIN_WINS!=33 or b.constants()["SG_RANK_PAY"]<=8:
            raise ValueError("Invalid Simpler Times assault rules")
        spec.extend(next((k,flag) for k,options in b.ACADEMY.transitions.items()
                         for flag,nxt in options if nxt==b.ID["incubus"]))
    return np.array(spec,np.int32)


def check(g):
    """Run deterministic fixtures and a batch of both rollout paths, without Adam."""
    names=CHECKS+CAPITAL_CHECKS if m.board.PERSONAL_WINS else CHECKS
    return run_checks(g, "simpler_check", names, verify_board(m.board))


def run_checks(g, kernel, names, spec):
    legal=m.inputs()[1]
    decisions=np.array([int(y).bit_length()-1 for y in legal],np.int32)
    battle=slice(m.NAV,m.NAV+448*16)
    decisions[battle]=[(int(y)&-int(y)).bit_length()-1 for y in legal[battle]]
    out=g.gpu.alloc(4*len(names))
    g.gpu.prepare(kernel,1,len(names),out,g.gpu.upload(decisions),g.gpu.upload(spec))()
    codes=dict(zip(names,map(int,g.gpu.download(out,len(names))),strict=True))
    if any(codes.values()):
        raise RuntimeError(f"{m.OBJECTIVE} fixture failure: {codes}")
    control=g.control(mode=2)
    g.seed.value=g.par.seed
    g.gpu.clear(g.stats,g.stat_bytes)
    g.gpu.clear(g.counts,g.counter_bytes)
    g.gpu.clear(g.moments,g.moment_bytes)
    g.gpu.clear(g.active,g.banks*4)
    if g.nav_policy:
        g.nav_reset()
    g.roll()
    counts=g.gpu.download(g.counts,len(g.counters),np.uint64)
    rollout=train.metrics(counts,g.par.batch,arena=m)
    for run in (control, rollout):
        a=run["totals"]
        if a["illegal"] or a["inert_overflow"] or (m.OBJECTIVE!=m.TRADE and not a["ai_turns"]) or g.step.value:
            raise RuntimeError(f"Invalid {m.OBJECTIVE} simulation")
    keys=("map","battle","wins","illegal","ai_turns","ai_battles","ai_spells","duke_lost","duke_direct",
          "baroness","rods","ai_rods","ai_rod_hires","city_captures","boss_fights","mine_gold")
    def summary(run):
        return dict(episodes=run["episodes"],steps=run["steps"],**{k:run["totals"][k] for k in keys})
    return dict(objective=m.OBJECTIVE, planters=m.PLANTERS, checks=codes, optimizer_updates=g.step.value,
                control=summary(control), rollout=summary(rollout))
