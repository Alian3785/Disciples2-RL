"""Build the interactive, offline-capable 80-encounter site from the recorded holdout."""
from __future__ import annotations

import base64
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

import numpy as np

import argparse
import march as arena
import march_map as board
from replay80 import cached, ROOT, RUN

SITE = ROOT / "march-site" / "dist"
RESULTS = ROOT / "results"
FOLDER = ROOT / "runs" / RUN
REFERENCE = None


def unpack(v, bits, count=6):
    return [(v >> (bits * i)) & ((1 << bits) - 1) for i in range(count)]


def signed(v):
    return v - (1 << 32) if v >= (1 << 31) else v


def decode(raw):
    """Preserve exactly one index per network call, including submenu/skip actions."""
    events, choices, states = [], [], {}
    masks = arena.action_mask()
    x = arena.features()
    words = raw["moves"].view(np.int32).tolist()
    mp, wins = board.ACADEMY.movement, 0
    rows = raw["rows"].tolist()
    for offset, row in enumerate(rows):
        meta = row[0]
        kind, day, pos, step = meta & 255, (meta >> 8) & 4095, (meta >> 20) & 4095, meta >> 32
        a, b = [signed(v) for v in unpack(row[5], 32, 2)]
        if kind == 24:
            reward = words[step-1] >> 20
            choices.append([a, b, reward, len(events)])
            if a not in states:
                bank = bisect_right(arena.PHASES, a)-1
                values = [round(float(z), 6) for z in x[a]]
                probs = {int(j): float(f"{raw['probs'][step-1,j]:.8g}") for j in np.flatnonzero(masks[a])}
                states[a] = [bank, values, probs]
            # A menu selection that directly changes the world has its own event.
            # Only add a frame if the decision would otherwise be invisible.
            if rows[offset+1][0] & 255 != 24 and not (a < arena.GOAL and b == 8):
                continue
            if a < arena.GOAL and b == 8:
                # The simulator uses 35 for a warrior taking wolf form.
                kind, mp = 36, 0
            status, combat, other = events[-1][8:16], events[-1][16], events[-1][17:]
        else:
            codes = unpack(row[1],16,3) + unpack(row[16],16,3)
            hp = unpack(row[2],16,3) + unpack(row[17],16,3)
            xp = unpack(row[3], 16, 3) + unpack(row[4], 16, 3)
            gold = row[8] >> 48
            bags = (row[10] >> 24) & 255
            inv, effects, stock = unpack(row[8], 4, 11), unpack(row[9], 8), unpack(row[10] >> 2, 4, 5)
            other = [unpack(row[9]>>48,4,2), (row[10]>>32)&((1<<22)-1), (row[10]>>54)&1, (row[10]>>55)&1]
            status = [gold, bags, inv, stock, codes, hp, xp, effects]
            if kind == 7:
                mp = a
            if kind == 15:
                mp = b
            if kind == 9:
                hero = next(j for j,k in enumerate(codes) if board.UNITS[k].base == board.ACADEMY.hero)
                level = board.UNITS[codes[hero]].level
                maximum = board.ACADEMY.movement + (level - 1 + 4*(level >= 2) if hp[hero] else 0)
                mp = max(0, mp - (maximum+1)//2)
            if kind == 16 and b == 1:
                wins += 1
            combat = None
            if row[11]:
                foes = unpack(row[11], 10)
                slots = unpack(row[12], 4)
                enemy_hp = unpack(row[6], 10)
                flags = unpack(row[12] >> 32, 8, 4)
                forms = unpack(row[13],16,3) + unpack(row[20],16,3)
                ally_flags = unpack(row[14], 8, 8)
                combat = [foes, slots, enemy_hp, *flags, forms, *ally_flags,
                          *unpack(row[20]>>48,8,2),unpack(row[21],8),unpack(row[22],8),unpack(row[23],8)]
            if kind == 8 and events and events[-1][16]:
                # The last combat log precedes the XP loop. The party's form
                # changes one slot at a time while the defeated foes stay put.
                combat = events[-1][16].copy()
                combat[7] = codes.copy()
        events.append([kind, a, b, day, pos, mp, step, wins, *status, combat, *other])
    if len(choices) != len(words) or any(events[event][6] != j+1 for j, (*_,event) in enumerate(choices)):
        raise ValueError("A decision is missing from the timeline")
    for k, event in enumerate(events):
        codes, hp = event[12:14]
        forms = event[16][7] if event[16] else codes
        if any(value > board.UNITS[form].hp for form, value in zip(forms, hp)):
            raise ValueError(f"Health and portrait disagree at frame {k}")
        if event[0] == 8:
            slot, new = event[1:3]
            if (forms[slot] != new or codes[slot] != new or hp[slot] != board.UNITS[new].hp
                    or event[14][slot] != 0 or events[k-1][12][slot] == new):
                raise ValueError(f"Incorrect promotion at frame {k}")
    return events, choices, states


def account(events, choices):
    """Break down the exact per-decision reward that PPO would have received."""
    counters = Counter()
    distance = board.geography()["distance"]
    target = None
    promotions = 0
    active_foe = -1
    peak = 0
    guardian = arena.OBJECTIVE == "mizrael"
    for j, (s, a, amount, t) in enumerate(choices):
        delta = Counter()
        if (arena.NAV <= s < arena.EQUIP or arena.COPY <= s < arena.CAPITAL
            or arena.SLOT + 448*9 <= s < arena.HIRE):
            delta["battle"] = -2
        else:
            delta["map"] = -1
        end = choices[j+1][3] if j+1 < len(choices) else len(events)
        for k in range(t, end):
            e, old = events[k], events[k-1]
            kind, actor, result = e[:3]
            if kind == 1:
                served = {1: (8, 9, 10), 2: range(12,21), 3: range(12,21), 4: (), 5: (22,23), 6: (25,26,27,28,31), 7: (25,26,27,28,31)}
                if board.FACTION == "legions":
                    applies = any(unit in served[actor] for unit in old[12])
                else:
                    applies = any(board.ACADEMY.line[board.UNITS[k].base] == actor and
                                  board.TRANSITIONS.get(k) for k in old[12])
                if applies:
                    delta["building"] += 48
            elif kind == 2:
                target = result
            elif kind == 4:
                delta["hire"] += 768
            elif kind == 6:
                delta["chest"] += 96*(actor & ~4).bit_count()
                delta["claw"] += 512*bool(actor & 4)
            elif kind == 7:
                delta["night"] -= 4
            elif kind == 8:
                promotions += 1
                if not guardian or (active_foe != board.MIZRAEL and promotions <= 24):
                    delta["level"] += 56
            elif kind == 9:
                active_foe = actor
                hurt = (s >> 8) & 3
                if hurt >= 2:
                    delta["injury"] -= 128 if hurt == 3 else 64
            elif kind in (12,22,32):
                delta["death"] -= 96*sum(h > 0 and not v for h,v in zip(old[13], e[13]))
            elif kind == 15:
                delta["distance"] -= 5*(1+int(distance[target,e[4]])-int(distance[target,old[4]]))
            elif kind == 16:
                if guardian and actor == board.MIZRAEL and result <= 0:
                    hp = board.UNITS[board.ID[board.GUARDIAN_KEY]].hp
                    damage = hp - old[16][2][0]
                    delta["damage"] += 256*max(0, damage-peak)//hp
                    peak = max(peak,damage)
                if result == 1:
                    if guardian:
                        if actor == board.MIZRAEL:
                            delta["guardian"] += 1536
                        elif e[7] <= 24:
                            delta["victory"] += 96 if e[7] <= 16 else 32
                    else:
                        delta["victory"] += 256
                        if e[7] == len(board.ENEMIES):
                            delta["clear"] += 1024
                elif result == 0:
                    delta["retreat"] -= 128
                else:
                    delta["wipe"] -= 256 if result == -1 else 0
            elif kind == 10 and actor == 75:
                delta["cap"] -= 256
        if sum(delta.values()) != amount:
            raise ValueError(f"Reward mismatch at decision {j+1}, state {s}, frame {t}: {delta} != {amount}")
        extra = {k:v for k,v in delta.items() if v and k not in ("battle","map")}
        if extra:
            choices[j].append(extra)
        counters.update(delta)
    return dict(counters)

def episode_summary(events, stats):
    order = [e[1] for e in events if e[0] == 16 and e[2] == 1]
    if arena.OBJECTIVE == "mizrael":
        if (not order or order[-1] != board.MIZRAEL or len(set(order)) != len(order)
            or len(order) != stats["defeated"] or stats["mizrael_wins"] != 1
            or events[-2][:3] != [16,board.MIZRAEL,1] or events[-1][0:2] != [17,1]):
            raise ValueError("The route must end immediately on the guardian victory")
    elif sorted(order) != list(range(len(board.ENEMIES))):
        raise ValueError("Missing or repeated victory")
    starts = [i for i,e in enumerate(events) if e[0] == 9 and e[1] == board.MIZRAEL]
    start = starts[-1]
    last = next(i for i in range(start,len(events)) if events[i][0] == 16)
    damage, periodic = [0]*6, 0
    skipped, attacks, rounds = [], [], []
    for i in range(start+1, last):
        e, p = events[i], events[i-1]
        if e[0] == 11:
            damage[e[1]] += p[16][2][0]-e[16][2][0]
        if e[0] == 28:
            periodic += p[16][2][0]-e[16][2][0]
        if e[0] == 25:
            skipped.append(i)
        if e[0] == 12:
            attacks.append(i)
        if e[0] == 10:
            rounds.append(i)
    counts = Counter(e[0] for e in events)
    if (sum(damage)+periodic != board.UNITS[board.ID[board.GUARDIAN_KEY]].hp or counts[9] != stats["battle_count"]
        or sum(e[0]==10 for j in starts for e in events[j:next(i for i in range(j,len(events)) if events[i][0]==16)]) != stats["mizrael_rounds"] or counts[8] != stats["upgrades"]
        or counts[18] != stats["purchases"] or counts[4] != stats["hires"]
        or counts[30] != sum(stats["combat_"+k] for k in ("50","100","200","life"))
        or counts[29]!=stats["equipped"] or counts[31]!=stats["ruin0"]+stats["ruin1"]
        or counts[7] != stats["nights"] or sum(events[-1][13]) != stats["hp"]
        or events[-1][8] != 400 + 100*stats["nights"] + stats["ruin_income"] - stats["spent"]
        or events[-1][7] != stats["defeated"] or events[-1][6] != stats["map"] + stats["battle"]):
        raise ValueError("Replay does not match the saved counters")
    # Each bottle can appear in at most one occupied hand. Reservations stay
    # inside the inventory until the combat event actually consumes them.
    for t,e in enumerate(events):
        if any(e[17].count(k+1)>v for k,v in enumerate(e[10])):
            raise ValueError(f"Oversubscribed inventory at {t}")
        if e[0]==30:
            hand,item=e[1]&1,e[1]>>8
            if (events[t-1][17][hand]!=item or e[17][hand] or
                events[t-1][10][item-1]!=e[10][item-1]+1):
                raise ValueError(f"Bad combat potion at {t}")
    return dict(attempts=starts,damage=damage,periodic=periodic, skipped=skipped, attacks=attacks, rounds=rounds, start=start, end=last)

def reference_controls(folder, duration):
    """Same map, earlier objective. Retain the common boss metric, not its clear rate."""
    if folder is None:
        return None
    samples = []
    with (folder / "curve.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            point = json.loads(line)
            if point.get("phase") != "control" or point["elapsed"] > duration:
                continue
            row = [round(point["elapsed"], 3)]
            for mode in ("greedy", "sampled"):
                row.extend(round(point[mode][k], 7) for k in ("beat_mizrael", "reached_mizrael", "mizrael_entry", "mizrael_damage"))
            samples.append(row)
    if not samples:
        raise ValueError(f"No reference measurements under {folder}")
    return dict(name=folder.name, samples=samples)


def training(report):
    curve_fields = (
        "win_rate", "beat_mizrael", "reached_mizrael", "cleared_others", "fights_won",
        "loss_rate", "upgrades", "combat_potions", "deaths", "hires", "nights",
    )

    def rates(row):
        return [round(row[k], 7) for k in curve_fields]

    curve, contact = [], []
    for line in (FOLDER/"curve.jsonl").read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        if p["phase"] != "control":
            continue
        control_size = p["greedy"]["episodes"]
        curve.append([round(p["elapsed"], 3), *rates(p["greedy"]), *rates(p["sampled"])])
        contact.append([round(p[v][k], 4) for v in ("greedy", "sampled")
                        for k in ("mizrael_entry", "mizrael_damage")])
    if len(curve) != report["controls"]:
        raise ValueError("Missing controls")
    fields = ("episodes","wins","win_rate","beat_mizrael","reached_mizrael","cleared_others",
              "win_given_visit","mizrael_protected_pair","wipe_count","timeout_count","upgrades","nights")
    final = {k:{field:report["holdout"][k][field] for field in fields} for k in ("greedy","sampled")}
    stages = report["stage_changes"].copy()
    for k in ("first_win","first80","first90"):
        if report[k]: stages[k] = report[k]["elapsed"]
    return dict(curve=curve, final=final, stages=stages, metrics=report["metrics"], device=report["device"],
                objective=report["mission"].get("objective","clear"), duration=report["budget"],
                mission=report["mission"], contact=contact, controlEpisodes=control_size,
                reference=reference_controls(REFERENCE, report["budget"]),
                initialization=report.get("initialization"),firstGreedy=report.get("first_win_greedy"),
                firstSampled=report.get("first_win_sampled"), windows=report.get("windows",[]),
                count=report["generations"], seed=report["seed"], trials=len(report["initial_seeds"]),
                interventions=report["proposals"], diagnostics=report["holdout"], factorial=report.get("final_limits"),
                limits=[{k:v for k,v in c.items() if k!='sha256'} for c in report.get("comparison",[])])


def collect(index,mode="greedy", *, output=None, extra=None):
    raw = cached(FOLDER,mode,index)
    if not raw["stats"]["wins"]:
        raise ValueError("Select an episode that completed the mission")
    events, choices, states = decode(raw)
    breakdown = account(events,choices)
    boss = episode_summary(events, raw["stats"])
    report = json.loads((RESULTS/(RUN+".json")).read_text(encoding="utf-8"))
    used=set(range(1,35))|set(board.NUM[n] for n in board.KINDS)|set(board.OFFERS)
    used.add(board.ID[board.GUARDIAN_KEY])
    for event in events:
        used.update(event[12])
        if event[16]:
            used.update(event[16][0])
            used.update(event[16][7])
    used.update(k for k in range(min(320,len(board.UNITS))))
    def view(k):
        u=board.UNITS[k]
        meta=board._data.get(u.key,{})
        return dict(**{f:v for f,v in u._asdict().items() if f not in ('key','number')},
                    faction=meta.get("faction",""),element=meta.get("attack_type",""),
                    immune=meta.get('immunities',[]), twice=bool(meta.get('double_attack')),
                    spell=meta.get('attack_class',0),reach=meta.get('attack_reach',0),
                    fire=meta.get('attack_type')=='fire',
                    next=[v for _,v in board.TRANSITIONS.get(k,())],rank=bool(board.NEXT_RANK[k]))
    buildings=[{k:b[k] for k in ("name","unit","branch","gold","requires","blocks")} for b in board.BUILDINGS]
    data = dict(events=events, actions=choices, states=states, phases=arena.PHASES,
                stats=raw["stats"], rewards=breakdown, boss=boss, total=sum(breakdown.values()),
                seed=raw["seed"], episode=raw["index"]+1, mode=raw["mode"], hash=raw["sha"][:12],
                training=training(report), places=board.PLACES, groups=board.ENEMIES,
                goals=board.GOALS, loot=board.LOOT, blocks=sorted(board.BLOCKED),
                shops=[board.MERCHANT, board.TRAINER, board.MERC], shopsAccess=[board.COUNTER,board.LESSONS,board.HIRES],
                ruins=board.RUINS, relics=board.RELICS, wares=[board.POTIONS.index(k) for k in board.WARES],
                cityBonus=[5+5*c.level for c in board.CITIES],cityGate=[c.gate for c in board.CITIES],
                days=arena.MAX_DAYS, limit=arena.LIMIT, kinds=len(board.KINDS), stateCount=arena.STATES,
                strength=[round(board.danger(q)) for q in board.SQUADS],buildings=buildings,
                cities=[k.name for k in board.CITIES], items=board.CHESTS, home=board.HOME,
                hire=board.OFFERS, hireCost=board.PRICES, price=board.COSTS, moves=board.MOVES,
                units={i:view(i) for i in sorted(used)})
    if extra:
        data.update(extra)
    if output is None:
        # Older single-faction clients have no wolf-form event.
        for event in events:
            if event[0] == 36:
                event[0] = 35
    record = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",",":")).replace("</", "<\\/")
    (output or SITE/"data.js").write_text("window.FRONTIER="+record+";\n", encoding="utf-8")
    print(f"{len(events)} frames, {len(choices)} decisions, {len(states)} distinct observations, {len(record)} chars")
    print("Shared damage:", boss["damage"], " lost turns:",len(boss["skipped"]), "reward:",breakdown)
    print("Frames:",Counter(row[0] for row in events))


def portable():
    html = (SITE/"index.html").read_text(encoding="utf-8")
    css = (SITE/"style.css").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="style.css">', '<style>'+css+'</style>')
    for js in ("data","app"):
        script = (SITE/(js+".js")).read_text(encoding="utf-8")
        html = html.replace(f'<script src="{js}.js"></script>',"<script>"+script+"</script>")
    for f in SITE.iterdir():
        if f.suffix not in (".webp",".png"):
            continue
        if f.name not in html:
            raise ValueError(f"Unused asset: {f.name}")
        uri = "data:image/"+f.suffix[1:]+";base64,"+base64.b64encode(f.read_bytes()).decode()
        html = html.replace(f.name,uri)
    if '<script src="' in html or '<link rel="stylesheet"' in html:
        raise RuntimeError("The offline file still depends on external files")
    name="mizrael-replay.html" if arena.OBJECTIVE=="mizrael" else "march80-replay.html"
    (RESULTS/name).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index",type=int,help="zero-based holdout index")
    cli.add_argument("--mode",choices=("greedy","sampled"),default="greedy")
    cli.add_argument("--run",type=Path,default=FOLDER,help="Local campaign directory")
    cli.add_argument("--reference",type=Path,help="Previous clear-map run for matching boss metrics")
    args=cli.parse_args()
    FOLDER=args.run.resolve()
    RUN=FOLDER.name
    REFERENCE=args.reference
    arena.configure_run(FOLDER)
    if arena.OBJECTIVE=="mizrael":
        SITE=ROOT/"mizrael-site"/"dist"
    collect(args.index,args.mode)
    if (SITE/"app.js").is_file():
        portable()
