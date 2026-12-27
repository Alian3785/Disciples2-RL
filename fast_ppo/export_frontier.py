"""Build the interactive, offline-capable 66-victory site from the recorded holdout."""
from __future__ import annotations

import base64
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

import numpy as np

import expedition
import frontier as arena
import frontier_map as board
from replay66 import cached, ROOT, RUN

SITE = ROOT / "frontier-site" / "dist"
RESULTS = ROOT / "results"
FOLDER = ROOT / "runs" / RUN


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
    mp, wins = 20, 0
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
                kind, mp = 29, 0
            status, combat = events[-1][8:16], events[-1][16]
        else:
            codes = unpack(row[1], 8)
            hp = unpack(row[2], 10)
            xp = unpack(row[3], 16, 3) + unpack(row[4], 16, 3)
            gold = (row[8] >> 32) & 65535
            bags = row[8] >> 48
            inv, effects, stock = unpack(row[8], 4, 8), unpack(row[9], 4), unpack(row[9] >> 32, 4, 3)
            status = [gold, bags, inv, stock, codes, hp, xp, effects]
            if kind == 7:
                mp = a
            if kind == 15:
                mp = b
            if kind == 9:
                hero = next(j for j,k in enumerate(codes) if 1 <= k <= 7)
                level = codes[hero]
                maximum = (19 + level + 4*(level >= 2)) if hp[hero] else 20
                mp = max(0, mp - (maximum+1)//2)
            if kind == 16 and b == 1:
                wins += 1
            combat = None
            if row[11]:
                foes = unpack(row[11], 8)
                slots = unpack(row[12], 4)
                enemy_hp = unpack(row[6], 10)
                flags = unpack(row[12] >> 32, 8, 4)
                forms = unpack(row[13], 8)
                ally_flags = unpack(row[14], 8, 8)
                combat = [foes, slots, enemy_hp, *flags, forms, *ally_flags]
            if kind == 8 and events and events[-1][16]:
                # The last combat log precedes the XP loop. The party's form
                # changes one slot at a time while the defeated foes stay put.
                combat = events[-1][16].copy()
                combat[7] = codes.copy()
        events.append([kind, a, b, day, pos, mp, step, wins, *status, combat])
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
    for j, (s, a, amount, t) in enumerate(choices):
        delta = Counter()
        if s >= arena.NAV or arena.COPY <= s < arena.CAPITAL:
            delta["battle"] = -2
        else:
            delta["map"] = -1
        end = choices[j+1][3] if j+1 < len(choices) else len(events)
        for k in range(t, end):
            e, old = events[k], events[k-1]
            kind, actor, result = e[:3]
            if kind == 1:
                served = {1: (8, 9, 10), 2: range(12,21), 3: range(12,21), 4: (), 5: (22,23), 6: (25,26,27)}
                if any(unit in served[actor] for unit in old[12]):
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
                delta["level"] += 64
            elif kind == 9:
                hurt = (s >> 8) & 3
                if hurt >= 2:
                    delta["injury"] -= 128 if hurt == 3 else 64
            elif kind == 12:
                delta["death"] -= 96*sum(h > 0 and not v for h,v in zip(old[13], e[13]))
            elif kind == 15:
                delta["distance"] -= 5*(1+int(distance[target,e[4]])-int(distance[target,old[4]]))
            elif kind == 16:
                if result == 1:
                    delta["victory"] += 256
                    if e[7] == len(board.ENEMIES):
                        delta["clear"] += 1152
                elif result == 0:
                    delta["retreat"] -= 128
                else:
                    raise ValueError("This page describes a successful campaign")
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
    if sorted(order) != list(range(len(board.ENEMIES))):
        raise ValueError("Missing or repeated victory")
    start = next(i for i,e in enumerate(events) if e[0] == 9 and e[1] == board.MIZRAEL)
    last = next(i for i in range(start,len(events)) if events[i][0] == 16)
    damage = [0]*6
    skipped, attacks, rounds = [], [], []
    for i in range(start+1, last):
        e, p = events[i], events[i-1]
        if e[0] == 11:
            damage[e[1]] += p[16][2][0]-e[16][2][0]
        if e[0] == 25:
            skipped.append(i)
        if e[0] == 12:
            attacks.append(i)
        if e[0] == 10:
            rounds.append(i)
    counts = Counter(e[0] for e in events)
    if (sum(damage) != stats["mizrael_first_damage"] or counts[9] != stats["battle_count"]
        or len(rounds) != stats["mizrael_rounds"] or counts[8] != stats["upgrades"]
        or counts[18] != stats["purchases"] or counts[4] != stats["hires"]
        or counts[7] != stats["nights"] or sum(events[-1][13]) != stats["hp"]
        or events[-1][8] != 400 + 100*stats["nights"] - stats["spent"]
        or events[-1][7] != stats["defeated"] or events[-1][6] != stats["map"] + stats["battle"]):
        raise ValueError("Replay does not match the saved counters")
    return dict(damage=damage, skipped=skipped, attacks=attacks, rounds=rounds, start=start, end=last)


def training(report):
    curve = []
    for line in (FOLDER/"curve.jsonl").read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        if p["phase"] != "control":
            continue
        def rates(variant):
            return [round(p[variant][k], 7) for k in ("win_rate","beat_mizrael","reached_mizrael","cleared_others")]
        curve.append([round(p["elapsed"],3), *rates("greedy"), *rates("sampled")])
    if len(curve) != report["controls"]:
        raise ValueError("Missing controls")
    fields = ("episodes","wins","win_rate","beat_mizrael","reached_mizrael","cleared_others",
              "win_given_visit","mizrael_protected_pair","wipe_count","timeout_count","upgrades","nights")
    final = {k:{field:report["holdout"][k][field] for field in fields} for k in ("greedy","sampled")}
    stages = report["stage_changes"] | {"manual":report["temperature_stage"]["elapsed"]}
    for k in ("first80","first90"):
        stages[k] = report[k]["first"]["elapsed"]
    return dict(curve=curve, final=final, stages=stages, metrics=report["metrics"], device=report["device"],
                count=report["generations"], seed=report["seed"], trials=len(report["initial_seeds"]))


def collect():
    raw = cached(FOLDER,"greedy",0)
    events, choices, states = decode(raw)
    breakdown = account(events,choices)
    boss = episode_summary(events, raw["stats"])
    report = json.loads((RESULTS/(RUN+".json")).read_text(encoding="utf-8"))
    data = dict(events=events, actions=choices, states=states, phases=arena.PHASES,
                stats=raw["stats"], rewards=breakdown, boss=boss, total=sum(breakdown.values()),
                seed=raw["seed"], episode=raw["index"]+1, mode=raw["mode"], hash=raw["sha"][:12],
                training=training(report), places=board.PLACES, groups=board.ENEMIES,
                goals=board.GOALS, loot=board.LOOT, blocks=sorted(board.BLOCKED),
                shops=[board.MERCHANT, board.TRAINER], shopsAccess=[board.COUNTER,board.LESSONS],
                cities=[k.name for k in board.CITIES], items=board.CHESTS, home=board.HOME,
                hire=board.OFFERS, hireCost=board.PRICES, price=board.COSTS, moves=board.MOVES,
                melee=expedition.M_BUILDINGS, caster=expedition.C_BUILDINGS, branches=expedition.OPTIONS,
                boosted=[[round(1.3*u.accuracy), round(1.3*u.damage), round(1.3*u.initiative)] for u in board.UNITS],
                units=[{k:v for k,v in u._asdict().items() if k in
                        ("name","level","hp","damage","accuracy","armor","initiative","role","size","threshold","exp","fire")}
                       for u in board.UNITS])
    record = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",",":")).replace("</", "<\\/")
    (SITE/"data.js").write_text("window.FRONTIER="+record+";\n", encoding="utf-8")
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
    (RESULTS/"frontier66-replay.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    collect()
    if (SITE/"app.js").is_file():
        portable()
