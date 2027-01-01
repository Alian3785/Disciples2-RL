"""Render an S143 replay with the local March campaign art and interface."""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

from march_site import TEMPLATE, Table, bits, standalone

import numpy as np

import export_wild as wild
import march as m
import march_skills as sk
import replay80
import wild_map as w

ROOT = Path(__file__).resolve().parent
def simulate(record):
    stats = record["stats"]
    moves = record["moves"].view(np.int32)
    observations = m.features()
    masks = m.action_mask()
    states, actions, events = {}, [], []
    armies, stocks, maps = Table(), Table(), Table()
    tiles = w.geography()["salt_hops"][w.cell(w.CITIES[w.OBJECTIVE].gate)]
    used = {0, 1, 319, *w.ACADEMY.offers, *(k for g in w.ENEMIES for k, _ in g)}
    mp = maxmp = w.ACADEMY.movement
    ranks = 0
    gear = [0]*5
    mana = list(w.START_MANA)
    group = -1
    battle = summoned = forced = False
    wins = duke = guard = other = 0
    wand = spells = tries = successes = steps = loot = 0
    closest = int(tiles[w.cell(w.HOME)])
    visited = {w.cell(w.HOME)}
    approach = None
    mapsnap = inventory = party = fort = None

    def state(s, prob):
        if s not in states:
            states[s] = [bisect.bisect_right(m.PHASES, s)-1, [round(float(v), 6) for v in observations[s]],
                         {int(j): float(f"{prob[j]:.8g}") for j in np.flatnonzero(masks[s])}]

    def team(ids, hp, xp, buffs, skills):
        used.update(ids)
        maximum = []
        for j, k in enumerate(ids):
            u = w.UNITS[k]
            v = u.hp
            if u.base == 1 and skills & sk.bit("toughness"):
                v = (v*120+50)//100
            if buffs[j] & 4096:
                v = max(v+1, round(v*1.15))
            maximum.append(max(v, hp[j]))
        return armies.add(dict(ids=ids, hp=hp, xp=xp, buffs=buffs, maxhp=maximum, skills=skills,
                               capacity=w.ACADEMY.capacity+(skills & (sk.bit("leadership") | (7<<24))).bit_count()))

    rows = record["rows"].tolist()
    combat = None
    for ix, x in enumerate(rows):
        e, day, pos, step = x[0]&255, wild.trace_day(x[0]), x[0]>>20&8191, x[0]>>33
        a, b = x[5]&0xffffffff, x[5]>>32
        if b >= 2**31:
            b -= 2**32
        if e == 24:
            state(a, record["probs"][step-1])
            sub = None
            if x[6]:
                t, j = divmod(x[6], 9)
                factors = record["factors"]
                leaf=record.get("per_step",{}).get(step-1,factors.get(str(t),factors.get(t)))
                state(t,leaf)
                sub = [t, j]
                if record.get("guided"):
                    sub.append({int(k):float(leaf[k]) for k in np.flatnonzero(masks[t])})
            item=[a, b, int(moves[step-1]) >> 20, len(events), sub, int(battle)]
            if record.get("guided"):
                item.append({int(j):float(record["probs"][step-1,j]) for j in np.flatnonzero(masks[a])})
            elif m.WILD_ROUTES and x[23]:
                odds={int(j):float(f"{record['probs'][step-1,j]:.8g}") for j in np.flatnonzero(masks[a])}
                item.extend([odds,x[24],x[25:34],x[23]])
            actions.append(item)
            if ix+1 < len(rows) and rows[ix+1][0]&255 != 24:
                continue
            title = ""
        else:
            if e == 60:
                forced = True
            if e == 39:
                summoned = True
            if e == 40:
                summoned = False
            if e == 9:
                group, battle = a, True
                if not forced and not summoned:
                    mp = max(0, mp-(maxmp+1)//2)
                forced = False
            if e == 61:
                battle = False
            if e == 16:
                wins += 1
                if summoned or group < 0:
                    other += 1
                elif x[47]>>30&1:
                    guard += 1
                else:
                    duke += 1
            if e == 2:
                visited.add(pos)
                closest = min(closest, int(tiles[pos]))
                steps += 1
            if e == 38:
                spells += 1
            if e == 66:
                tries += 1
                successes += b
            if e == 6:
                loot += 1
            if e == 65 and a:
                wand += 1
            if e in (7, 37, 38, 51):
                mana = bits(x[20], 16, 4)+[x[21]]
            if e in (0, 7):
                mp = a
            if e in (2, 16, 44):
                mp = b
            if e == 55:
                mp = x[6] >> 32
            if e == 38 and m.MAGIC.kinds[a] == "moves":
                mp += x[6]
            defending = (x[47]>>31 & 15) if x[47]>>30&1 else -1
            tactics = e in wild.TACTICAL or (e == 50 and battle)
            native = wild.lanes(x, 1, 16)
            hp = wild.lanes(x, 2, 17)
            xp = wild.lanes(x, 3, 4)
            buffs = bits(x[25], 20, 3)+bits(x[26], 20, 3)
            skills = x[33]&0xffffffff
            ids = wild.lanes(x, 13, 20) if tactics else native
            active = team(ids, hp, xp, buffs, skills)
            fort = team(wild.lanes(x, 44, 45), wild.lanes(x, 31, 32), None, [0]*6, 0)
            if not summoned and (defending < 0 or e in (60, 61, 16, 59, 51, 62)):
                party = active
                if e in (0, 8, 17, 44, 55):
                    gear = bits(x[20], 8, 5)
                j = next((i for i,k in enumerate(native) if w.UNITS[k].base == 1), None)
                if j is not None:
                    base = w.ACADEMY.movement
                    level = min(w.UNITS[native[j]].level-1, 9)
                    bonus = 20*bool(skills & sk.bit("pathfinding"))+25*bool(skills & sk.bit("advanced_pathfinding"))
                    rank = level+((base+level)*bonus+50)//100 if hp[j] else level
                    boot = base*m.GEAR.rows[gear[4]].get("movement_percent", 0)//100
                    maxmp = base+rank+boot if hp[j] else 20+rank
                    if e == 61 and not summoned:
                        mp = min(maxmp, mp+max(0, rank-ranks))
                    if e == 9:
                        ranks = rank
                inventory = stocks.add(dict(gold=x[8]>>48, inv=bits(x[8], 4, 12)+bits(x[24], 4, 12),
                                            hands=bits(x[9]>>48, 8, 2), gear=gear, mana=mana, learned=x[33]>>32,
                                            built=x[10]>>32&0x3fffff, sales=x[24]>>48))
            focus = active if (defending >= 0 and (tactics or e == 8)) or summoned else party
            if e == 61:
                focus = party
            combat = None
            if tactics:
                foes = wild.lanes(x, 11, 27)
                used.update(foes)
                combat = [foes, bits(x[12],4), wild.lanes(x,6,28), *bits(x[12]>>32,8,4),
                          ids, *bits(x[14],8,8), *bits(x[20]>>48,8,2), bits(x[21],8), bits(x[22],8), bits(x[23],8)]
            mapsnap = maps.add(dict(mob=[x[34+j//4]>>(16*(j%4))&65535 for j in range(len(w.MOBILE))],
                                    left=hex(x[7] | (x[18]<<64) | (x[29]<<128)),
                                    opened=hex(x[46] | ((x[47]&255)<<64)), cities=x[19]>>42&255,
                                    rods=x[47]>>8&131071, sources=x[19]&131071, orders=hex(x[48])))
            title = wild.label(e, a, b, x, group, defending >= 0, stats) or ""
        events.append([e,a,b,day,pos,mp,maxmp,step,wins,duke,guard,other,focus,party,fort,inventory,mapsnap,
                       defending,group,combat,title,spells,tries,successes,steps,steps+1-len(visited),
                       int(tiles[pos]),closest,loot,wand])
        if e == 61:
            group = -1

    if any(events[a[3]][7] != n+1 for n,a in enumerate(actions)) or len(actions) != len(moves):
        raise ValueError("An action is missing from the replay")
    if (stats["defeated"],stats["garrison_wins"],stats["walks"],stats["bags_opened"],stats["rod_count"],
            stats["thief_success"], stats["spell_casts"],stats["battle"]) != (
            wins,guard,steps,loot,wand,successes,spells,sum(row[5] for row in actions)):
        raise ValueError("Inconsistent S143 event counters")
    if stats["spell_kills"]+stats["summon_wins"] != other or stats["final_gold"] != stocks.items[inventory]["gold"]:
        raise ValueError("Incorrect source of a victory or final treasury")
    return dict(events=events, actions=actions, phases=m.PHASES, states=states, teams=armies.items,
                stocks=stocks.items, maps=maps.items), used

def training(run, mode, control=None):
    points = []
    elapsed = 0
    chain = []
    parent = run
    while parent:
        final = parent / "final.json"
        meta = json.loads((final if final.exists() else parent/"clock.json").read_bytes())
        chain.append((parent, meta))
        parent = run.parent/meta["parent"] if meta.get("parent") else None
    for folder, meta in reversed(chain):
        sampled = []
        checks = [e for line in (folder/"curve.jsonl").read_text("utf8").splitlines()
                  if line.endswith("}") and (e := json.loads(line))["phase"] == "control"]
        if folder == run and control is not None:
            checks = checks[:control+1]
        elif mode in meta:
            checks.append(meta)
        else:
            # An interrupted parent ends at its saved control. clock.json
            # contains its configuration, not a separate final evaluation.
            checkpoint = json.loads((folder/"checkpoint.json").read_bytes())
            checks = checks[:checkpoint["control"]+1]
            if not checks or checks[-1]["update"] != checkpoint["update"]:
                raise ValueError("Missing S143 parent checkpoint in training history")
        for c in checks:
            v = c[mode]
            t = v["totals"]
            n = v["episodes"]
            duke = (t["defeated"]-t["garrison_wins"]-t["spell_kills"]-t["summon_wins"])/n
            time = elapsed + c.get("before_final_check", c["elapsed"])
            day = v["records"]["mean"]["day"] if "records" in v else v["nights"]+1-t["day_limit"]/n
            sampled.append([round(time, 3), round(day, 3),
                            round(duke,3), round(t["garrison_wins"]/n,3),round(t["defeated"]/n,3),
                            round(100*t["city_episodes"]/n,4),round(v["hero_level"],3),
                            round(100*t["capital_losses"]/n,3)])
        points.extend(sampled)
        elapsed = sampled[-1][0]
    return points


def build(record, run, control=None, *, curve=None):
    values, used = simulate(record)
    def unit(k):
        u = w.UNITS[k]
        other = w._data.get(u.key,{})
        return dict(**{key:v for key,v in u._asdict().items() if key not in ("key","number")},
                    faction=other.get("faction",""),element=other.get("attack_type",""),
                    immune=other.get("immunities",[]),twice=bool(other.get("double_attack")),
                    spell=other.get("attack_class",0),reach=other.get("attack_reach",0))
    board = wild.board()
    return dict(**values, board=board, units={k:unit(k) for k in sorted(used)}, groups=w.ENEMIES,
                places=w.PLACES, cities=wild.TOWNS, items=w.CHESTS, home=w.HOME,
                hire=w.ACADEMY.offers, hireCost=w.ACADEMY.prices, buildings=w.ACADEMY.buildings,
                loot=w.LOOT, blocks=w.SCENARIO["obstacles"], goals=wild.GOALS, shops=[s["name"] for s in w.SHOPS],
                gear=m.GEAR.rows, tools=m.GEAR.tools, skills=[s.name for s in sk.SKILLS],
                spells=[s["name"] for s in m.MAGIC.rows], spellLevels=m.MAGIC.levels, spellGroups=m.MAGIC.groups,
                days=m.MAX_DAYS, limit=m.LIMIT,
                stats=record["stats"], mode=record["mode"], seed=record["seed"], episode=record["index"],
                control=control, guided=bool(record.get("guided")),
                training=curve if curve is not None else training(run,record["mode"],control), hash=record["sha"][:12])


def assemble(payload, output):
    html = (TEMPLATE/"index.html").read_text("utf8")
    html = html.replace("Как Герцог и два Инкуба победили Мизраэля. Интерактивный повтор, решения агента и сравнение двух запусков.",
                        "Дикие горы. Запись похода Герцога и обороны Вэйрэста, решения агента и ход обучения.")
    html = html.replace("Герцог · Мизраэль", "Герцог · Дикие горы").replace("Поход Легионов · Мизраэль", "Поход Легионов · Дикие горы")
    html = html.replace("К Мизраэлю","К осаде").replace("48 на 48","74 на 74").replace("1536","2368")
    method="Чистый PPO · "+str(len(payload["phases"]))+" сетей"
    if payload.get("guided"):
        method="Эволюция стратегий" if payload["mode"]=="evolved" else "Эволюция и PPO"
    html = html.replace("16 сетей PPO · 24 576 параметров",method)
    elapsed=payload["training"][-1][0]
    duration=f"{elapsed:.0f} с" if elapsed<60 else f"{elapsed/60:.1f} мин"
    html = html.replace("15 минут обучения",duration+" обучения")
    css = (TEMPLATE/"style.css").read_text("utf8") + "\n" + (ROOT/"wild_site.css").read_text("utf8")
    standalone(html, css, "wild", payload, output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--index",type=int,required=True)
    cli.add_argument("--mode",choices=("greedy","sampled"),default="sampled")
    cli.add_argument("--control",type=int)
    cli.add_argument("--output",type=Path)
    opt = cli.parse_args()
    run = opt.run
    if json.loads((run/"clock.json").read_bytes())["objective"] != m.WILD:
        raise ValueError("Use a wild_mountains run")
    if opt.control is None:
        record = replay80.cached(run,opt.mode,opt.index)
    else:
        directory = run/"control_records"
        summary = next(v for p in directory.glob("u*."+opt.mode+".json")
                       if (v := json.loads(p.read_bytes()))["control"] == opt.control)
        checkpoint = directory/("u%05d.npz"%summary["update"])
        record = next(z for z in replay80.record_control(run,checkpoint,summary,opt.index//32*32) if z["index"]==opt.index)
        replay80.save(run/checkpoint.stem, record)
    payload = build(record,run,opt.control)
    print(len(payload["events"]), "frames", len(payload["actions"]), "decisions", len(payload["states"]), "states")
    assemble(payload, opt.output or run/f"legions-{opt.mode}-{opt.index}.html")


if __name__ == "__main__":
    main()
