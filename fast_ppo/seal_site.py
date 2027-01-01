"""Offline 'Поход Легионов' player for the S100 CUDA holdout."""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import numpy as np

import march as m
import march_skills as sk
import replay80
import seal_map as b
from march_site import TEMPLATE, Table, bits, standalone
from seal_clan_trace import fights

ROOT = Path(__file__).resolve().parent
TACTICAL = {9, 10, 11, 12, 13, 14, 20, 21, 22, 25, 26, 27, 28, 30, 32, 34, 35}
SPECIAL = {b.ALDERIC: "Альдерик", b.GYMNER: "Гимнер", b.MESSENGER: "Гонец",
           b.ROD: "Жезловик Кланов", b.THIEF: "Вор Кланов", b.ENGINEER: "Инженер"}
GEAR_NAMES = dict(gold_ring="Золотое кольцо", imp_orb="Сфера беса", unholy_chalice="Нечестивая чаша",
                  talisman_of_restoration="Талисман восстановления", silver_ring="Серебряное кольцо",
                  boots_speed="Сапоги скорости", orb_of_fire="Сфера огня", tome_arcanum="Книга тайн",
                  bronze_ring="Бронзовое кольцо")


def six(x, lo, hi):
    return bits(x[lo], 16, 3) + bits(x[hi], 16, 3)


def deviations(phase):
    """Compare actual melee targets to reachability on those same slots and HP."""
    hp = phase["hp"]
    flagged = {}
    for step, (turn, actor, targets, rank, after, _) in enumerate(phase["actions"]):
        side, j = divmod(actor, 6)
        other = 1-side
        ids = phase["ids"]
        layout = phase["slots"]
        unit = b.UNITS[ids[side][j]]
        rules = b._data.get(unit.key, {})
        if targets and rules.get("attack_reach") == 3 and rules.get("attack_class") != 8:
            loc = layout[side][j]
            live = [k for k, life in enumerate(hp[other]) if life]
            front = [k for k in live if layout[other][k] < 3] or live
            reachable = [k for k in front if abs(layout[other][k] % 3-loc % 3) <= 1] or front
            for k in live:
                if targets >> k & 1 and k not in reachable:
                    flagged[step] = dict(actor=j, side=side, target=k, available=reachable, lost=hp[other][k]-after[other][k])
        hp = after
    return flagged


def clan_frames(log, before, n):
    """Expand the actual within-round attack order without inventing map decisions."""
    for phase in log["phases"]:
        flagged = deviations(phase)
        ids, slots = phase["ids"], phase["slots"]
        first = [0, -1, 0, 0, phase["hp"], [[0]*6, [0]*6]]
        for k, (turn, who, targets, rank, hp, boost) in enumerate([first] + phase["actions"]):
            extra = dict(n=n, turn=turn, who=who, mask=targets, rank=rank, hp=hp, ids=ids, slots=slots,
                         boost=boost, bird=phase["bird"], spell=log["spell"], before=log["hp"],
                         deviation=flagged.get(k-1))
            yield dict(before, k=92 if k else 91, a=log["g"], b=log["h"], ai=extra, f=None,
                       day=log["day"], group=log["h"], clan=True)


def simulate(record):
    logs, extended = fights(record["run"], record)
    frames, actions, states = [], [], {}
    stocks, teams, maps, views = Table(), Table(), Table(), Table()
    features, legal = m.features(), m.action_mask()
    moves = record["moves"].view(np.int32)
    vision = b.geography()["seal_vision"]
    gear = [0]*5
    mana = list(b.START_MANA)
    mp = maxmp = b.ACADEMY.movement
    party = stock = group = -1
    wins = duke = guards = other = spells = rods = steps = clan_count = 0
    summoning = summon = forced = False
    targets = {}
    defended = 0

    def state(s, probabilities):
        odds = {int(j): float(f"{probabilities[j]:.9g}") for j in np.flatnonzero(legal[s])}
        if s not in states:
            states[s] = [bisect.bisect_right(m.PHASES, s)-1, [round(float(v), 6) for v in features[s]], odds]
        return odds

    def team(ids, hp, xp, buffs, skills):
        maximum = []
        for j, k in enumerate(ids):
            u = b.UNITS[k]
            v = u.hp
            if u.base == 1 and skills & sk.bit("toughness"):
                v = (v*120+50)//100
            if buffs[j] & 4096:
                v = max(v+1, round(v*1.15))
            maximum.append(max(v, hp[j]))
        return teams.add(dict(ids=ids, hp=hp, xp=xp, buffs=buffs, maxhp=maximum, skills=skills,
                              capacity=b.ACADEMY.capacity+(skills & (sk.bit("leadership") | (7<<24))).bit_count()))

    def scene(x, pos, event):
        z = x[56]
        bar_hp = z >> 12 & 1023
        bar = z & 4095
        sources = [b.N+j for j in range(7) if x[62] >> j & 1]
        if x[62] & 256:
            sources.append(pos)
        if bar_hp:
            sources.append(bar)
        lit = list(map(int, np.bitwise_or.reduce(vision[sources], axis=0)))
        chart = x[66:116]
        if any(v & ~c for v, c in zip(lit, chart, strict=True)):
            raise ValueError("Sight extends outside the chart")
        view = views.add(dict(chart=chart[1:-1], lit=lit[1:-1], area=x[62] >> 16 & 65535))
        if event == 97:
            bar_hp = x[6] & 1023
        mobile = [x[34+j//4] >> (16*(j%4)) & 65535 for j in range(len(b.MOBILE))]
        return maps.add(dict(mob=mobile, left=hex(x[7]), seen=hex(x[60]), opened=hex(x[29]),
                             known=hex(x[61]), view=view, bar=[bar, bar_hp, z >> 22 & 63, (z >> 28 & 15)-1],
                             rods=z >> 32 & 1023, enemy=z >> 44 & 1023, visibleRods=x[62] >> 32,
                             rodAt=[x[57+j//4] >> (16*(j%4)) & 65535 for j in range(len(b.MINES))],
                             levels=bits(x[19] >> 16, 3, 3), towns=x[19] >> 41 & 7, foes=x[30] >> 24 & 7,
                             sources=x[19] & 1023, theirs=x[40] & 1023, coins=x[40] >> 20 & 65535,
                             armies=[bits(x[43+j], 10) for j in range(4)],
                             health=[bits(x[47+j], 10) for j in range(4)], bossHp=bits(x[51], 10)))

    for x in extended.tolist():
        k, day, pos, step = x[0] & 255, x[0] >> 8 & 4095, x[0] >> 20 & 8191, x[0] >> 33
        a, c = x[5] & 0xffffffff, x[5] >> 32
        if c >= 2**31:
            c -= 2**32
        # The decision record contains policy inputs, not party/map words.
        # Always keep its own frame even if another event immediately follows.
        if k == 24:
            odds = state(a, record["probs"][step-1])
            sub = None
            if x[6]:
                t, j = divmod(x[6], 9)
                factors = record["factors"]
                state(t, factors.get(str(t), factors.get(t)))
                sub = [t, j]
            nav = x[23] == 1
            prev = frames[-1]
            actions.append([a, c, int(moves[step-1]) >> 20, len(frames), sub, int(group >= 0),
                            odds, x[24] if nav else 0, x[25:34] if nav else None, x[63] if nav else None])
            frame = dict(prev, k=24, step=step, a=a, b=c, clan=False, extra=0)
            if nav and (pos != prev["cell"] or x[60] != int(maps.items[prev["scene"]]["seen"], 16)):
                raise ValueError(f"Navigation sight mismatch for decision {step}")
            if m.GOAL <= a < m.LANDMARK and bool(legal[a, 1]) != bool(x[60] >> b.GYMNER & 1 and x[62] & 256):
                raise ValueError("Unavailable or hidden quest order")
            if m.GOAL <= a < m.LANDMARK and c == 0:
                mp = frame["mp"] = 0
            frames.append(frame)
            continue

        if k == 74:
            log = logs[clan_count]
            if (log["day"], log["g"], log["h"]) != (day, a, c):
                raise ValueError("Incorrect encounter order")
            frames.extend(clan_frames(log, frames[-1], clan_count))
            clan_count += 1
        if k == 78:
            targets[a] = c
        if k == 60:
            forced = True
            defended = max(0, targets.pop(a, 1)-1)
        if k == 39:
            summoning = True
        if k == 9:
            group, summon = a, summoning
            old_max = maxmp
            if not forced and not summon:
                mp = max(0, mp-(maxmp+1)//2)
        if k == 40:
            summoning = False
        defending = int(x[30] >> 15 & 1)
        if k == 16:
            wins += 1
            if summon or group < 0:
                other += 1
            elif defending:
                guards += 1
            else:
                duke += 1
        steps += k == 2
        spells += k == 38
        rods += k == 82
        if k in (7, 37, 38, 51):
            mana = bits(x[20], 16, 4)+[x[21]]
        if k in (0, 7):
            mp = a
        if k in (2, 16, 44):
            mp = c
        if k == 55:
            mp = x[6] >> 32
        tactical = k in TACTICAL or k == 50 and group >= 0
        native, hp, xp = six(x, 1, 16), six(x, 2, 17), six(x, 3, 4)
        ids = six(x, 13, 20) if tactical else native
        buffs = bits(x[25], 20, 3)+bits(x[26], 20, 3)
        skills = x[33] & 0xffffffff
        active = team(ids, hp, xp, buffs, skills)
        fort = team(six(x, 38, 39), six(x, 31, 32), [0]*6, [0]*6, 0)
        town = x[63]-1
        town_guard = -1
        if 0 <= town < len(b.CITIES) and (x[19] >> (41+town)) & 1:
            town_guard = team(bits(x[64], 10), bits(x[65], 10), [0]*6, [0]*6, 0)
        if not summoning and not (defending and (tactical or k == 8)):
            party = active
            if k in (0, 8, 17, 44, 55):
                gear = bits(x[20], 8, 5)
            j = next((i for i, v in enumerate(native) if b.UNITS[v].base == 1), None)
            if j is not None:
                level = min(b.UNITS[native[j]].level-1, 9)
                base = b.ACADEMY.movement
                bonus = 20*bool(skills & sk.bit("pathfinding"))+25*bool(skills & sk.bit("advanced_pathfinding"))
                boot = base*m.GEAR.rows[gear[4]].get("movement_percent", 0)//100
                maxmp = base+level+((base+level)*bonus+50)//100+boot if hp[j] else 20+level
            if k == 61 and not (forced or summon) and c == 1:
                mp = min(maxmp, mp+max(0, maxmp-old_max))
            stock = stocks.add(dict(gold=x[8] >> 48, inv=bits(x[8], 4, 12)+bits(x[24], 4, 12),
                                    hands=bits(x[9] >> 48, 8, 2), gear=gear, mana=mana, learned=x[33] >> 32,
                                    built=x[10] >> 32 & 0x3fffff, sales=x[24] >> 48))
        combat = None
        if tactical:
            combat = dict(id=six(x, 11, 27), slot=bits(x[12], 4), life=six(x, 6, 28), forms=ids,
                          stone=x[12] >> 32 & 255, imp=x[12] >> 40 & 255, poison=x[12] >> 48 & 255,
                          guard=x[12] >> 56, defend=x[14] & 255, escaped=x[14] >> 8 & 255,
                          para=x[14] >> 16 & 255, called=x[14] >> 24 & 255, flight=x[14] >> 32 & 255,
                          active=x[14] >> 40 & 255, dot=x[14] >> 48 & 255)
        clan = k in (52, 70, 71, 72, 73, 74, 75, 76, 77, 78, 85, 93, 95, 96, 97) or k == 86 and a >= len(b.MINES)
        frames.append(dict(k=k, day=day, cell=pos, step=step, a=a, b=c, extra=x[6] & 0xffffffff,
                           blocked=k == 97 and bool(x[6] >> 32), mp=mp, maxmp=maxmp, focus=active if tactical else party,
                           wins=wins, duke=duke, guard=guards, other=other, party=party, fort=fort, stock=stock,
                           town=town, townGuard=town_guard, group=group,
                           defending=defended if defending else -1, summon=summon, forced=forced, f=combat,
                           spells=spells, rods=rods, walks=steps, scene=scene(x, pos, k), clan=clan))
        if k == 38:
            frames[-1].update(delta=x[22], affected=bits(x[6], 10))
        if k == 61:
            group, forced, summon = -1, False, False

    stats = record["stats"]
    for field, measured in dict(map=len(actions)-sum(v[5] for v in actions), battle=sum(v[5] for v in actions),
                                defeated=wins, garrison_wins=guards, walks=steps, spell_casts=spells,
                                rod_count=rods, final_gold=stocks.items[stock]["gold"],
                                town_hires=sum(e["k"] == 87 for e in frames),
                                town_transfers=sum(e["k"] == 88 for e in frames),
                                battle_count=sum(e["k"] == 9 for e in frames)).items():
        if stats[field] != measured:
            raise ValueError(f"Incomplete replay for {field}: {measured} vs {stats[field]}")
    if len(actions) != len(moves) or any(frames[a[3]]["step"] != j+1 for j, a in enumerate(actions)):
        raise ValueError("Lost PPO decision")
    if len(logs) != clan_count or other != stats["summon_wins"]+stats["spell_kills"]:
        raise ValueError("Unexpected fight count")
    return dict(events=frames, actions=actions, phases=m.PHASES, states=states, teams=teams.items,
                stocks=stocks.items, maps=maps.items, views=views.items)


def training(run):
    meta = json.loads((run/"final.json").read_bytes())
    rows = [c for ln in (run/"curve.jsonl").read_text("utf8").splitlines()
            if ln.strip() and (c := json.loads(ln))["phase"] == "control"]
    curve = []
    for c in rows+[meta]:
        sampled = c["sampled"]
        curve.append([round(c.get("before_final_check", c["elapsed"]), 3),
                      *[round(100*c[k]["win_rate"], 4) for k in ("sampled", "greedy")],
                      round(100*sampled["fog"]["seen_rate"], 4), round(100*sampled["fog"]["quest_rate"], 4),
                      round(sampled["duke_wins"], 3), round(sampled["nights"]+1, 3)])
    return dict(curve=curve, device=meta["device"], seed=meta["seed"], seconds=meta["before_final_check"],
                budget=meta["duration"], steps=meta["training"]["steps"], episodes=meta["training"]["episodes"],
                updates=meta["updates"], net=meta["training"]["steps_per_second"],
                speed=meta["wall_steps_per_second"], scale=meta["reward_scale"],
                wins=[meta[k]["totals"]["wins"] for k in ("sampled", "greedy")], holdout=meta["sampled"]["episodes"])


def unit(k):
    u = b.UNITS[k]
    info = b._data.get(u.key, {})
    return dict(**{key: v for key, v in u._asdict().items() if key not in ("key", "number")},
                faction=info.get("faction", ""), element=info.get("attack_type", ""),
                immune=info.get("immunities", []), twice=bool(info.get("double_attack")),
                spell=info.get("attack_class", 0), reach=info.get("attack_reach", 0))


def build(run, mode, index):
    record = replay80.cached(run, mode, index)
    if m.OBJECTIVE != m.SEAL:
        raise ValueError("Expected the_broken_seal")
    record["run"] = run
    payload = simulate(record)
    used = {0, 1, 87, *b.ACADEMY.offers, *(k for g in b.ENEMIES for k, _ in g)}
    for team in payload["teams"]:
        used.update(team["ids"])
    for scene in payload["maps"]:
        for roster in scene["armies"]:
            used.update(roster)
    for frame in payload["events"]:
        if frame["f"]:
            used.update(frame["f"]["id"])
        if frame.get("ai"):
            for roster in frame["ai"]["ids"]:
                used.update(roster)
    units = {k: unit(k) for k in sorted(used)}
    catalog = json.loads((ROOT.parent/"stoix/envs/data/spells.json").read_bytes())["factions"]
    clan_spells = {int(row["id"][-4:]): row["name"] for faction in catalog.values() for row in faction
                   if int(row["id"][-4:]) in (*range(21, 30), 62, 64)}
    board = dict(home=b.HOME, capital=b.SCENARIO["capital"]["name"], hostile=b.FORTS[-1], stronghold=b.HOSTILE["name"],
                 towns=b.FORTS[:-1], names=[t.name for t in b.CITIES], movers=b.MOBILE, mines=b.MINES,
                 sites=b.SITES_AT, labels=[s["name"] for s in (*b.RUINS, *b.SHOPS)], clan=hex(b.CLAN),
                 gymner=b.GYMNER, special=SPECIAL, terrain=b.SCENARIO["terrain"], blocks=b.SCENARIO["obstacles"])
    return dict(**payload, board=board, units=units, groups=b.ENEMIES, places=b.PLACES, items=b.CHESTS,
                buildings=b.ACADEMY.buildings, allowed=b.BUILD, hire=b.ACADEMY.offers, hireCost=b.ACADEMY.prices,
                gear=[dict(v, name=GEAR_NAMES.get(v["key"], v["name"])) if v else v for v in m.GEAR.rows],
                sources=[[GEAR_NAMES.get(key, key) for key in g] for g in b.SOURCES],
                scrolls=[[next((spell["name"] for faction in catalog.values() for spell in faction
                                if spell["id"] == item), item) for item in v["scrolls"]] for v in b.SITES],
                tools=[dict(v, name=GEAR_NAMES.get(v["key"], v["name"])) for v in m.GEAR.tools],
                skills=[s.name for s in sk.SKILLS], clanSpells=clan_spells,
                spells=[s["name"] for s in m.MAGIC.rows], spellLevels=m.MAGIC.levels, spellGroups=m.MAGIC.groups,
                tower=[next(j for j, r in enumerate(m.MAGIC.rows) if r["id"] == s) for s in b.SPELLS],
                stockIds=[k for k, _, _ in b.MARKET_GOODS], levelLimit=b.MAX_HERO,
                days=m.MAX_DAYS, limit=m.LIMIT, stats=record["stats"], mode=mode, seed=record["seed"],
                episode=index, training=training(run), hash=record["sha"][:12])


def assemble(payload, output):
    html = (TEMPLATE/"index.html").read_text("utf8")
    html = html.replace("Как Герцог и два Инкуба победили Мизраэля. Интерактивный повтор, решения агента и сравнение двух запусков.",
                        "Первая миссия Легионов. Пошаговый повтор с решениями Герцога, боями и ходами Горных кланов.")
    html = html.replace("К Мизраэлю", "К Гимнеру").replace("Мизраэль", "Разрушенная печать")
    html = html.replace("Разбор боя за столицу", "Бои Кланов с нейтралами")
    html = html.replace("16 сетей PPO · 24 576 параметров", "Легионы · Чистая PPO · Туман войны")
    html = html.replace("15 минут обучения", f'{payload["training"]["budget"]/60:g} минут обучения')
    html = html.replace('<div id="terrain"></div>', '<div id="terrain"></div><canvas id="terrainTiles" width="1536" height="1536" hidden></canvas>')
    html = html.replace('<div id="sites">', '<canvas id="fog" width="1536" height="1536" hidden></canvas><div id="sites">')
    html = html.replace('<div id="duke"', '<div id="baroness" hidden></div><div id="actorPin" hidden></div><div id="duke"')
    html = html.replace('<div class="maptools">', '''<div class="maptools">
      <button id="sight" class="mini" aria-pressed="false" title="Ограничить видимость карты обзором Легионов">Туман</button>
      <button id="ground" class="mini" aria-pressed="false" title="Игровая сетка рельефа">Рельеф</button>''')
    html = html.replace('<div class="under">', '<div id="turnbar"></div><div class="under">')
    css = (TEMPLATE/"style.css").read_text("utf8") + "\n" + (ROOT/"seal_site.css").read_text("utf8")
    standalone(html, css, "seal", payload, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--index", type=int, required=True)
    cli.add_argument("--mode", choices=("sampled", "greedy"), default="sampled")
    cli.add_argument("--output", type=Path)
    opt = cli.parse_args()
    payload = build(opt.run, opt.mode, opt.index)
    print(len(payload["events"]), "frames,", len(payload["actions"]), "decisions")
    assemble(payload, opt.output or opt.run/f"legions-{opt.mode}-{opt.index}.html")
