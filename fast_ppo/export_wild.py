"""Write a self-contained, frame-by-frame S143 policy replay for the local browser."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import march
import replay80
import wild_map as w
from march_skills import SKILLS


TOWNS = ("Фарран", "Эвермор", "Бергама", "Драгонстар", "Шорнхельм", "Антиклер", "Элинир", "Камлорн", "Вэйрэст")
GOALS = ("Завершить день", "Путь по заданию", "Ближайший отряд", "Тайник", "Город",
         "Вернуться в поселение", "Торговля", "Руины", "Выбрать направление")
TACTICAL = {9, 10, 11, 12, 13, 14, 20, 21, 22, 25, 26, 27, 28, 30, 32, 34, 35}


def lanes(x, lo, hi):
    return [x[i] >> k & 65535 for i in (lo, hi) for k in (0, 16, 32)]


def army(ids, hp):
    return [[i, k, h] for i, (k, h) in enumerate(zip(ids, hp, strict=True)) if k]


def foe_names(i):
    return [w.SCENARIO["enemy_combat_stats"][i][j].get("name") or w.UNITS[k].name
            for j, (k, _) in enumerate(w.ENEMIES[i])]


def foe(i):
    names = foe_names(i)
    return "Белый дракон" if "Белый дракон" in names else names[0]


def board():
    grid = [["." for x in range(w.WIDTH)] for y in range(w.HEIGHT)]
    for kind, group in w.SCENARIO["terrain"].items():
        for y, x in group:
            grid[y][x] = {"water": "~", "forest": "*", "road": "="}[kind]
    for y, x in w.SCENARIO["obstacles"]:
        grid[y][x] = "#"
    for place in (*w.SHOPS, *w.RUINS):
        y, x = place["position"]
        for yy in range(y, y + 3):
            grid[yy][x:x+3] = ["r" if place in w.RUINS else "s"] * 3
    for tiles in [w.SCENARIO["capital_footprint"], w.HOSTILE["footprint"],
                  *(c["footprint"] for c in w.SCENARIO["cities"])]:
        for y, x in tiles:
            grid[y][x] = "t"
    return dict(grid=["".join(row) for row in grid], home=w.HOME, goal=w.OBJECTIVE,
                towns=w.FORTS[:-1], names=TOWNS, hostile=w.FORTS[-1], stronghold=w.HOSTILE["name"],
                camps=w.PLACES, foes=[", ".join(foe_names(i)) for i in range(len(w.ENEMIES))],
                movers=w.MOBILE, chests=w.CHESTS, mines=w.MINES,
                sites=[[s["position"], s["name"]] for s in (*w.SHOPS, *w.RUINS)])


def label(e, a, b, x, group, guards, stats):
    if e == 7 and (x[0] >> 8 & 4095 or 4096) > march.MAX_DAYS:
        return "Конец последнего дня"
    if e == 1:
        return "Постройка · " + w.ACADEMY.buildings[b]["name"]
    if e == 4:
        return "Наём · " + w.UNITS[lanes(x, 1, 16)[b]].name
    if e == 6:
        return f"Открыт тайник № {a+1}"
    if e == 8:
        return f"Повышение · {w.UNITS[b].name} · ур. {w.UNITS[b].level}"
    if e == 9:
        return ("Осада · " if guards else "Бой · ") + foe(a)
    if e == 10:
        return f"Раунд {a+1} · {foe(group)}"
    if e in (11, 12, 26, 27):
        actor = lanes(x, 11, 27) if e in (12, 27) else lanes(x, 13, 20)
        name = w.UNITS[actor[a]].name
        if e == 26:
            return f"{name} пропускает ход"
        if e == 27 or (e == 11 and b == 6):
            return f"{name} защищается"
        if e == 11 and b in (7, 8):
            return name + (" ждёт" if b == 7 else " отступает")
        return name + (" оказывает поддержку" if w.UNITS[actor[a]].role == 3 else " атакует")
    if e == 16:
        return "Победа · " + foe(a)
    if e == 17:
        if stats["decision_limit"]:
            return f"Лимит решений · {stats['map']+stats['battle']:,}".replace(",", " ")
        if stats["capital_losses"]:
            return "Вэйрэст потерян"
        return "Победа в сценарии" if a else "Потеря отряда" if b else "Лимит дней"
    if e == 31:
        return w.RUINS[a]["name"] + f" · +{b} золота"
    if e in (37, 38):
        return ("Изучено · " if e == 37 else "Заклинание · ") + march.MAGIC.rows[a]["name"]
    if e == 41:
        return "Взят город · " + TOWNS[a]
    if e == 48:
        return TOWNS[a] + f" · ур. {b}"
    if e == 49:
        return f"Продажа ценностей · +{b} золота"
    if e in (52, 62):
        return ("На марше · " if e == 52 else "Появление · ") + foe(a)
    if e == 53:
        return TOWNS[x[6]] + " · наём " + w.UNITS[w.ACADEMY.offers[a]].name
    if e == 54:
        revived = b == 1 and x[6] == 8 and lanes(x, 31, 32)[a] == 1
        return TOWNS[x[6]] + (" · воскрешение" if revived else f" · лечение +{b} HP")
    if e == 55:
        return f"Герцог · ур. {a} · {SKILLS[b].name}"
    if e == 56:
        return "Боец принят в отряд" if a else "Боец оставлен в гарнизоне"
    if e == 59:
        return "Потеря поселения · " + TOWNS[a]
    if e == 60:
        return "Нападение · " + foe(a)
    if e == 61:
        return ("Атака отбита" if guards else "Победа Герцога") if b == 1 else "Бой окончен"
    if e == 63:
        return f"Заклинание противника · −{b} HP"
    if e == 64:
        return "Управление · " + TOWNS[a]
    if e == 65:
        return ("Установка жезла" if a else "Наём Баронессы") + f" · −{b} золота"
    if e == 66:
        return ("Вор отравил противника · " if b else "Вор пойман · ") + foe(a)
    return {0: "Легионы выходят из Вэйрэста", 2: "Переход", 3: "Лечение", 5: "Перестановка бойцов",
            7: "Новый день", 13: "Приём в бою", 14: "Выход из боя", 19: "Зелье", 20: "Призыв",
            21: "Действие противника", 22: "Паралич", 25: "Пропуск хода", 28: "Периодический урон",
            30: "Предмет в бою", 32: "Периодический урон", 34: "Выход из боя", 35: "Превращение",
            36: "Построена башня магии", 39: "Призыв", 40: "Завершение призыва", 44: "Найдена вещь",
            47: "Построен храм", 57: "Перестановка в гарнизоне", 58: "Покупка"}.get(e)

def trace_day(header):
    # The last night logs the next morning before any pending defenses resolve.
    # No new strategic day is available beyond the recorded horizon.
    return min(march.MAX_DAYS, (header >> 8 & 4095) or 4096)


def replay(rec):
    stats = rec["stats"]
    group = -1
    summoning = False
    duel = False
    duke = guard = magic = walks = chests = thieves = successes = spells = 0
    frames, choices = [], []
    home = w.cell(w.HOME)
    distances = w.geography()["salt_hops"][w.cell(w.CITIES[w.OBJECTIVE].gate)]
    nearest = int(distances[home])
    visited = {home}
    route_step, route = -1, ""
    for row in rec["rows"]:
        x = list(map(int, row))
        e, day, pos, step = x[0] & 255, trace_day(x[0]), x[0] >> 20 & 8191, x[0] >> 33
        a, b = x[5] & 0xffffffff, x[5] >> 32
        if e == 24:
            if march.GOAL <= a < march.LANDMARK:
                probs = rec["probs"][step-1].tolist()
                choices.append([step, b, probs])
            continue
        if e == 50 and not duel:
            route_step = step
            if b >= w.N:
                route = (*w.RUINS, *w.SHOPS)[b-w.N]["name"]
            elif b == home:
                route = TOWNS[-1]
            elif divmod(b, w.WIDTH) in w.FORTS:
                j = w.FORTS.index(divmod(b, w.WIDTH))
                route = TOWNS[j] if j < 8 else w.HOSTILE["name"]
            else:
                route = GOALS[a]
            continue
        if e == 2:
            walks += 1
            visited.add(pos)
            nearest = min(nearest, int(distances[pos]))
        if e == 39:
            summoning = True
        if e == 40:
            summoning = False
        if e in (60, 9):
            group = a
        if e == 9:
            duel = True
        if e == 61:
            duel = False
        defending = x[47] >> 30 & 1
        fort = x[47] >> 31 & 15
        if e == 16:
            if summoning or group < 0:
                magic += 1
            elif defending:
                guard += 1
            else:
                duke += 1
        if e == 66:
            thieves += 1
            successes += b
        if e == 6:
            chests += 1
        if e == 38:
            spells += 1
        title = label(e, a, b, x, group, defending, stats)
        if not title:
            continue
        if e == 2:
            title = "Путь · " + route if route_step == step else "Отдельный шаг"
        if e == 61 and summoning:
            title = "Исход боя призванного отряда"
        if not summoning and (not defending or e in (60, 61, 16)):
            party = army(lanes(x, 1, 16), lanes(x, 2, 17))
            gold = x[8] >> 48
        garrison = army(lanes(x, 44, 45), lanes(x, 31, 32))
        enemy = []
        active = []
        if e in TACTICAL:
            active = army(lanes(x, 13, 20), lanes(x, 2, 17))
            enemy = army(lanes(x, 11, 27), lanes(x, 6, 28))
            if defending and fort == 8:
                garrison = active
            elif not defending and not summoning:
                party = active
        mask = x[7] | (x[18] << 64) | (x[29] << 128)
        opened = x[46] | ((x[47] & 255) << 64)
        frames.append(dict(e=e, a=a, day=day, pos=pos, step=step, title=title, group=group,
                           guards=fort if defending else -1, gold=gold, duke=duke, guard=guard, other=magic,
                           party=party, garrison=garrison, foe=enemy, active=active if summoning or (defending and fort != 8) else [],
                           alive=hex(mask), opened=hex(opened), towns=x[19] >> 42 & 255, rods=x[47] >> 8 & 131071,
                           mobiles=[x[34+i//4] >> (16*(i%4)) & 65535 for i in range(len(w.MOBILE))],
                           walk=walks, repeat=walks+1-len(visited), chests=chests, spells=spells,
                           thieves=thieves, successes=successes, dist=int(distances[pos]), nearest=nearest))
        if e == 61:
            group = -1
    expected = dict(goals=len(choices), walks=walks, defeated=duke+guard+magic, garrison_wins=guard,
                    spell_kills=stats["spell_kills"], bags_opened=chests, thief_success=successes,
                    thief_uses=thieves, spell_casts=spells, final_gold=gold)
    if (any(stats[k] != v for k, v in expected.items()) or magic != stats["spell_kills"] + stats["summon_wins"]
            or frames[0]["e"] != 0 or frames[-1]["e"] != 17 or frames[-1]["step"] != stats["map"] + stats["battle"]):
        raise ValueError(f"S143 replay does not match the saved record: {expected}")
    used = {u for s in frames for arr in ("party", "garrison", "foe", "active") for _, u, _ in s[arr]}
    units = {u: [w.UNITS[u].name, w.UNITS[u].level] for u in used}
    return dict(steps=frames, choices=choices, goals=GOALS, units=units, board=board(), mode=rec["mode"],
                seed=rec["seed"], sha=rec["sha"], trial=rec["index"], mapSteps=stats["map"], battleSteps=stats["battle"])


def export(run, mode, index, output):
    if json.loads((run / "clock.json").read_bytes())["objective"] != march.WILD:
        raise ValueError("Expected a completed wild_mountains run")
    payload = replay(replay80.cached(run, mode, index))
    template = Path(__file__).with_name("wild_replay.html").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    if template.count("/*S143_DATA*/null") != 1:
        raise ValueError("Missing or repeated replay data slot")
    output.write_text(template.replace("/*S143_DATA*/null", data), encoding="utf-8")
    last = payload["steps"][-1]
    print(output, len(payload["steps"]), "frames", last["day"], last["duke"], last["guard"], last["step"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--mode", choices=("greedy", "sampled"), default="sampled")
    cli.add_argument("--index", type=int, required=True)
    cli.add_argument("--output", type=Path)
    opt = cli.parse_args()
    export(opt.run, opt.mode, opt.index, opt.output or opt.run / f"replay-{opt.mode}-{opt.index}.html")
