"""Export an S106 specialist tape in the existing offline Legions player.

The policy picks a strategy once per episode. Its within-episode actions
have no PPO logits, so the inspector shows legal alternatives and the
recorded choice. No second simulation or GPU context is needed.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import march as m
import march_equipment as gear
import march_skills as skills
import prince_cuda as pc
import saga_replay as sr
import saga_site as site


def _record(genome, seed, index, z, rows, b):
    genome = np.asarray(genome, dtype=np.int32)
    z = np.asarray(z)
    rows = np.asarray(rows, dtype=np.uint64)
    if (b is not m.board or b.MISSION != 7 or b.CARRY["mission"] != 0
            or b.CARRY["level"] != 1 or b.HOME != (12, 16)):
        raise ValueError("This report requires the active S106 board and a fresh Duke")
    if (genome.shape != (pc.WIDTH,) or z.shape != (pc.NSTAT,)
            or rows.shape != (int(z[42]), m.TRACE_WORDS) or not 1 < len(rows) < 131072):
        raise ValueError("Invalid S106 genome, outcome or tape dimensions")
    sr.verify_start(b, rows)
    last = list(map(int, rows[-1]))
    if ((int(rows[0, 0]) >> 20) & 16383 != b.cell(b.HOME)
            or (last[0] & 255) != 17 or (last[5] & 0xffffffff) != z[1]
            or (last[86] & 1) != z[0] or z[0] != (z[1] == 7) or z[24] or z[25] or z[43]
            or (last[41] & 0xffffffff) != z[19] or last[0] >> 34 != z[3]):
        raise ValueError("Inconsistent start, terminal outcome or illegal decision")
    info = sr.describe(z[:len(sr.FIELDS)])
    info.update(zip(pc.FIELDS[len(sr.FIELDS):], map(int, z[len(sr.FIELDS):]), strict=True))
    info.update(seed=int(seed), index=int(index), mode="specialist", scenario=b.scenario_config(),
                sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
                genome_sha256=hashlib.sha256(genome.tobytes()).hexdigest())
    decisions = rows[(rows[:, 0] & 255) == 24]
    submenus = decisions[:, 6]
    visited = np.unique(np.r_[decisions[:, 5] & 0xffffffff, submenus[submenus != 0] // 9])
    if not len(visited) or visited[-1] >= m.STATES:
        raise ValueError("Missing or unknown action menu")
    return dict(metadata=json.dumps(info, ensure_ascii=False), genome=genome, outcome=z,
                fields=np.array(pc.FIELDS), rows=rows, visited=visited, legal=m.inputs()[1][visited])


def _payload(tape, b):
    # decode validates all menu choices, decision indices, checksum, day count,
    # line of sight and mine owners. It accepts a variable-length probability
    # vector. An empty vector indicates the absence of per-menu probabilities.
    frames = site.decode(b, dict(tape, probabilities=[()] * len(tape["visited"])))
    geo = b.geography()
    groups = []
    for j, g in enumerate(b.GROUPS):
        name = g.get("name", "")
        if b.FIELDS <= j < b.RUIN_FIRST:
            name = b.FORTS[j-b.FIELDS]["name"]
        if b.RUIN_FIRST <= j < b.FIRST:
            name = b.RUINS[j-b.RUIN_FIRST]["name"]
        owner = int(b.REG[j, 1])
        idle = b.IDS[j] in {"KC00B4", "KC00B5"} or (
            owner == 1 and j not in b.CONTROL and (j < b.FIELDS or j >= b.FIRST))
        groups.append(dict(key=b.IDS[j], name=name, leader=b.CHIEFS[j], speed=int(b.REG[j, 4]),
                           owner=owner, items=g.get("items", {}), fort=int(b.FORT[j]), idle=idle))
    board = dict(controls=b.CONTROL, heroes=[groups[j]["name"] for j in b.CONTROL],
                 w=b.WIDTH, home=b.HOME, fields=b.FIELDS, first=b.FIRST,
                 store=geo["sg_shop"].ravel().tolist(), loot=b.LOOT, fortLoot=b.FORT_CHEST,
                 target=b.OBJECTIVE, marker=b.MARKER, goals=b.CITY_GOALS, forts=b.FORTS, shops=b.SHOPS,
                 ruins=b.RUINS, ruinFirst=b.RUIN_FIRST, loc=b.LOCATIONS, locID=b.LOC, script=b.EVENTS,
                 mines=b.MINES, caches=b.CHESTS, groups=groups, sides=site.SIDE_LABELS,
                 base=geo["travel_terrain"].ravel().tolist(), blocks=b.SCENARIO["obstacles"],
                 hills=b.SCENARIO["mountains"], watch=geo["sg_watch"].tolist(), changes=[])
    used = {0, 1, *b.ACADEMY.offers}
    for shop, (a, end) in zip(b.SHOPS, b.MARKET, strict=True):
        if shop["kind"] == "mercs":
            used.update(int(row[2]) for row in b.PRICES[a:end])
    for team in frames["teams"]:
        used.update(team["ids"])
    for track in frames["tracks"]:
        for row in track:
            used.update(row[5])
    for event in frames["events"]:
        if "f" in event:
            used.update(event["f"]["id"])
    units = {int(k): site.unit(b, k) for k in sorted(used)}
    labels = {k: site.item_name(k) for k in (*gear.ITEMS, *b.POTIONS)}
    sources = [{k: v for k, v in obj.items() if k not in gear.db.MAGIC_BY_KEY} for obj in b.SOURCES]
    return dict(**frames, menus=site.menus(), views=True, board=board, units=units, groups=b.ENEMIES,
                title=b.SCENARIO["title"], goal=b.SCENARIO["goal"], mission=7, names=labels, cap=b.MAX_HERO,
                goods=b.PRICES, sources=sources, allSources=b.SOURCES, prices=gear.sale_prices(), start=b.CARRY,
                buildings=b.ACADEMY.buildings, allowed=b.BUILD, hire=b.ACADEMY.offers, hireCost=b.ACADEMY.prices,
                gear=[dict(v, name=site.item_name(v["key"])) if v else v for v in m.GEAR.rows],
                tools=[dict(v, name=site.item_name(v["key"])) for v in m.GEAR.tools],
                skills=[v.name for v in skills.SKILLS], spells=[s["name"] for s in m.MAGIC.rows],
                spellIds=[v["id"] for v in m.MAGIC.rows], potionKeys=b.POTIONS,
                spellLevels=m.MAGIC.levels, spellGroups=m.MAGIC.groups,
                days=m.MAX_DAYS, limit=m.LIMIT, training=dict(profile="specialist", budget=0),
                hash=frames["stats"]["sha256"][:12])


_SUMMARY = """
function drawChart(){}
function training(){
 const firstBoss=bosses[0];
 const contact=firstBoss===undefined?'Без боя':'День '+E[firstBoss].day;
 const label=S.won?'Победа':'Поход окончен';
 $('training').innerHTML='<div class="kicker">Принц Ада · CUDA March</div><h1>'+label+' на '+S.day+'-й день</h1>'+
  '<p class="lead">'+(S.won?(S.boss_kill?'Легионы разбили отряд Утера-демона и защитили разлом.':
  'Отряд Утера-демона погиб в бою с другой стороной. Сценарий засчитал победу Легионам.'):
  'Причина завершения похода — '+S.reason_text+'.')+'</p>'+
  '<div class="metrics four">'+[[roman[S.level],'Уровень Герцога'],[num(S.duke),'Побед отряда Герцога'],
  [num(S.steps),'Решений агента'],[num(S.casts),'Заклинаний']].map(([n,k])=>'<div class="pane"><b>'+n+'</b><small>'+k+'</small></div>').join('')+'</div>'+
  '<div class="pane"><h2>Ход миссии</h2>'+compact([['Старт','Виллзаам · Герцог I уровня'],
  ['Получено опыта',num(S.duke_xp_gained)],['Разведано клеток',num(S.explored)],['Первый бой с Утером',contact],
  ['Бои с Утером',S.boss_fights],['Наибольший урон отряду Утера',S.boss_peak+'%']])+
  '<div class="agentlinks"><button data-time="0">К старту</button>'+
  (firstBoss===undefined?'':'<button data-time="'+firstBoss+'">К бою с Утером</button>')+
  '<button data-time="'+last+'">К итогу</button></div></div>'+
  '<div class="pane"><h2>Запись эпизода</h2><p>Показана одна партия. Во всех сражениях и переходах действуют правила сценария. Для этого эпизода выбрана одна стратегия, которая определяет маршрут и действия в зависимости от обстановки.</p>'+
  compact([['Начальное зерно',S.seed],['Индекс эпизода',S.index],['Стратегия',S.genome_sha256.slice(0,12)],
  ['Запись',data.hash],['Лимит дней',data.days],['Лимит решений',num(data.limit)]])+'</div>';
}
"""

_CHOICES = """
function distribution(a,leaf=false){
 const [s,chosen]=leaf?a.sub:[a.s,a.chosen];
 return Array.from({length:9},(_,j)=>j).filter(j=>has(data.states[s][0],j)).map(j=>{
  const selected=chosen===j;
  return '<div class="action-prob '+(selected?'active':'')+'"><div class="row"><span>'+
   (selected?ico('check')+' ':'')+(leaf?subLabel(a,j):label(a,j))+'</span></div></div>';
 }).join('');
}
"""


def _specialize(html):
    # Reuse the standard viewer with its keyboard controls, atlas and combat
    # timeline. Replace only the UI tied to a per-decision neural policy.
    def section(start, end, replacement):
        nonlocal html
        left = html.index(start)
        right = html.index(end, left)
        html = html[:left] + replacement + html[right:]

    section("const metrics=['Победы по вероятностям'", "document.addEventListener('click',ev=>{const el=ev.target.closest('[data-gear]')", _SUMMARY)
    section("function distribution(a,leaf=false)", "function explain()", _CHOICES)
    section(" const p=a.odds[a.chosen]", " const until=A[act+1]", "")
    section(" $('manual').innerHTML=", "\n}", """ $('manual').innerHTML='<div class="pane"><h2>Как читать решение</h2><p>Галочка отмечает выбор агента среди разрешённых действий. Для навыка или заклинания показан и выбор в следующем меню. Нажмите «К этому шагу», чтобы увидеть обстановку на карте.</p></div>';""")
    section(" const start=data.start,d=data.duke;", " const progress=e=>", " const start=data.start;\n")
    section('<h2>Переход Герцога</h2>', " '<details><summary>Все бои за", """<h2>Герцог</h2>'+
 compact([['Старт в столице',progress(E[0])],['Начальные навыки',skillsOf(start)],
 ['К концу эпизода',progress(E[last])],['Итоговые навыки',skillsOf({skill_mask:S.skills})]])+'</div>'+
""")
    for old, new in (
        ("Агент PPO", "Решения"), ("Обучение</a>", "Сводка</a>"), ("Ход обучения", "Сводка эпизода"),
        ("0 минут обучения", "Сводка эпизода"), ("Чистая PPO", "Стратегия агента"),
        ("входные признаки сети, вероятности доступных действий и фактический выбор в партии",
         "доступные действия, выбор агента и его последствия"),
        ("Базовые признаки сети", "Кодировка меню"), ("Вероятности PPO", "Маска действий"),
        ("['Сеть',a.bank+1],['Выбор',S.mode==='sampled'?'По вероятностям':'Максимум'],", ""),
        ("['Вероятность',prop(p)],", ""), ("+' · '+prop(action.odds[action.chosen])", ""),
        ("переход между миссиями", "итоги эпизода"), (" PPO", " агента"),
        ("'Линия Чёрта','Демоническая бездна'", "'Линия Гаргульи','Линия Чёрта'"),
        ("a===1?'Воскрешение в храме':'Лечение в храме'",
         "a===6?'Воскрешение в храме':a===5?'Лечение в храме':potion[a-1]"),
    ):
        html = html.replace(old, new)
    return html


class _Page:
    """Write the specialized player directly, without intermediate site files."""
    def __init__(self, path):
        self.path = path
        self.name = path.name
        self.parent = path.parent

    def __str__(self):
        return str(self.path)

    def write_text(self, html, encoding):
        self.path.write_text(_specialize(html), encoding=encoding)

    def stat(self):
        return self.path.stat()


def build_replay(folder, genome, seed, index, z, rows, b):
    """Save replay.npz and return the Path of the offline replay.html."""
    folder = Path(folder)
    tape = _record(genome, seed, index, z, rows, b)
    payload = _payload(tape, b)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder/"replay.npz", **tape)
    destination = folder/"replay.html"
    site.assemble(payload, _Page(destination))
    return destination
