"""Assemble the offline index and a compact summary from verified mission exports."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from saga_rules import GOALS, NAMES, TITLES


def read(path):
    return json.loads(path.read_bytes())


def number(n,decimals=0):
    return f"{n:,.{decimals}f}".replace(",","\u202f").replace(".",",")


def episode_progress(p,i,hero):
    if i==1:
        # Older S100 exports lack XP. A re-export can supply this fact
        # without silently altering the starts that were actually trained.
        if "xp" not in hero and (p/"duke-xp.json").exists():
            from saga_carry import matches
            updated=read(p/"duke-xp.json")
            if not matches(updated,hero):
                raise ValueError("S100 XP snapshot does not match the recorded victory")
            hero=updated
        return dict(end_xp=hero.get("xp"),level=hero["level"])
    import numpy as np
    with np.load(p/"replay.npz",allow_pickle=False) as tape:
        rows=tape["rows"]
    def xp(x):
        j=(int(x[7])>>16)&255
        if j>=6 or int(x[0])&255 not in (0,17):
            raise ValueError(f"Bad Duke frame in {p}")
        return (int(x[3 if j<3 else 4])>>(16*(j%3)))&65535
    return dict(start_xp=xp(rows[0]),end_xp=xp(rows[-1]))


def first_results(previous, source):
    """Put the older S100 counters on the field-party basis used by S101–S106."""
    modes={k:{z:source[k][z] for z in ("episodes","wins")} for k in ("sampled","greedy")}
    if not (previous/"outcomes.npz").is_file():
        return modes
    import numpy as np
    with np.load(previous/"outcomes.npz",allow_pickle=False) as data:
        columns=list(data["counters"])
        for mode,stats in modes.items():
            a=data[mode]
            def column(key, a=a):
                return a[:,columns.index(key)].astype(np.int64)
            if len(a)!=stats["episodes"] or column("wins").sum()!=stats["wins"]:
                raise ValueError(f"S100 {mode} totals do not match its saved evaluation")
            direct=column("duke_wins")
            field=direct+column("summon_wins")+column("spell_kills")
            defense=column("garrison_wins")
            if not np.array_equal(field+defense,column("defeated")):
                raise ValueError("S100 battlefield and defense totals disagree")
            stats.update(day=float(1+column("nights").mean()),victories=float(field.mean()),
                         max_victories=int(field.max()),duke=float(field.mean()),guard_wins=float(defense.mean()),
                         direct_duke=float(direct.mean()),max_direct_duke=int(direct.max()))
            if "duke_"+mode in data:
                details=data["duke_"+mode]
                names=data["details"].tolist()
                winners=details[column("wins")==1]
                levels=winners[:,names.index("level")]
                stats["winning_dukes"]={}
                for level in np.unique(levels):
                    xp=winners[levels==level,names.index("xp")]
                    stats["winning_dukes"][str(level)]=dict(count=len(xp),mean_xp=float(xp.mean()),max_xp=int(xp.max()))
    return modes


def first_training(p):
    """Use a fresh S100 result recorded inside the course directory."""
    data=read(p/"final.json")
    if data["objective"]!=NAMES[0] or data["hero"]!="duke" or data["initialization"]!="fresh":
        raise ValueError(f"Unexpected first mission in {p}")
    training=data["training"]
    modes={k:dict(episodes=data[k]["episodes"],wins=data[k]["totals"]["wins"])
           for k in ("sampled","greedy")}
    return dict(train_seconds=data["budget"],seconds=data["before_final_check"],
                training_steps=training["steps"],episodes=training["episodes"],
                updates=data["updates"],speed=training["steps_per_second"],
                device=data["device"],training_wins=training["totals"]["wins"],
                holdout={"final":first_results(p,modes)},advanced=True,duke_from=None,
                skipped=[],replay=read(p/"duke.json")["episode"])


def winner_details(p, row):
    """Keep winning-party means separate from means over all holdout games."""
    import numpy as np
    stats=row["holdout"]["final"]["sampled"]
    levels=stats.get("winning_dukes")
    if not levels or not (p/"outcomes.npz").is_file():
        return
    with np.load(p/"outcomes.npz",allow_pickle=False) as data:
        if row["mission"]==1:
            if "duke_sampled" not in data or row["source"]!="fresh":
                return
            from seal_handoff import DETAILS, board, carry, inventory
            if data["details"].tolist()!=list(DETAILS):
                raise ValueError(f"Unknown S100 inventory format in {p}")
            counters=dict(zip(data["counters"],data["sampled"].T,strict=True))
            won=counters["wins"]==1
            duke=(counters["duke_wins"]+counters["summon_wins"]+counters["spell_kills"])[won]
            heroes=data["duke_sampled"][won]
            level=heroes[:,0]
            gained=heroes[:,1].astype(np.int64)
            for u in board.UNITS:
                if u.number==70 and u.level<int(level.max()):
                    gained+=(level>u.level)*u.threshold
            gear=carry.gear.Equipment.from_sources(board.SOURCES,0)
            prices=carry.gear.sale_prices()
            # Decode each distinct end-of-game bag once, preserving duplicates.
            _,idx,back=np.unique(heroes[:,2:],axis=0,return_index=True,return_inverse=True)
            items=np.array([len(inventory(heroes[j],gear,prices)) for j in idx])[back.ravel()]
            beth=None
        else:
            a=dict(zip(data["fields"],data["final_sampled"].T,strict=True))
            if not {"items","duke_xp_gained"}<=a.keys():
                return
            won=a["won"]==1
            level,duke,gained,items=(a[k][won] for k in ("level","duke","duke_xp_gained","items"))
            beth=a["beth"][won] if row["mission"] in (2,3) else None
    if len(won)!=stats["episodes"] or len(level)!=stats["wins"]:
        raise ValueError(f"Wrong sampled winner count in {p}")
    for key,group in levels.items():
        use=level==int(key)
        if int(use.sum())!=group["count"]:
            raise ValueError(f"Winning Duke count disagrees for level {key} in {p}")
        group.update(duke=float(duke[use].mean()),gained=float(gained[use].mean()),
                     five_items=int((items[use]>=5).sum()))
        if beth is not None:
            group["beth"]=float(beth[use].mean())


def summarize(course,previous):
    from saga_carry import read as read_duke
    results=[]
    won_duke=None
    for i,name in enumerate(NAMES,1):
        p=course/f"{i:02d}-{name}"
        if i==1:
            if previous:
                source=read(previous/"summary.json")
                if source["objective"]!=name or source["hero"]!="duke":
                    raise ValueError("Selected starting episode is not the first Legions mission")
                d=dict(train_seconds=source['budget'],training_steps=source["steps"],
                       episodes=source["episodes"],updates=source["updates"],speed=source["active_speed"],
                       device=source["device"],training_wins=None,holdout={"final":first_results(previous,source)},
                       advanced=True,duke_from=None,skipped=[],replay=read(p/"duke.json")["episode"])
                (p/"origin.json").write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n","utf8")
            fresh=(p/"final.json").is_file() and previous is None
            d=first_training(p) if fresh else read(p/"origin.json")
        else:
            if not (p/"final.json").exists():
                break
            d=read(p/"final.json")
            if d["mission"]!=i or d["map"]!=name or read(p/"status.json")["phase"]!="complete":
                raise ValueError(f"Wrong mission {p}")
            if won_duke!=read(p/"start.json") or won_duke["mission"]!=d["duke_from"]:
                raise ValueError(f"Broken handoff into {p}")
            if d["skipped"]!=list(range(won_duke["mission"]+1,i)):
                raise ValueError(f"Missing skip note for {p}")
            if not d["advanced"] and read(p/"unchanged.json")!=won_duke:
                raise ValueError(f"Unsuccessful episode changed the Duke in {p}")
        r=d["replay"]
        if bool(r["won"])!=d["advanced"]:
            raise ValueError(f"Replay does not match outcome in {p}")
        if d["advanced"]:
            won_duke=read_duke(p/"duke.json",i+1)
            if (not won_duke["episode"]["won"] or won_duke["mission"]!=i or
                won_duke["episode"]["sha256"]!=r["sha256"]):
                raise ValueError(f"Inconsistent winning Duke from {p}")
        if not (p/"replay.html").is_file():
            raise FileNotFoundError(p/"replay.html")
        v={k:d[k] for k in ("train_seconds","training_steps","episodes","updates","speed",
                           "training_wins","advanced","duke_from","skipped","device")}
        v.update(mission=i,map=name,title=TITLES[i-1],source="previous" if i==1 and not fresh else "fresh",
                 goal=GOALS[i-1],duration=d.get("seconds"),missing_seconds=d.get("unrecovered_seconds",0),
                 replay={k:t for k,t in r.items() if k not in ("scenario",)},
                 path=p.name+"/replay.html",duke={k:won_duke[k] for k in ("mission","level","skills","items")})
        v["duke"]["eligible_count"]=len(won_duke["eligible"])
        if "item_prices" in won_duke:
            v["duke"]["item_prices"]=won_duke["item_prices"]
        v["duke"].update(xp=won_duke.get("xp",0),schema=won_duke["schema"])
        v["replay"].update(episode_progress(p,i,won_duke))
        if (p/"ordinary.html").is_file():
            v["ordinary"]=p.name+"/ordinary.html"
        if i>1 and v["replay"]["start_xp"]!=results[d["duke_from"]-1]["duke"]["xp"]:
            raise ValueError(f"Wrong starting XP in {p}")
        if d["advanced"] and "xp" in won_duke and v["replay"]["end_xp"]!=won_duke["xp"]:
            raise ValueError(f"Wrong transferred XP from {p}")
        v["holdout"]={ck:{kind:{**{k:x for k,x in stats.items() if k!="win_rate"},
                                "rate":stats["wins"]/stats["episodes"]} for kind,stats in a.items()}
                      for ck,a in d["holdout"].items()}
        if i==1 and fresh:
            meta=read(p/"final.json")
            v.update(confirmed_seconds=meta["training"]["seconds"],batch=meta["args"]["batch"],
                     seed=meta["seed"],days=meta["days"],decision_limit=meta["limit"],
                     algorithm=meta["algorithm"],context_routes=meta["fog_of_war"]["contextual_routes"])
        if i>1:
            v.update(confirmed_seconds=d["seconds"]-v["missing_seconds"],
                     batch=d["params"]["batch"],seed=d["params"]["seed"],
                     days=d["days"],decision_limit=d["limit"],algorithm=d["algorithm"],
                     context_routes=d.get("context_routes",False))
            if "duke_rewards" in d:
                v["duke_rewards"]=d["duke_rewards"]
            if "duke_schedule" in d:
                v.update(duke_schedule=d["duke_schedule"],duke_switch=d.get("duke_switch"))
        winner_details(p,v)
        results.append(v)
    return results


def transitions(rows):
    """Group starts by their actual source. A skip never samples the bag again."""
    if len(rows)<2:
        return ""
    import march_equipment as gear
    from march_map import POTION_BY_KEY
    from march_skills import SKILLS
    names={k:v["name"] for k,v in gear.ITEMS.items()}
    names.update(read(Path(__file__).with_name("saga_items.json")))
    names.update({k:v["name"] for k,v in POTION_BY_KEY.items()})
    skills={s.key:s.name for s in SKILLS}
    starts={}
    for r in rows[1:]:
        starts.setdefault(r["duke_from"],[]).append(r["mission"])
    lines=[]
    for source,destinations in starts.items():
        hero=rows[source-1]["duke"]
        abilities=", ".join(escape(skills[key]) for key in hero["skills"]) or "Нет навыков"
        counts=Counter((v["key"],v.get("charges")) for v in hero["items"])
        prices={v["key"]:p for v,p in zip(hero["items"],hero.get("item_prices",[]))}
        items=[]
        for (key,charges),copies in counts.items():
            label=escape(names[key])
            if copies>1:
                label+=f" × {copies}"
            if charges is not None:
                label+=f" <small>(заряды · {charges})</small>"
            if key in prices:
                label+=f' <small>({number(copies*prices[key])} зол.)</small>'
            items.append(label)
        route=", ".join(map(str,destinations))
        final_xp=rows[source-1]["replay"]["end_xp"]
        xp_label=(f'{hero["xp"]} XP' if final_xp is None or final_xp==hero["xp"]
                  else f'{final_xp} XP → {hero["xp"]} XP')
        lines.append(f'''<article class="transfer">
        <div><small>Из победы в миссии {source}</small><strong>Герцог · уровень {hero["level"]}</strong><small>{xp_label}</small></div>
        <div><small>Навыки</small>{abilities}</div>
        <div><small>Предметы · {len(hero["items"])} из {hero["eligible_count"]}</small>{", ".join(items) or "Нет предметов"}</div>
        <div><small>Старт миссий</small><strong>{route}</strong></div></article>''')
    note=('<p>В этой серии использовались старые снимки. В них сохранялись уровень и навыки, но обнулялся опыт до следующего уровня. Стрелка показывает опыт на финише и на следующем старте.</p>'
          if any(rows[i-1]["duke"]["schema"]==1 for i in starts) else "")
    selection=("до пяти самых дорогих предметов" if rows[0]["duke"]["schema"]>=3
               else "до трёх случайных предметов")
    return f'''<div id="duke"><h2>Переходы Герцога</h2>{note}
        <p>После победы Герцог берёт с собой {selection} из своего снаряжения и сумки. Одинаковые вещи считаются поштучно. После неудачной миссии он начинает следующую с прежним набором.</p>
        {"".join(lines)}</div>'''


def row(v):
    i=v["mission"]
    f=v["holdout"]["final"]
    r=v["replay"]
    if i==1:
        note="Герцог I уровня" if v["source"]=="fresh" else "Прежний победный прогон"
    else:
        note=f'Герцог из миссии {v["duke_from"]}'
        if v["skipped"]:
            note+=" · пропущено "+", ".join(map(str,v["skipped"]))
    outcome="Победа" if v["advanced"] else "Попытка"
    label=outcome+f' · день {r["day"]}'
    items="".join(f'<span title="{number(f[k]["wins"])} из {number(f[k]["episodes"])}">'
                  f'<small>{caption}</small>{number(f[k]["rate"]*100,2)}%</span>'
                  for k,caption in (("sampled","По вероятностям"),("greedy","По максимуму")))
    speed=number(v["speed"]/1e6,2)
    return f'''<a href="{v['path']}" class="mission">
        <b class="id">{i:02d}</b>
        <div class="name"><h2>{escape(v["title"])}</h2><p>{escape(v["goal"])}</p><small>{note} · {speed} млн реш./с</small></div>
        <div class="rates">{items}</div>
        <div class="result {'win' if v["advanced"] else ''}">{label}<small class="ending">Герцог · ур. {r["level"]}{' · '+str(r["end_xp"])+' XP' if r["end_xp"] is not None else ''}</small><small>Смотреть повтор <b>›</b></small></div>
        </a>'''


def battles(rows):
    lines=[]
    for r in rows:
        s=r["holdout"]["final"]["sampled"]
        if "victories" not in s:
            continue
        ordinary=(f'<br><a href="{escape(r["ordinary"])}">Обычная партия ›</a>' if "ordinary" in r else "")
        cells=(number(s["day"],1),number(s["victories"],2),number(s["max_victories"]),
               number(s["direct_duke"],2) if "direct_duke" in s else "—",
               number(s["duke"],2),number(s["beth"],2) if r["mission"] in (2,3) and "beth" in s else "—",
               number(s["guard_wins"],2),number(s["victories"]+s["guard_wins"],2))
        lines.append(f'<tr><th scope="row">{r["mission"]}. {escape(r["title"])}{ordinary}</th>'+
                     ''.join(f'<td>{val}</td>' for val in cells)+'</tr>')
    if not lines:
        return ""
    return f'''<div class="battles"><h2>Сколько отрядов разбили Легионы</h2>
    <p>Проверочные партии итоговой модели с выбором по вероятностям. Все показатели усреднены по партиям, кроме максимума полевых побед.</p>
    <div class="hscroll"><table><thead><tr><th>Миссия</th><th>Дней</th><th>В поле</th>
    <th>Макс. в поле</th><th>Отряд Герцога</th><th>Герцог с магией</th><th>Бетрезен</th><th>Оборона</th><th>Всего</th></tr></thead>
    <tbody>{"".join(lines)}</tbody></table></div>
    <p>У Герцога отдельно показаны победы его отряда в бою и суммарный результат с заклинаниями и призывом. Обе величины уже входят в полевые победы. Оборона учитывает гарнизоны и Баронессу.</p></div>'''


def winning_heroes(rows):
    lines=[]
    for r in rows:
        stats=r["holdout"]["final"]["sampled"]
        for level,h in sorted(stats.get("winning_dukes",{}).items(),key=lambda kv:int(kv[0])):
            cells=(level,number(h["count"]),number(100*h["count"]/stats["wins"],1)+"%",
                   number(h["mean_xp"],1),number(h["max_xp"]),
                   number(h["gained"],1) if "gained" in h else "—",
                   number(h["duke"],2) if "duke" in h else "—",
                   number(h["beth"],2) if "beth" in h else "—",
                   number(100*h["five_items"]/h["count"],1)+"%" if "five_items" in h else "—")
            lines.append(f'<tr><th scope="row">{r["mission"]}. {escape(r["title"])}</th>'+
                         ''.join(f'<td>{val}</td>' for val in cells)+'</tr>')
    if not lines:
        return ""
    return f'''<div class="battles"><h2>Герцог в победных партиях</h2>
    <p>Доля среди побед итоговой модели при выборе по вероятностям. В каждой строке собраны победители с одним и тем же уровнем Герцога.</p>
    <div class="hscroll"><table><thead><tr><th>Миссия</th><th>Уровень</th><th>Побед</th>
    <th>Доля</th><th>Ср. XP</th><th>Макс. XP</th><th>Прирост XP</th><th>Герцог</th><th>Бетрезен</th><th>5+ вещей</th></tr></thead>
    <tbody>{"".join(lines)}</tbody></table></div>
    <p>Средний и максимальный опыт указаны внутри уровня. Прирост учитывает опыт за всю миссию, включая переходы между уровнями. У героев показано среднее число разбитых отрядов с учётом магии. Последняя колонка показывает, как часто у Герцога оставалось хотя бы пять пригодных для переноса вещей.</p></div>'''


def inventory_tables(course, rows):
    """Reconcile the ranked bag of each selected winner, including stacks."""
    from saga_carry import price
    import march_equipment as gear
    from march_map import POTION_BY_KEY
    names={k:v["name"] for k,v in gear.ITEMS.items()}
    names.update(read(Path(__file__).with_name("saga_items.json")))
    names.update({k:v["name"] for k,v in POTION_BY_KEY.items()})
    tables=[]
    for r in rows:
        if not r["advanced"] or r["duke"]["schema"]<3:
            continue
        hero=read((course/r["path"]).parent/"duke.json")
        def copies(key, hero=hero):
            return Counter((v["key"],v.get("charges")) for v in hero[key])
        selected=copies("items")
        lines=[]
        for (key,left),qty in copies("eligible").items():
            label=escape(names[key])
            if left is not None:
                label+=f' · зарядов {left}'
            cost=price(dict(key=key))
            chosen=selected[key,left]
            cells=(number(cost),number(qty),number(chosen),number(chosen*cost))
            lines.append(f'<tr><th scope="row">{label}</th>'+
                         ''.join(f'<td>{val}</td>' for val in cells)+'</tr>')
        amount=number(sum(hero["item_prices"]))
        tables.append(f'''<details><summary>{r["mission"]}. {escape(r["title"])} · день {r["replay"]["day"]} ·
        выбрано {len(hero["items"])} из {len(hero["eligible"])} · {amount} зол.</summary>
        <div class="hscroll"><table><thead><tr><th>Вещь</th><th>Цена за штуку</th><th>В наличии</th>
        <th>Выбрано</th><th>Стоимость выбранных</th></tr></thead><tbody>{"".join(lines)}</tbody></table></div>
        </details>''')
    if not tables:
        return ""
    return f'''<div class="battles" id="inventory"><h2>Что осталось у Герцога</h2>
    <p>Инвентарь выбранного победителя на последнем кадре. Надетые вещи учтены.
    Указаны цены из каталога. Каждая копия занимает одно из пяти мест.
    Проданные, квестовые и израсходованные предметы исключены.</p>{"".join(tables)}</div>'''


def index(course,previous=None):
    rows=summarize(course,previous)
    trained=[x for x in rows if x["source"]=="fresh"]
    total=sum(x["training_steps"] for x in trained)
    wins=sum(x["advanced"] for x in rows)
    day=rows[0]["replay"]["day"]
    seconds={x["train_seconds"] for x in trained} or {rows[0]["train_seconds"]}
    scope="в этой серии" if rows[0]["source"]=="fresh" else "в миссиях 2–7"
    origin=("В первой миссии Герцог начал поход с I уровня. В каждой миссии" if rows[0]["source"]=="fresh" else
            f"В первой миссии использована прежняя победа на {day}-й день. В каждой следующей миссии")
    budget=next(iter(seconds)) if len(seconds)==1 else None
    timer=("По карте" if budget is None else
           f"{number(budget//60)} мин" if not budget%60 else f"{number(budget,1)} с")
    body="\n".join(map(row,rows))
    notes=[]
    schedules={}
    for entry in rows:
        if entry.get("duke_switch"):
            switch=entry["duke_switch"]
            notes.append(f'Миссия {entry["mission"]} · Через {number(switch["seconds"],2)} с награда за '
                         f'очко опыта Герцога выросла с 1/32 до 1/8. С этого момента за победу дополнительно '
                         f'начислялся весь заработанный опыт. За время обучения до смены было '
                         f'{number(switch["wins"])} побед, после неё — {number(entry["training_wins"]-switch["wins"])}.')
        elif "duke_rewards" in entry:
            terms=entry["duke_rewards"]
            rule=(terms["xp"],terms.get("win_xp",0),terms["level"],terms["leadership"])
            schedules.setdefault(rule,[]).append(str(entry["mission"]))
        if entry["missing_seconds"]:
            notes.append(f'В миссии {entry["mission"]} учтены сбои CUDA. '
                f'{number(entry["missing_seconds"],1)} с из бюджета не вошли в сохранённые обновления.')
        if not entry["advanced"]:
            notes.append(f'Миссия {entry["mission"]} закончилась без побед. Сохранён Герцог миссии {entry["duke"]["mission"]}.')
    for (xp,win,level,skill),missions in schedules.items():
        label=("Миссия " if len(missions)==1 else "Миссии ")+", ".join(missions)
        amount=number(xp,5).rstrip("0").rstrip(",")
        bonus=(f" К награде за победу прибавляется ещё {number(win)} за каждое очко опыта этой миссии."
               if win else " За опыт при победе отдельной доплаты нет.")
        notes.append(f"{label} · За каждое очко опыта Герцога даётся {amount}, за уровень {level}, за ранг Лидерства {skill}.{bonus}")
    notes="".join("<p>"+s+"</p>" for s in notes)
    label="Сага Легионов"
    page=f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{label} · CUDA March</title><style>{STYLE}</style></head>
<body><main><header><span>Disciples II &nbsp; / &nbsp; Легионы Проклятых</span><span>CUDA March &nbsp; · &nbsp; PPO</span></header>
<h1>{label}</h1>
<p class="intro">Семь миссий и один Герцог. Выберите поход, чтобы пройти его по дням, открыть любой бой или разобрать решение агента.</p>
<section><div><b>{wins} из 7</b><small>Победных повторов</small></div>
<div><b>{number(total/1e9,2)} млрд</b><small>Подтверждённых решений {scope}</small></div>
<div><b>{timer}</b><small>Бюджет на миссию</small></div></section>
<div class="legend"><span>Миссия и цель</span><span>Победы итоговой PPO</span><span>Запись</span></div>
{body}
{battles(rows)}
{winning_heroes(rows)}
{transitions(rows)}
{inventory_tables(course,rows)}
<footer><h2>Как читать результаты</h2>
<p>Проценты показывают долю побед итоговой модели в новых партиях. В первом режиме действие разыгрывается по вероятностям PPO, во втором выбирается самое вероятное. Наведите курсор на результат, чтобы увидеть число побед. Успешный повтор может быть записан на более раннем этапе обучения.</p>
<p>Скорость учитывает время подтверждённых обновлений. Сборка и финальные проверки в бюджет не входят. В первой миссии в него входят промежуточные замеры.</p>
<p>{origin} PPO обучалась с нуля, без бота и эволюции. Веса между картами не переносятся.</p>{notes}
<a href="summary.json">Метрики и данные переходов · JSON</a></footer>
</main></body></html>'''
    (course/"index.html").write_text(page,"utf8")
    (course/"summary.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False)+"\n","utf8")
    print(f'{len(rows)} replays, {wins} won, {total:,} new training decisions')


STYLE="""
:root{color-scheme:dark;--text:#f6edd8;--gold:#eab97a;--faint:#a5b7b2;--line:#36423d}
*{box-sizing:border-box}
body{margin:0;color:var(--text);background:radial-gradient(ellipse at 10% 12%,#3b2a1c44,transparent 58%),#0d1414;
font:16px/1.5 "Segoe UI",sans-serif}main{width:min(1120px,93%);margin:0 auto 60px}a{color:inherit;text-decoration:none}
header,.legend{display:flex;justify-content:space-between;font-size:.81rem;text-transform:uppercase;
color:var(--gold);letter-spacing:.13em;gap:12px}
header{border-bottom:1px solid var(--line);padding:30px 0 25px}
h1,h2,.id,section b{font:normal 26px/1.17 Georgia,serif;margin:0}
h1{font-size:clamp(39px,6.2vw,72px);margin-top:42px}
p{margin:6px 0 0}.intro{font-size:1.13rem;max-width:730px;color:#c3ceca;margin-top:12px}
small,.mission p{display:block;color:var(--faint)}small{font-size:.875rem}
section{margin:30px 0;display:grid;grid-template-columns:1fr 1.7fr 1fr;gap:12px}
section>div,.mission{background:#192220;border:1px solid var(--line);border-radius:11px;padding:22px}
section b{font-size:clamp(23px,3vw,34px);color:var(--gold)}
.battles{margin-top:42px}.battles p{color:var(--faint)}.battles a{color:var(--gold);font-size:.87rem}
.hscroll{max-width:100%;overflow-x:auto;margin:15px 0}
.battles table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
.battles td,.battles th{border-bottom:1px solid var(--line);font-weight:400;text-align:right;padding:10px 12px}
.battles thead,.battles td:last-child{color:var(--gold)}.battles th:first-child{text-align:left}
.battles tbody tr:hover{background:#192220}
#inventory details{border-bottom:1px solid var(--line);padding:12px 0}
#inventory summary{cursor:pointer;color:var(--gold);line-height:1.55}
#inventory summary:hover{text-decoration:underline}
section small{margin-top:7px}.mission,.legend{display:grid;grid-template-columns:48px minmax(0,1.9fr) 1fr .85fr;align-items:center;gap:18px}
.legend{padding:10px 24px;color:var(--faint);font-size:.72rem}.legend span:first-child{grid-column:span 2}
.mission{margin:0 0 10px;transition:background .16s ease,border-color .16s ease}
.mission:hover,.mission:focus-visible{background:#232d28;border-color:var(--gold)}
.mission p{font-size:.95rem;margin:5px 0}.id{font-size:30px;color:#d7ac73}.result{color:#dfac82}
.win{color:#b4d7b4}.rates,.result{font-weight:600;font-size:1.08rem;font-variant-numeric:tabular-nums}
.rates{display:grid;gap:4px}.rates span{display:flex;align-items:baseline;justify-content:space-between;gap:6px}
.rates small,.result small{font-weight:400;margin-top:4px}.result small,footer a{color:var(--gold)}
footer{color:var(--faint);border-top:1px solid var(--line);margin:34px 0 0;padding:24px 0 0}footer h2{color:var(--text)}
footer a{display:inline-block;margin-top:18px}
#duke{padding-top:32px}#duke p{max-width:780px;color:var(--faint);margin:10px 0 20px}
.transfer{display:grid;grid-template-columns:1.04fr 1.33fr 1.7fr .63fr;gap:12px;padding:17px 4px;
border-top:1px solid var(--line);overflow-wrap:anywhere}
.transfer strong{color:var(--gold);font-weight:600}.transfer div>small:first-child{margin-bottom:4px}
.transfer div:nth-child(3) small:not(:first-child){display:inline}.result .ending{color:var(--faint)}
@media(max-width:850px){.transfer{grid-template-columns:1fr 1.6fr}
.transfer div:nth-child(4){grid-column:1;grid-row:2}.transfer div:nth-child(3){grid-column:2}}
@media(max-width:540px){.transfer{grid-template-columns:minmax(0,1.3fr) minmax(0,1fr)}
.transfer div:nth-child(4){grid-column:2;grid-row:1;text-align:right}
.transfer div:nth-child(2),.transfer div:nth-child(3){grid-column:1/-1}}
@media(max-width:850px){.legend{display:none}.mission{grid-template-columns:34px minmax(0,1fr) minmax(122px,.57fr);gap:10px;padding:16px}
.name{grid-column:span 2}.rates{grid-column:2}.rates,.result{font-size:1rem}section>div{padding:12px}}
@media(max-width:540px){section{grid-template-columns:1fr 1fr;gap:7px}section>div:nth-child(2){grid-column:span 2;grid-row:2}
header{font-size:.68rem;letter-spacing:.07em;padding:19px 0}header span+span{text-align:right}
.mission{grid-template-columns:1fr 1fr;gap:12px;padding:16px}.name,.rates{grid-column:1/-1}.id{font-size:20px}
.rates{grid-template-columns:1fr 1fr}.rates span{display:block}.result{grid-column:1/-1;border-top:1px solid var(--line);padding-top:10px}
h1{margin-top:24px}h2{font-size:23px}.intro{font-size:1rem}.rates,.result{font-size:.91rem}small{font-size:.78rem}}
"""


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("course",type=Path)
    cli.add_argument("--previous",type=Path,help="Existing Broken Seal training folder for the first import")
    args=cli.parse_args()
    index(args.course,args.previous)
