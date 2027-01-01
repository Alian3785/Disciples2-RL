"""Export one exact CUDA S103 campaign and its PPO measurements for offline review."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import march
import replay80
import salty_map as b


def slots(a,b):
    return [int(word)>>shift & 65535 for word in (a,b) for shift in (0,16,32)]


def landmarks():
    return dict(cap=b.HOME, gate=b.GATE, dragon=b.DRAGONS, gateRadius=b.SCENARIO["objective_radius"],
                empire=b.FORTS[-1],towns=b.FORTS[:-1], key=b.KEY_RUIN,
                camps=b.PLACES, chests=b.CHESTS, movers=b.MOBILE, ruins=b.RUIN_GATE,
                mines=b.MINES,source=b.SOURCE_HASH,
                towers=[s["position"] for s in b.SHOPS],shops=[s["name"] for s in b.SHOPS],siege=b.SIEGE,
                names=[enemy_name(i) for i in range(len(b.PLACES))],
                foes=[", ".join(b.UNITS[k].name for k,_ in row) for row in b.ENEMIES])


def map_rows():
    # The outer sentinel is part of the simulator's coordinates.
    tiles=np.full((b.HEIGHT,b.WIDTH),"#",dtype="U1")
    for y in range(b.HEIGHT):
        for x in range(b.WIDTH):
            if b.walkable(y,x):
                tiles[y,x]="."
    for name,points in b.SCENARIO["terrain"].items():
        for y,x in points:
            if tiles[y,x]==".":
                tiles[y,x]=dict(road="=",water="~",forest="*")[name]
    for s in (*b.RUINS,*b.SHOPS):
        y,x=s["position"]
        tiles[y:y+3,x:x+3]="s" if s in b.SHOPS else "r"
    for s in (*b.SCENARIO["cities"],b.HOSTILE,dict(footprint=b.CAPITAL)):
        for y,x in s["footprint"]:
            tiles[y,x]="t"
    return ["".join(row) for row in tiles]


def enemy_name(i):
    if i==b.DRAGONS:
        return "Зелёный дракон"
    if b.IDS[i] in ("S103KC002D","S103KC002E"):
        return "Альдерик" if b.IDS[i]=="S103KC002D" else "Бродульф"
    if i>=b.RUIN_FIRST:
        return b.RUINS[i-b.RUIN_FIRST]["name"]
    return b.UNITS[b.ENEMIES[i][0][0]].name


def route_name(action,target):
    # EVENT(50) encodes the destination of a single PPO click, even when
    # terrain, contact or a pickup interrupts it before reaching the site.
    if target>=b.N:
        j=target-b.N
        if j==len(b.RUINS)+len(b.SHOPS):
            return "Вход в темницу"
        return (*b.RUINS,*b.SHOPS)[j]["name"]
    point=divmod(target,b.WIDTH)
    if action==2:
        return "Ближайший отряд"
    if action==3:
        return f"Тайник № {b.CHESTS.index(point)+1}"
    if point==b.HOME:
        return "Столица"
    return b.CITIES[b.FORTS.index(point)].name


def label(event,a,c,guard):
    if event==1: return "Постройка · "+b.ACADEMY.buildings[c]["name"]
    if event==4: return "В отряд принят "+b.UNITS[b.ACADEMY.offers[a]].name
    if event==6: return f"Открыт тайник № {a+1}"
    if event==8: return "Повышение · "+b.UNITS[c].name+f" · ур. {b.UNITS[c].level}"
    if event==9: return ("Оборона гарнизоном · " if guard else "Начало боя · ")+enemy_name(a)
    if event==16: return "Победа в бою · "+enemy_name(a)
    if event==17: return "Ключ доставлен" if a else "Поражение" if c else "Лимит эпизода"
    if event==31: return "Получен рунический ключ" if a==b.KEY_RUIN else b.RUINS[a]["name"]+f" · +{c} золота"
    if event==37: return "Изучено · "+march.MAGIC.rows[a]["name"]
    if event==38: return "Заклинание · "+march.MAGIC.rows[a]["name"]
    if event==39: return "Призыв · "+b.UNITS[c].name
    if event==41: return "Взят город "+b.CITIES[a].name
    if event==48: return b.CITIES[a].name+f" · ур. {c}"
    if event==49: return f"Продажа ценностей · +{c} золота"
    if event==51:
        return ("Погоня у дракона","Четыре отряда идут к столице","Скальный гигант начинает погоню",
                "Засада нежити","Альдерик получает приказ преследовать Герцога")[a]
    if event==52: return "Движется отряд · "+enemy_name(a)
    if event==53: return "В гарнизон принят "+b.UNITS[b.ACADEMY.offers[a]].name
    if event==55: return "Умение · "+b.skills.SKILLS[c].name
    if event==56: return "Боец принят в отряд" if a else "Боец оставлен в гарнизоне"
    if event==58 and a==len(b.MARKETS):
        offer=b.TOWER[c]
        spell=next(s["name"] for s in march.MAGIC.rows if s["id"]==offer["spell"])
        return f"Башня Йолана · {spell} · −{offer['price']} золота"
    if event==60: return "Атака на столицу" if c==50 else "Нападение · "+enemy_name(a)
    if event==61:
        return "Бой выигран" if c==1 else ("Отступление" if c==0 else "Бой завершён")
    return {0:"Легионы отправляются в поход",2:"Переход",3:"Лечение",5:"Перестановка бойцов",7:"Новый день",
            36:"Построена башня магии",44:"Найдена вещь",47:"Построен храм",54:"Лечение гарнизона",
            57:"Перестановка в гарнизоне",58:"Покупка",59:"Столица потеряна"}.get(event)


def army(ids,hp):
    return [(k,h) for k,h in zip(ids,hp,strict=True) if k]


def siege_turn(event,a,c,allies,enemies):
    if event==10:
        return f"Оборона столицы · Раунд {a+1}"
    actor=b.UNITS[(enemies if event in (12,27) else allies)[a]]
    if event==26:
        return actor.name+" пропускает ход"
    if event==27 or (event==11 and c==6):
        return actor.name+" защищается"
    if event==11 and c==7:
        return actor.name+" ждёт"
    if event==11 and c==8:
        return actor.name+" отступает"
    return actor.name+(" оказывает поддержку" if actor.role==3 else " атакует")


def frames(rec):
    group=-1
    route_step=-1
    destination=None
    summoning=False
    initial=[]
    result=[]
    gold=b.START_GOLD
    for row in rec["rows"]:
        w=list(map(int,row))
        e=w[0]&255
        if e==24:
            continue
        a=w[5]&0xffffffff
        c=w[5]>>32
        if c>=2**31:
            c-=2**32
        defense=(w[30]>>45)&1
        if e==50:
            route_step=w[0]>>33
            destination=route_name(a,c)
            continue
        if e==39:
            summoning=True
        if e==40:
            summoning=False
        if e==9:
            group=a
        if not summoning and (not defense or e in (60,61,16)):
            members=slots(w[1],w[16])
            hp=slots(w[2],w[17])
            gold=w[8]>>48
            initial=army(members,hp)
        title=label(e,a,c,defense)
        if e==2:
            title="Путь · "+destination if route_step==(w[0]>>33) else "Отдельный шаг"
        # During a tactical turn the active party occupies the actor lanes.
        # Keep the Duke's position on the map even when the guardian fights.
        attackers=[]
        party=initial
        if (w[30]>>48&255)==50 and e in (9,10,11,12,26,27):
            allies=slots(w[13],w[20])
            enemies=slots(w[11],w[27])
            party=army(allies,slots(w[2],w[17]))
            attackers=army(enemies,slots(w[6],w[28]))
            if e!=9:
                title=siege_turn(e,a,c,allies,enemies)
        if title:
            left=w[7]|(w[18]<<64)
            result.append(dict(event=e, title=title, day=w[0]>>8&4095, step=w[0]>>33,
                               pos=w[0]>>20&8191, gold=gold, guardian=w[32]>>16&65535,
                               key=w[30]>>44&1, defense=defense, group=group, item=a,
                               party=party, attackers=attackers, won=len(b.PLACES)-left.bit_count(),towns=w[19]>>41&255,
                               defeated=[i for i in range(len(b.PLACES)) if not left&(1<<i)],
                               opened=[i for i in range(len(b.CHESTS)) if w[29]&(1<<i)],
                               mobiles=[(w[34+i//4]>>(16*(i%4)))&65535 for i in range(len(b.MOBILE))]))
        if e==61:
            group=-1
    if not result or result[0]["event"]!=0 or result[-1]["event"]!=17:
        raise ValueError("Incomplete campaign trace")
    if result[-1]["won"]!=rec["stats"]["defeated"] or result[-1]["key"]!=rec["stats"]["key_acquired"]:
        raise ValueError("Replay milestones disagree with CUDA counters")
    return result


def route_choices(record):
    """Keep the original probabilities, including a sampled low-probability action."""
    rows=record["rows"]
    decisions=rows[(rows[:,0]&255)==24]
    choices=[]
    for row,probs in zip(decisions,record["probs"],strict=True):
        state=int(row[5])&0xffffffff
        if march.GOAL<=state<march.LANDMARK:
            choices.append(dict(step=int(row[0])>>33,action=int(row[5])>>32,probs=probs.tolist()))
    if len(choices)!=record["stats"]["goals"]:
        raise ValueError("Incomplete route decisions")
    return choices


def training_curve(run,meta):
    """Keep control snapshots separate from the independent final sample."""
    path=run/"curve.jsonl"
    if not path.is_file():
        return None
    active=0.
    steps=0
    points=[]
    with path.open(encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            if row["phase"]=="ppo":
                active+=row["seconds"]
                steps+=row["steps"]
            elif row["phase"]=="control":
                if row["steps"]!=steps:
                    raise ValueError("Control offset disagrees with training log")
                points.append(dict(seconds=row["elapsed"],steps=steps,
                                   speed=steps/active if active else None,
                                   greedy=row["greedy"]["win_rate"],sampled=row["sampled"]["win_rate"],
                                   episodes=row["sampled"]["episodes"]))
    if not points or "training" not in meta:
        return None
    if steps!=meta["training"]["steps"]:
        raise ValueError("Training log does not match the final checkpoint")
    return dict(points=points,seconds=meta["before_final_check"],steps=steps,
                speed=meta["training"]["steps_per_second"],wall=meta["wall_steps_per_second"],
                episodes=meta["sampled"]["episodes"],greedy=meta["greedy"]["win_rate"],
                sampled=meta["sampled"]["win_rate"],fresh=meta["initialization"]=="fresh")


def export(run,mode,index,dest):
    record=replay80.cached(run,mode,index)
    if march.OBJECTIVE!=march.SALTY:
        raise ValueError("Specify a completed the_salty_dungeon run")
    ticks=frames(record)
    used={k for tick in ticks for k,h in (*tick["party"],*tick["attackers"])}
    roster={k:[b.UNITS[k].name,b.UNITS[k].level] for k in sorted(used)}
    meta=json.loads((run/"final.json").read_bytes())
    metrics=meta[mode]
    payload=dict(steps=ticks, roster=roster,grid=map_rows(),board=landmarks(),mode=mode,trial=index,
                 curve=training_curve(run,meta),choices=route_choices(record),
                 seed=record["seed"],sha=record["sha"],rate=metrics["win_rate"],episodes=metrics["episodes"])
    template=Path(__file__).with_name("salty_replay.html").read_text(encoding="utf-8")
    data=json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    html=template.replace("/*S103_DATA*/null",data)
    dest.write_text(html,encoding="utf-8")
    print(dest,len(ticks),"frames",ticks[-1]["title"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--mode",choices=("greedy","sampled"),default="sampled")
    cli.add_argument("--index",type=int,default=0)
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    export(args.run,args.mode,args.index,args.output or args.run/f"replay-{args.mode}-{args.index}.html")
