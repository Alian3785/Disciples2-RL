"""Generate a self-contained, frame-accurate viewer for a Legions CUDA tape."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import march as m
import march_equipment as gear
import march_skills as skills
from march_site import TEMPLATE, Table, bits, standalone
from rod_land import ROD_GROWTH, front_index
from saga_rules import GOALS, NAMES, SIDE_LABELS, TITLES
from saga_replay import config_from_run

ROOT = Path(__file__).resolve().parent
MASK = 0xffffffff
NAMES_RU=json.loads((ROOT/'saga_items.json').read_bytes())


def signed(v):
    return int(v & MASK) - (1 << 32 if v & (1 << 31) else 0)


def six(x, lo, hi):
    return bits(x[lo], 16, 3) + bits(x[hi], 16, 3)


def unit(b, k):
    u = b.UNITS[k]
    info = b._data.get(u.key, {})
    return dict(**{key: v for key, v in u._asdict().items() if key != "key"},
                faction=info.get("faction", ""), element=info.get("attack_type", ""),
                immune=info.get("immunities", []), twice=bool(info.get("double_attack")),
                spell=info.get("attack_class", 0), reach=info.get("attack_reach", 0))


def milestones(folder, mission, *, exploration=False, events=()):
    """Count episodes, not repeated actions. The denominator is per evaluation mode."""
    def tests(a):
        if mission==2:
            yield "Бетрезен разбил хотя бы один отряд", a["beth"]>0
        if mission==3:
            yield "Присоединился хотя бы один союзник", a["joined"]>=1
            yield "Присоединились оба союзника", a["joined"]>=2
            for key,caption in (("EV000F","Страж Хьюберта перешёл к Легионам"),
                                ("EV0010","Второй страж освободил проход"),
                                ("EV000D","Унллувен вызвал подкрепления Империи")):
                if key in events and "events" in a:
                    yield caption, (a["events"]&(1<<events.index(key)))!=0
        if mission==4:
            for n in (3,5,10,15,20,30):
                yield f"Отряд Герцога выиграл не менее {n} боёв", a["duke"]>=n
            yield "Герцог достиг III уровня", a["level"]>=3
            if exploration:
                for d in (40,20,10,0):
                    label = f"До входа в руины осталось ≤ {d} шагов" if d else "Герцог подошёл ко входу в руины"
                    yield label, a["remaining"]<=d
            yield "Доступен приказ идти к руинам с ключом", a["contact"]>0
            yield "Добыт рунический ключ", a["key"]>0
            yield "Ключ использован и проход открыт", a["pass"]>0
        if mission==5:
            yield "Открыт проход на 35-й день", a["pass"]>0
            for n in (1,2,3):
                yield f"Целевых городов у Легионов одновременно ≥ {n}", a["towns"]>=n
        if mission in (6,7):
            yield "Начался бой с целевым отрядом", a["boss_fights"]>0
            for n in (25,50,75):
                yield f"Целевой отряд потерял ≥ {n} % здоровья при атаке Легионов", a["boss_peak"]>=n
            yield "Целевой отряд разбили Легионы", a["boss_kill"]>0
        yield "Герцог разбил хотя бы один отряд", a["duke"]>0
        yield "Нанята Баронесса", a["baroness"]>0
        yield "Поставлен хотя бы один жезл", a["rods"]>0
        yield "Применён «Парасеус»", a["paralysis"]>0
        yield "Задача выполнена", a["won"]>0

    with np.load(folder/"outcomes.npz",allow_pickle=False) as archive:
        def evaluate(key):
            rows=dict(zip(archive["fields"],archive["final_"+key].T,strict=True))
            return {k:int(np.count_nonzero(v)) for k,v in tests(rows)}
        sampled,greedy=evaluate("sampled"),evaluate("greedy")
    return [[label,n,greedy[label]] for label,n in sampled.items()]


def town_training(log, info):
    """Pool whole training batches, keeping checks out of the denominator."""
    if "town_targets" not in info:
        return None
    names=info["town_targets"]
    groups={}
    approach={}
    total=np.zeros((5,3),dtype=np.int64)
    for row in log:
        t=row["train"]
        counts=t["targets"]
        # A final update may overrun a round minute by a fraction of a batch.
        index=max(0,int((min(row["seconds"],info["train_seconds"])-1e-8)//60))
        window=groups.setdefault(index,np.zeros(7,dtype=np.int64))
        window+=[t["episodes"],*counts["unique"],*counts["peak"]]
        if "finish" in counts:
            path=approach.setdefault(index,np.zeros(5,dtype=np.int64))
            path+=counts["finish"]
        total+=np.asarray([counts[k] for k in ("unique","taken","lost","defended","pair")])
    windows=[[minute+1,*v.tolist()] for minute,v in groups.items()]
    if sum(w[1] for w in windows)!=info["episodes"] or sum(w[-1] for w in windows)!=info["training_wins"]:
        raise ValueError("Incomplete town training history")
    return dict(names=names,minutes=windows,total=total.tolist(),transition=info.get("town_transfer"),
                approach=[[j+1,*v.tolist()] for j,v in approach.items()])


def training(folder, f):
    curve = []
    mission=f["mission"]
    profile=f["params"].get("profile","standard")
    exploration=profile in ("salt-exploration","salt-clearing")
    extra={2:[("Победы Бетрезена","beth",1)],
           3:[("Победы Бетрезена","beth",1),("Присоединилось отрядов","joined",1)],
           4:[("Доступен приказ к руинам","contact",100),("Добыли ключ","key",100),("Открыли проход","pass",100)],
           5:[("Городов одновременно","towns",1),("Рекорд по городам","max_towns",1)],
           6:[("Бой с Астеротом","boss_engaged",100),("Рекорд урона отряду","max_boss_peak",1)],
           7:[("Бой с Утером","boss_engaged",100),("Рекорд урона отряду","max_boss_peak",1)]}[mission]
    if exploration:
        extra.extend([("До руин в среднем, шагов","remaining",1),("Ближе всего к руинам, шагов","min_remaining",1)])
    extra.extend([("Рекорд по отрядам","max_victories",1),("Заклинания","casts",1),
                  ("Бои между армиями ИИ","ai_battles",1)])
    pending="holdout" not in f
    if "direct_duke" in (f["replay"] if pending else f["holdout"]["final"]["sampled"]):
        extra.extend([("Отряд Герцога в бою","direct_duke",1),
                      ("Рекорд отряда Герцога","max_direct_duke",1),
                      ("Опыт внутри уровня","xp",1),("Бойцы из гарнизонов","transfers",1)])
    if f.get("duke_rewards"):
        extra.extend([("Прирост опыта Герцога","duke_xp_gained",1),
                      ("Опыт у тренера","duke_training_xp",1),
                      ("Новые уровни Герцога","duke_level_gains",1),
                      ("Новые ранги лидерства","duke_leadership_gains",1)])
    with (folder / "curve.jsonl").open(encoding="utf8") as stream:
        log=[]
        for line in stream:
            log.append(json.loads(line))
            if pending and log[-1]["first_win"] is not None:
                break
    if pending:
        batch=log[-1]
        if batch["first_win"]!=f["replay"]["index"]:
            raise ValueError("No matching winning training batch")
        f=dict(f,episodes=batch["episodes"],training_wins=batch["wins"],seconds=batch["seconds"],
               updates=batch["updates"],training_steps=batch["total_steps"],first_win=batch["first_win"],
               speed=batch["avg_speed"])
    for c in log:
        s = c.get("validation")
        if s:
            curve.append([round(c["seconds"], 2), round(s["win_rate"] * 100, 4), round(s["day"], 2),
                          round(s["victories"], 2), round(s["duke"], 2), round(s["level"], 2),
                          round(s["explored"], 1), round(c["avg_speed"] * 1e-6, 3)] +
                         [round(s[key]*scale,5) for _,key,scale in extra])
    # A replay can come from the best earlier policy, even when the final
    # checkpoint used a different rate. Show the rate active at that update.
    schedule=f.get("duke_schedule")
    split=f.get("duke_switch")
    rewards=f.get("duke_rewards")
    early=False
    if schedule:
        checkpoint=f["replay"]["checkpoint"]
        early=(not split or (checkpoint=="first-win" and split["wins"]>0) or
               (checkpoint=="validation" and f["best_control"]["updates"]<=split["updates"]))
        if early:
            rewards=schedule["opening"]
    return dict(curve=curve, device=f["device"], seed=f["params"]["seed"], seconds=f["seconds"],
                extra=[(label,scale==100 or key=="max_boss_peak") for label,key,scale in extra],
                profile=profile,params=f["params"],dukeRewards=rewards,townTraining=town_training(log,f),
                schedule=schedule,split=split,earlyReplay=early,
                pending=pending,milestones=None if pending else milestones(folder,mission,exploration=exploration,
                                      events=f["scenario"]["events"]),
                continuation={k:v for k,v in f.get("continuation",{}).items() if k!="parent"} or None,
                budget=f["train_seconds"], steps=f["training_steps"], episodes=f["episodes"],
                updates=f["updates"], net=f["speed"], speed=None if pending else f["training_steps"]/f["wall_seconds"],
                scale=f["reward_scale"], wins=f["training_wins"], holdout=f.get("holdout",{}),
                first=f["first_win"], skipped=f["skipped"], context=f.get("context_routes", False),
                lost=f.get("unrecovered_seconds", 0), control=f["params"]["control"])


def unpack10(w):
    a=bits(int(w),10)
    a[2] += (int(w)>>60)<<10
    return a


def stocks(x,b,table):
    inv=bits(x[9],4,12)+bits(x[10],4,12)
    for n,d in enumerate(bits(x[9]>>48,4,4)):
        inv[n]+=d*16
    charges=[x[33+j//8]>>(4*(j%8))&15 for j in range(len(m.GEAR.tools))]
    return table.add(dict(inv=inv, gear=bits(x[19],8,5), hands=bits(x[18],8,2),
                          acquired=hex(x[29]+(x[30]<<64)), sold=hex(x[31]+(x[32]<<64)),
                          quest=x[43]>>20&3, charges=charges))


def army(x,b,table,tactical):
    ids=six(x,13,20) if tactical else six(x,1,16)
    hp=six(x,2,17)
    leader=x[7]>>16&255
    buffs=bits(x[24],20,3)+bits(x[25],20,3)
    mask=x[8]>>32
    maximum=[]
    for j,k in enumerate(ids):
        v=b.UNITS[k].hp
        if j==leader and mask&skills.bit("toughness"):
            v=(v*120+50)//100
        if buffs[j]&4096:
            v=max(v+1,round(v*1.15))
        maximum.append(max(v,hp[j]))
    return table.add(dict(ids=ids,hp=hp,xp=six(x,3,4),skills=mask,buffs=buffs,maxhp=maximum,
                          leader=leader,capacity=x[87]>>16&65535,load=x[87]&65535))


def combat(x):
    return dict(id=six(x,11,27),slot=bits(x[12],4),life=six(x,6,28),forms=six(x,13,20),
                stone=x[12]>>32&255,imp=x[12]>>40&255,poison=x[12]>>48&255,guard=x[12]>>56,
                defend=x[14]&255,escaped=x[14]>>8&255,para=x[14]>>16&255,called=x[14]>>24&255,
                flight=x[14]>>32&255,active=x[14]>>40&255,dot=x[14]>>48&255,
                routed=x[27]>>48&255,retreat=x[27]>>56,conjured=x[28]>>56)


def initial(b):
    tracks=[]
    for j,(row,units,hp) in enumerate(zip(b.REG,b.ENEMIES,b.HEALTH,strict=True)):
        ids=[int(k) for k,_ in units] if row[14] else []
        slots=[int(k) for _,k in units] if row[14] else []
        tags=[0,int(row[0]) if j<b.FIRST and hp else -1,*map(int,row[1:4]),
              ids+[0]*(6-len(ids)),unpack10(hp),slots+[0]*(6-len(slots))]
        tracks.append([tags])
    return tracks


def ownership(b,tape):
    """Expand recorded fort cursors and planted rods and check mine owners against CUDA."""
    geo=b.geography()
    color=geo["sg_owner"].copy().ravel()
    initial=color.tolist()
    positions={}
    changes=[]

    def claim(tile,side):
        if color[tile]==side:
            return False
        color[tile]=side
        paints.append([tile,side])
        return True

    def patch(touch,side):
        while touch:
            j=(touch&-touch).bit_length()-1
            touch&=touch-1
            lo,hi=geo["sg_patch"][j:j+2]
            for tile in geo["sg_paint"][lo:hi]:
                claim(int(tile),side)

    def grow(tiles,side,quota=None):
        touch=0
        for tile in map(int,tiles):
            mask=int(geo["sg_touch"][tile])
            if claim(tile,side):
                touch|=mask
                if quota is not None:
                    quota-=1
                    if not quota:
                        break
        patch(touch,side)

    for t,row in enumerate(tape):
        event=int(row[0]&255)
        if event not in (0,7,17,64,48,82):
            continue
        stage=(int(row[43])>>18)&1
        owners=bits(int(row[47]),4,len(b.FORTS))
        rods=bits(int(row[48])+(int(row[49])<<64),4,len(b.MINES))
        blocked=sum(1<<j for j,side in enumerate(rods) if side)
        paints=[]
        for f,side in enumerate(owners):
            if not side or not (event==7 or event==64 and signed(int(row[5]))==b.FIELDS+f):
                continue
            index=front_index(geo,"fort",stage*len(b.FORTS)+f,blocked)
            start=int(geo["fort_start"][index])
            end=int(row[63+f])
            grow(geo["fort_soil"][start:start+end],side)
        if event in (7,82):
            newly=signed(int(row[5])) if event==82 else None
            if newly is not None:
                if not int(tape[0,6]):
                    raise ValueError("This tape uses the former direct-income rod rules")
                positions[newly]=int(row[5])>>32
            for j,tile in positions.items():
                side=rods[j]
                if not side or (newly is not None and newly!=j):
                    continue
                if newly is not None:
                    claim(tile,side)
                    patch(int(geo["sg_touch"][tile]),side)
                index=front_index(geo,"rod",stage*b.N+tile,blocked)
                start,end=geo["rod_start"][index:index+2]
                grow(geo["rod_soil"][start:end],side,ROD_GROWTH)
        if paints:
            changes.append([t,paints])
        trace_mines=bits(int(row[78])+(int(row[79])<<64),4,len(b.MINES))
        actual=[int(color[b.cell(v["pos"])]) for v in b.MINES]
        if actual!=trace_mines:
            raise ValueError(f"Mine ownership at {t} differs from CUDA")
    return dict(soil=initial,spread=changes)


def fog_history(b,frames,scenes):
    """First sight is sticky. Current sight is redrawn from live positions in JS."""
    seen=[-1]*b.N
    w=b.WIDTH
    area=0
    def look(tile,radius,square=False):
        nonlocal area
        if tile<0:
            return
        y,x=divmod(tile,w)
        for r in range(max(y-radius,1),min(y+radius+1,w-1)):
            reach=radius-int(not square and radius>0 and abs(y-r)==radius)
            for c in range(max(x-reach,1),min(x+reach+1,w-1)):
                if seen[r*w+c]<0:
                    seen[r*w+c]=t
                    area+=1
    for t,e in enumerate(frames):
        if e["explored"]==area:
            continue
        scene=scenes[e["scene"]]
        if e["k"]==71:
            y,x,r=b.LOCATIONS[e["a"]]
            look(y*w+x,r,True)
        for tile,_,side,_,sight,*_ in scene["pieces"]:
            if side==1 and area<e["explored"]: look(tile,sight)
        if scene["bar"][1] and area<e["explored"]: look(scene["bar"][0],5)
        for j,f in enumerate(b.FORTS):
            if scene["owners"][j]!=1 or area==e["explored"]: continue
            d=4 if f["capital"] else 3
            radius=6 if f["capital"] or scene["towns"][j]>=3 else 5
            for offset in (0,d,d*w,d*w+d):
                look(b.cell(f["pos"])+offset,radius)
        if e["explored"]!=area:
            raise ValueError(f"Sight mismatch at frame {t} ({e['k']}): {area} versus {e['explored']}")
    return seen


def menus():
    g=m.GEAR
    book=m.MAGIC
    return dict(equip=g.equip,use=g.use,target=g.target,study=book.study,
                equipRoot=g.root,branches=[v for v in (*g.groups,*g.pages) if v["row"]],
                tonic=m.board.TONICS,market=m.board.MARKET,
                levels=book.level_base,root=book.root,leaves=book.leaves,skill=m.SKILLS.root,
                post=m.POST_HEAL,phases=m.PHASES)


def decode(b,tape):
    traces=tape["rows"]
    meta=json.loads(str(tape["metadata"]))
    if hashlib.sha256(traces.tobytes()).hexdigest()!=meta["sha256"]:
        raise ValueError("Damaged CUDA tape")
    states={}
    features=m.inputs()[0]
    for s,mask,p in zip(tape["visited"],tape["legal"],tape["probabilities"],strict=True):
        states[int(s)]=[int(mask),[round(max(0,float(v)),9) if int(mask)>>j&1 else 0 for j,v in enumerate(p)], [round(float(n),5) for n in features[int(s)]]]
    teams,stock,scene=Table(),Table(),Table()
    teams_now=[-1]*len(b.CONTROL)
    stock_now=[-1]*len(b.CONTROL)
    tracks=initial(b)
    frames=[]
    actions=[]
    counters=[0]*len(b.CONTROL)
    walk=0
    lastteam=laststock=-1
    gold=built=0
    current=None
    battle=-1
    previous=-1
    caps=sum(1 for f in b.FORTS if f["capital"])
    for t,raw in enumerate(traces):
        x=list(map(int,raw))
        k=x[0]&255
        day=(x[0]>>8)&4095
        tile=(x[0]>>20)&16383
        step=x[0]>>34
        a=signed(x[5])
        c=signed(x[5]>>32)
        # Disambiguate old S101 movement and pickup tags from buildings and potions.
        if k==1 and x[6]>>32: k=87
        if k==3 and previous==58: k=88
        if k==87: walk+=1
        identity=(x[7]&65535)-1
        selected=(x[7]>>24)&255
        focus=((x[7]>>32)&4095)-1
        versus=((x[7]>>44)&4095)-1
        auto=bool((x[7]>>56)&1)
        defending=bool((x[7]>>57)&1)
        if selected>=len(b.CONTROL):
            selected=frames[-1]["sel"]
        if identity==65534:
            identity=-2
        if (60<=k<=69 or k==89) and 0<=a<b.G:
            value=x[59]
            tracks[a].append([t,(value&65535)-1,(value>>16)&255,(value>>24)&255,
                              (value>>32)-1,unpack10(x[60]),unpack10(x[61]),bits(x[62],4)])
        if k==9:
            battle+=1
            current=dict(battle=battle,g=a,focus=focus,auto=auto,defending=focus if defending else -1,
                         round=1,summon=previous==39)
        if current is not None and k==10:
            current["round"]=a+1
        tactical=bool(current is not None and k in (9,10,11,12,13,14,20,21,22,25,26,27,28,30,32,33,34,35,45,46,50))
        if k==76:
            current=None
        if not (k==24 and current):
            lastteam=army(x,b,teams,tactical)
            laststock=stocks(x,b,stock)
        if identity in b.CONTROL and not auto and not defending:
            idx=b.CONTROL.index(identity)
            if not (k==24 and current):
                stock_now[idx]=laststock
                teams_now[idx]=lastteam
            gold=x[8]&MASK
            built=x[18]>>32
        if k==15 and identity in b.CONTROL and not defending and not auto:
            counters[b.CONTROL.index(identity)]+=1
        pieces=[]
        for j in range(len(b.CONTROL)):
            v=x[50+j]
            pieces.append([(v&65535)-1,v>>16&65535,v>>32&255,v>>40&255,v>>48&255,teams_now[j],stock_now[j]])
        world=scene.add(dict(pieces=pieces,mana=bits(x[42],16,4)+[x[43]&65535],
                             bar=[(x[44]&65535)-1,x[44]>>16&65535,x[44]>>32],
                             picked=hex(x[45]+((x[46]&MASK)<<64)),closed=x[46]>>32,
                             owners=bits(x[47],4,len(b.FORTS)),
                             rods=bits(x[48]+(x[49]<<64),4,len(b.MINES)),
                             towns=[0]*caps+bits(x[43]>>32,3,len(b.FORTS)-caps),
                             learned=x[26]&MASK,once=x[26]>>32,stage=x[43]>>18&1,
                             fired=x[41]&MASK,enabled=x[41]>>32,flags=x[43]>>16&3,
                             gold=gold,built=built,kills=counters.copy()))
        if k==24:
            sub=list(divmod(x[6],9)) if x[6] else None
            if x[73]:
                prob=[round(float(v),9) for v in raw[64:73].astype(np.uint32).view(np.float32)]
                options=[v>>32 for v in x[64:73]]
            else:
                prob=None
                options=None
            if not (states[a][0]>>c)&1 or sub and not (states[sub[0]][0]>>sub[1])&1:
                raise ValueError(f"Unrepresentable choice {a}/{c}")
            actions.append([a,c,t,sub,bool(current),prob,options])
        if tactical:
            current["f"]=combat(x)
        entry=dict(k=k,day=day,cell=tile,step=step,a=a,b=c,extra=x[6]&MASK,upper=x[6]>>32,
                   sel=selected,identity=identity,team=lastteam,stock=laststock,scene=world,walks=walk,
                   wins=x[56]>>32,guardWins=x[82]>>32,duke=x[80]&MASK,beth=x[80]>>32,
                   explored=x[57]>>32,aiBattles=x[81]&MASK)
        if auto:
            entry.update(auto=True,focus=focus)
        if defending and focus>=0:
            entry["defending"]=focus
        if current and "f" in current and (tactical or k==24):
            entry.update(current)
        if k==38:
            entry["affected"]=unpack10(x[6])
        frames.append(entry)
        previous=k
    if len(actions)!=meta["steps"] or [frames[a[2]]["step"] for a in actions]!=list(range(1,meta["steps"]+1)):
        raise ValueError("Missing or repeated PPO decisions")
    if len(frames)!=meta["rows"] or frames[-1]["day"]!=meta["day"] or frames[-1]["k"]!=17:
        raise ValueError("Incomplete tape")
    return dict(teams=teams.items,stocks=stock.items,worlds=scene.items,tracks=tracks,
                sight=fog_history(b,frames,scene.items),
                states=states,actions=actions,events=frames,stats=meta,**ownership(b,traces))


def item_name(k):
    if k in m.board.POTION_BY_KEY:
        return m.board.POTION_BY_KEY[k]["name"]
    return NAMES_RU.get(k,gear.ITEMS.get(k,{}).get("name",k))


def build(folder,first_win=None):
    final=folder/"final.json"
    f=json.loads((final if final.exists() or first_win is None else folder/"run.json").read_bytes())
    i=f["mission"]
    b=config_from_run(folder,f)
    recording=first_win or folder
    with np.load(recording/"replay.npz",allow_pickle=False) as tape:
        if first_win:
            from saga_verify import verify_decisions,verify_withdrawals
            from saga_replay import verify_start
            r=json.loads(str(tape["metadata"]))
            status=f if "first_win" in f else json.loads((folder/"status.json").read_bytes())
            if not (r["won"] and r["kind"]=="training" and r["checkpoint"]=="first-win"
                    and r["seed"]==f["params"]["seed"] and r["index"]==status["first_win"]
                    and r["scenario"]["source"]==f["source"]):
                raise ValueError("Mismatched first win")
            frames=verify_decisions(tape,r)
            verify_start(b,frames)
            verify_withdrawals(b,frames,r)
            if i==5 and not all((int(frames[-1,47])>>(4*j))&15==1 for j in b.CITY_GOALS):
                raise ValueError("First victory requires three simultaneous owners")
            f=dict(f,advanced=True,replay=r)
        payload=decode(b,tape)
    if f["replay"]["sha256"]!=payload["stats"]["sha256"]:
        raise ValueError("Replay does not belong to this result")
    geo=b.geography()
    rows=b.SCENARIO
    special=[]
    for j,g in enumerate(b.GROUPS):
        title=g.get("name")
        if b.FIELDS<=j<b.RUIN_FIRST: title=b.FORTS[j-b.FIELDS]["name"]
        if b.RUIN_FIRST<=j<b.FIRST: title=b.RUINS[j-b.RUIN_FIRST]["name"]
        special.append(title or "")
    labels=dict()
    for k in gear.ITEMS:
        labels[k]=item_name(k)
    for k in b.POTIONS:
        labels[k]=item_name(k)
    lineup=[]
    for j,g in enumerate(b.GROUPS):
        lineup.append(dict(key=b.IDS[j],name=special[j],leader=b.CHIEFS[j],speed=int(b.REG[j,4]),
                           owner=int(b.REG[j,1]),items=g.get("items",{}),fort=int(b.FORT[j]),
                           idle=bool(i==7 and (b.IDS[j] in {"KC00B4","KC00B5"} or
                                    (int(b.REG[j,1])==1 and j not in b.CONTROL and (j<b.FIELDS or j>=b.FIRST))))))
    controls=[b.GROUPS[j].get("name") or b.UNITS[next(k for k,pos in b.ENEMIES[j] if pos==b.CHIEFS[j])].name
              for j in b.CONTROL]
    board=dict(controls=b.CONTROL,heroes=controls,w=b.WIDTH,home=b.HOME,fields=b.FIELDS,first=b.FIRST,
               store=geo["sg_shop"].ravel().tolist(),loot=b.LOOT,fortLoot=b.FORT_CHEST,
               target=b.OBJECTIVE,marker=b.MARKER,goals=b.CITY_GOALS,forts=b.FORTS,shops=b.SHOPS,
               ruins=b.RUINS,ruinFirst=b.RUIN_FIRST,loc=b.LOCATIONS,locID=b.LOC,script=b.EVENTS,
               mines=b.MINES,caches=b.CHESTS,groups=lineup,sides=SIDE_LABELS,
               base=geo["travel_terrain"].reshape(-1).tolist(),blocks=rows["obstacles"],hills=rows["mountains"],
               watch=geo["sg_watch"].tolist(),changes=[j for j in range(b.N) if
                        not geo["sg_walk"][0,j] and geo["sg_walk"][-1,j]])
    used={0,1,*b.ACADEMY.offers}
    for sh,(a,z) in zip(b.SHOPS,b.MARKET,strict=True):
        if sh["kind"]=="mercs":
            used.update(int(row[2]) for row in b.PRICES[a:z])
    for team in payload["teams"]:
        used.update(team["ids"])
    for track in payload["tracks"]:
        for row in track:
            used.update(row[5])
    for frame in payload["events"]:
        if frame.get("f"):
            used.update(frame["f"]["id"])
    units={int(k):unit(b,k) for k in sorted(used)}
    nextfile=recording/("duke.json" if f["advanced"] else "unchanged.json")
    handoff=json.loads(nextfile.read_bytes())
    source=[{k:v for k,v in item.items() if k not in gear.db.MAGIC_BY_KEY} for item in b.SOURCES]
    return dict(**payload,menus=menus(),views=True,board=board,units=units,groups=b.ENEMIES,
                title=TITLES[i-1],goal=GOALS[i-1],mission=i,names=labels,cap=b.MAX_HERO,
                goods=b.PRICES,sources=source,allSources=b.SOURCES,prices=gear.sale_prices(),start=b.CARRY,duke=handoff,
                buildings=b.ACADEMY.buildings,allowed=b.BUILD,hire=b.ACADEMY.offers,hireCost=b.ACADEMY.prices,
                gear=[dict(v,name=item_name(v["key"])) if v else v for v in m.GEAR.rows],
                tools=[dict(v,name=item_name(v["key"])) for v in m.GEAR.tools],
                skills=[v.name for v in skills.SKILLS],spells=[s["name"] for s in m.MAGIC.rows],
                spellIds=[v["id"] for v in m.MAGIC.rows],potionKeys=b.POTIONS,
                spellLevels=m.MAGIC.levels,spellGroups=m.MAGIC.groups,
                days=m.MAX_DAYS,limit=m.LIMIT,training=training(folder,f),hash=f["replay"]["sha256"][:12])


def assemble(payload,output):
    html=(TEMPLATE/"index.html").read_text("utf8")
    n=payload["board"]["w"]-2
    mission=payload["mission"]
    html=html.replace("Как Герцог и два Инкуба победили Мизраэля. Интерактивный повтор, решения агента и сравнение двух запусков.",
                      "Сага Легионов. Пошаговый повтор с решениями PPO, боями и ходами соперников.")
    heading=f'{mission} / 7 · {payload["title"]}'
    if output.name=="ordinary.html":
        payload=dict(payload,ordinary=True)
        heading=f'{payload["title"]} · Обычная партия'
    html=html.replace("Герцог · Мизраэль",heading)
    html=html.replace("К Мизраэлю","К развязке").replace("Мизраэль",payload["title"])
    html=html.replace("Разбор боя за столицу","Ход сценария и переход между миссиями")
    html=html.replace("16 сетей PPO · 24 576 параметров","Легионы · Чистая PPO · Туман войны")
    html=html.replace("и награду за выбор","и фактический выбор в партии")
    html=html.replace("15 минут обучения",f'{payload["training"]["budget"]/60:g} минут обучения')
    html=html.replace("48 на 48 клеток",f"{n} на {n} клеток").replace("1536",str(32*n))
    html=html.replace('<div id="terrain"></div>','<div id="terrain"></div><canvas id="terrainTiles"></canvas><canvas id="ownership" hidden></canvas>')
    html=html.replace('<div id="sites">','<canvas id="fog" hidden></canvas><div id="sites">')
    html=html.replace('<div id="duke"', '<div id="baroness" hidden></div><div id="actorPin" hidden></div><div id="duke"')
    html=html.replace('<div class="maptools">','''<div class="maptools">
      <button id="sight" class="mini" aria-pressed="false" title="Ограничить обзор картой Легионов">Туман</button>
      <button id="ground" class="mini" aria-pressed="true" title="Игровая сетка рельефа и границы">Рельеф</button>''')
    html=html.replace('<div class="under">','<div id="turnbar"></div><div class="under">')
    css="\n".join(f.read_text("utf8") for f in (TEMPLATE/"style.css",ROOT/"seal_site.css",ROOT/"saga_site.css"))
    standalone(html,css,"saga",payload,output)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True,help="Single mission training directory")
    cli.add_argument("--first-win",type=Path,help="Separate verified training replay and Duke from the first winning batch")
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    assemble(build(args.run,args.first_win),args.output or (args.first_win or args.run)/"replay.html")
