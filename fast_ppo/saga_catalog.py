"""Compile original unit instances, personal growth, reward sources and event targets."""
from collections import Counter
import copy
import numpy as np
import march_roster as rr
import march_equipment as eq
from march_map import POTIONS, GAME, _data
from march_skills import bit
from saga_rules import RACES


# GUnits.LEADER_CAT = L_ROD. The scenario uses a subset of the game's races.
ROD_UNITS = {n for n in rr.GAME if rr.source(n)["game_data"]["LEADER_CAT"]=="4"}


def percent(value,p):
    return value+(1 if p>0 else -1)*(abs(p)*value//100)


def adjusted(num,level,base,mods,*,trainable=False):
    u=rr.stat(num,level,base,mercenary=trainable)
    stat={9001:("hp",20),9002:("hp",-20),9007:("initiative",10),9009:("damage",10),
          9010:("damage",-10),9035:("regen",10)}
    for m in mods:
        if m in stat:
            field,p=stat[m]
            value=getattr(u,field)
            u=u._replace(**{field:value+p if field=="regen" else percent(value,p)})
        elif m not in (9023,9028,9031,9032,9034):
            raise ValueError(f"Unknown modifier {m}")
    return u


def groups(s,days):
    """Keep distinct identities for all concurrent waves allowed by the horizon."""
    byid={a["id"]:a for a in s["groups"]}
    unique=[v for v in s["groups"] if v["id"].startswith("KC")]
    for f in s["forts"]:
        # Even an empty town has its own persistent, recruitable guard slot.
        unique.append(byid.get(f["id"],dict(id=f["id"],pos=f["gate"],owner=f["owner"],
            name=f["name"],order=2,target="",items={},units=[],move=0,leadership=0,sight=0,
            flying=False,water=False,fort="")))
    unique.extend(byid[r["id"]] for r in s["ruins"])
    first=len(unique)
    copies=Counter()
    for e in s["events"]:
        freq=next((c["period"] for c in e["conditions"] if c["kind"]==0),0)
        repeat=1 if e["once"] else max(1,days//freq)
        for act in e["effects"]:
            if act["kind"]==1:
                copies[act["obj"]]+=repeat
            if act["kind"]==3 and act["spell"] in (61,66,71):
                # Spell traps dispatch a separate combatant per cast.
                from march_magic import CATALOG
                spell=next(q for q in CATALOG["factions"]["undead_hordes"] if int(q["id"][-4:])==act["spell"])
                num=int(_data[spell["cast"]["unit"]]["game_id"][-4:])
                ref="SS%04d"%act["spell"]
                v=rr.source(num)
                byid[ref]=dict(id=ref,pos=None,owner=0,name=v["name"],order=2,target="",items={},move=0,
                               sight=0,leadership=0,flying=False,water=False,fort="",
                               units=[dict(type=num,level=v["level"],lead=True,mods=[],slot=1)])
                act["obj"]=ref
                copies[ref]+=repeat
    for ref,qty in sorted(copies.items()):
        unique.extend(copy.deepcopy(byid[ref]) for j in range(qty))
    return unique,first,dict(copies)


def rod_recruits(groups,forts):
    """Reserve one inactive field stack per enemy capital after all scripted waves."""
    numbers={RACES[race]:n for n in ROD_UNITS
             if (race:=rr.source(n)["game_data"]["RACE_ID"].upper()) in RACES}
    home,hire,price=[-1]*5,[-1]*5,[0]*5
    for f,fort in enumerate(forts):
        side=fort["owner"]
        if not fort["capital"] or side<2:
            continue
        if home[side]>=0:
            raise ValueError(f"Multiple capitals for side {side}")
        n=numbers[side]
        unit=rr.source(n)
        profile=unit["game_data"]
        home[side],hire[side],price[side]=f,len(groups),int(unit["recruit_cost"][1:5])
        groups.append(dict(id=f"RD{side:04d}",pos=None,owner=side,name=unit["name"],
                           order=1,target="",items={},fort="",move=unit["movement"],
                           sight=int(profile["SCOUT"]),leadership=int(profile["LEADERSHIP"]),
                           flying=unit["game_id"].lower() in rr.FLYING_HERO_IDS,water=False,
                           units=[dict(type=n,level=unit["level"],lead=True,mods=[],
                                       slot=1 if unit["role"]=="melee" else 4)]))
    return home,hire,price


def catalogue(b):
    # Before appending any player-only advancement chains, keep compact IDs
    # for the board and for the mutable AI rosters used in the combat ABI.
    native=max(rr.NUM.values())+1
    units=list(rr.UNITS[:native])
    bynum=dict(rr.NUM)
    idx={ (u.number,u.level,()):i for i,u in enumerate(units) if i}
    def add(num,level,mods=(),trainable=False):
        mods=tuple(q for q in mods if q in (9001,9002,9007,9009,9010,9035))
        key=num,level,mods
        if key not in idx:
            if num not in bynum:
                bynum[num]=len(units)
                base=rr.source(num)["level"]
                units.append(adjusted(num,base,bynum[num],(),trainable=trainable))
                idx[num,base,()]=bynum[num]
            if key not in idx:
                idx[key]=len(units)
                units.append(adjusted(num,level,bynum[num],mods,trainable=trainable))
        i=idx[key]
        if trainable and not units[i].price:
            units[i]=adjusted(num,level,bynum[num],mods,trainable=True)
        return i
    for v in b.GROUPS:
        for unit in v["units"]:
            add(unit["type"],rr.source(unit["type"])["level"])
    enemy,health,experience,leader=[],[],[],[]
    player_ids=set(b.CONTROL)
    for j,g in enumerate(b.GROUPS):
        row,life,xp=[],[],[]
        chief=next((u["slot"] for u in g["units"] if u["lead"]),-1)
        if chief<0 and g["units"]:
            chief=next((u["slot"] for u in g["units"] if u["type"] in rr.GUARDS),g["units"][0]["slot"])
        leader.append(chief)
        for u in g["units"]:
            num=u["type"]
            duke=j==b.CONTROL[0] and u["lead"]
            level=b.CARRY["level"] if duke else u["level"]
            k=add(num,level,u["mods"],j in player_ids)
            maxhp=units[k].hp
            hp=maxhp if duke else u.get("hp",maxhp)
            if not 0<hp<=maxhp:
                raise ValueError((g["id"],num,hp,maxhp))
            row.append((k,u["slot"]))
            life.append(hp)
            points=b.CARRY.get("xp",0) if duke else u.get("xp",0)
            if duke and not 0<=points<units[k].threshold:
                raise ValueError(f"Bad inherited Duke XP {points} at level {level}")
            xp.append(points)
        if not row:
            # Empty formations remain inactive. A legal packed template is
            # required by the common magic and unit tables.
            row=[(bynum[52],1)]
            life=[0]
            xp=[0]
        if any(units[k].hp>=1024 and i!=2 for i,(k,slot) in enumerate(row)):
            raise ValueError(f"Expected extended boss at packed slot 2: {g['id']}")
        enemy.append(tuple(row))
        health.append(sum((h&1023)<<(10*i) for i,h in enumerate(life))|
                      (((life[2]>>10)<<60) if len(life)>2 else 0))
        experience.append((xp+[0]*6)[:6])
    # Mobile commanders of the three opponents can gain numerical ranks.
    ai_next={}
    for j,g in enumerate(b.GROUPS):
        if g["owner"]<=1 or not g["move"] or j in player_ids:
            continue
        lead=next(u for u in g["units"] if u["lead"])
        if lead["type"]>=6000:
            continue
        previous=add(lead["type"],lead["level"],lead["mods"])
        for lv in range(lead["level"]+1,b.MAX_HERO+1):
            if len(units)>=1000:
                raise ValueError("AI roster exceeds 10-bit combatant IDs")
            k=add(lead["type"],lv,lead["mods"])
            if units[k].hp>=1024:
                break
            ai_next[previous]=k
            previous=k
    # Each non-player faction develops its melee and ranged lines locally.
    for n in (1,6,36,26,86,80):
        k=add(n,rr.source(n)["level"])
        while rr.source(n)["upgrades"]:
            branch=rr.source(n)["upgrades"][0]
            n=int(_data[branch]["game_id"][-4:])
            if rr.source(n)["level"]>b.MAX_BUILD:
                break
            nxt=add(n,rr.source(n)["level"])
            ai_next[k]=nxt
            k=nxt
    b.COMPACT=len(units)
    if b.COMPACT>=1024:
        raise ValueError(b.COMPACT)
    b.TRANSITIONS={i:[(flag,k) for flag,k in chain if flag&b.BUILD]
                   for i,chain in b.ACADEMY.transitions.items()}
    nexts={}
    # A branch closed by scenario limits permits numeric experience. A
    # missing legal building still blocks further evolution until built.
    advancing=set()
    for num in rr.FAMILY[b.FACTION]:
        if not b.TRANSITIONS.get(bynum[num]):
            advancing.add((num,rr.source(num)["level"],(),False))
    for j in player_ids:
        for v in b.GROUPS[j]["units"]:
            if v["lead"] or v["type"] not in rr.FAMILY[b.FACTION]:
                advancing.add((v["type"],v["level"],tuple(v["mods"]),v["lead"]))
    for s in b.SHOPS:
        if s["kind"]=="mercs":
            for num,lv,_ in s["goods"]:
                advancing.add((num,lv,(),False))
    for num,level,mods,lead in sorted(advancing):
        previous=add(num,level,mods,True)
        for lv in range(level+1,(b.MAX_HERO if lead else 99)+1):
            k=add(num,lv,mods,True)
            nexts[previous]=k
            previous=k
    if len(units)>=65535:
        raise ValueError("Player party IDs exceed 16 bits")
    b.UNITS=tuple(units)
    b.NUM=bynum
    b.ID={GAME[num]:i for num,i in bynum.items()}
    b.ENEMIES=tuple(enemy)
    b.HEALTH=health
    b.EXPERIENCE=experience
    b.CHIEFS=leader
    b.NEXT_RANK=tuple(nexts.get(i,0) for i in range(len(units)))
    b.AI_NEXT=np.array([ai_next.get(i,0) for i in range(b.COMPACT)],np.uint16)
    b.LOWER=tuple(b.ID.get(_data[u.key]["lower_form"],0) if u.key else 0 for u in units)
    b.TRAINING_PRICES=tuple(u.price for u in units)
    b.SUMMONS={n:tuple(b.ID[k] for k in _data[GAME[n]].get("summon_pool",()) if k in b.ID)
               for n in bynum if rr.source(n).get("attack_class")==17}
    b.COUNTER_MAX_LEVEL=max(q.level for q in b.UNITS)
    b.SKILLS=[]
    for j in b.CONTROL:
        u=next(u for u in b.GROUPS[j]["units"] if u["lead"])
        start=bit("artifact_knowledge") if 9023 in u["mods"] else 0
        if 9028 in u["mods"]:
            start|=bit("talisman_lore")
        b.SKILLS.append(b.CARRY["skill_mask"] if j==b.CONTROL[0] else start)


QUEST_FLAGS = {"runic_key": 1, "agshlisga_totem": 2, "idun_rune": 4}


def treasure(b):
    b.SOURCES=[]
    b.LOOT=[]
    b.CARRY_KEYS=[]
    def place(contents):
        equipment={k:qty for k,qty in contents.items() if k not in POTIONS and k!="idun_rune"}
        token=-1
        if equipment:
            token=len(b.SOURCES)
            b.SOURCES.append(equipment)
        potion=[contents.get(k,0) for k in POTIONS]
        row=(token, sum(flag for k,flag in QUEST_FLAGS.items() if k in contents), *potion)
        b.LOOT.append(row)
        return len(b.LOOT)-1
    b.DROPS=[place(v["items"]) if v["items"] else -1 for v in b.GROUPS]
    b.FORT_CHEST=[place(v["items"]) if v["items"] else -1 for v in b.FORTS]
    b.RUIN_CHEST=[place(v["items"]) for v in b.RUINS]
    b.BAG_CHEST=[place(v["items"]) for v in b.CHESTS]
    b.MARKET=[]
    b.PRICES=[]
    b.MERCH=[]
    for shop in b.SHOPS:
        start=len(b.PRICES)
        for index,(key,count,price) in enumerate(shop["goods"]):
            if shop["kind"]=="merchant":
                b.PRICES.append([price,count,*(place({key:1}) for j in range(count))])
            elif shop["kind"]=="mage":
                b.PRICES.append([price,1,key])
            elif shop["kind"]=="mercs":
                hire=(shop["hire_prices"][index] if "hire_prices" in shop
                      else int(rr.source(key)["recruit_cost"][1:5]))
                b.PRICES.append([hire,1 if price else 255,b.NUM[key]])
        b.MARKET.append((start,len(b.PRICES)))
    b.ITEM_REWARD={v["item"]:place({v["item"]:1}) for e in b.SCENARIO["events"]
                   for v in e["effects"] if v["kind"]==9}
    for v in b.CARRY["items"]:
        b.CARRY_KEYS.append((place({v["key"]:1}),v.get("charges",-1)))
    if len(b.SOURCES)>128 or len(b.PRICES)>64:
        raise ValueError(f"{b.MAP} excessive loot or market stock")
