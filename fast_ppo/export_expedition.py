"""Export one recorded expedition and aggregate outcomes. Does not launch training."""
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

import expedition as e
from replay25 import Campaign, load_agent

ROOT=Path(__file__).resolve().parent
SITE=ROOT/"expedition-site"/"dist"
RESULTS=ROOT/"results"
DIRECTIONS=["Северо-запад","Север","Северо-восток","Запад","Восток",
            "Юго-запад","Юг","Юго-восток","Отдых"]
BLD_TARGETS=["Берсерк","Тёмный паладин","Адский рыцарь","Колдун","Ведьма","Демонолог",
             "Двойник","Колдунья","Пандемонеус","Инкуб","Суккуб","Модеус"]
REWARD_NAMES=dict(move="Шаг или отдых",build="Постройка",skip="Отложить стройку",
                  fight="Решение в бою",day="Смена дня",death="Гибель бойца",victory="Победа в бою",
                  promotion="Повышение",clear="Полная зачистка",loss="Поражение в бою",timeout="Лимит дней")
REWARDS=dict(move=-1,build=12,skip=-1,fight=-2,day=-4,death=-96,victory=256,
             promotion=64,clear=1152,loss=-256,timeout=-512)


def values(root):
    # Reconstruct the frozen distributions. Do not query or update the GPU.
    x=e.features()
    with np.load(root/"agent.npz") as w:
        y=np.tanh(x@w["w1"])@w["w2"]
    z=y[:,:9].copy()
    z[e.NAV:,:4]=y[e.NAV:,10:14]
    allowed=e.action_mask()
    z=np.where(allowed,z,-np.inf).astype(np.float64)
    probs=np.exp(z-z.max(axis=1,keepdims=True))
    probs/=probs.sum(axis=1,keepdims=True)
    return x,probs,np.where(np.arange(e.STATES)<e.NAV,y[:,9],y[:,14]),allowed


class Recorded(Campaign):
    def __init__(self,report,policy,root,number):
        super().__init__(policy,report["args"],number,trace=True)
        self.records=[]
        self.x,self.probs,self.value,self.allowed=values(root)

    def choose(self,s,legal):
        a=super().choose(s,legal)
        if set(legal)!=set(np.flatnonzero(self.allowed[s])) or a!=int(self.probs[s].argmax()):
            raise RuntimeError("Mask or action mismatch")
        if s<e.GRID:
            mode="map"
            heading=s//9
            names=DIRECTIONS
            desc=[["Ближний лагерь · стартовая группа",None],["Ближний лагерь · средняя группа",None],
                  ["Ближний лагерь · сильная группа",None]]
            for j,row in enumerate(desc):
                digit=heading//(9**j)%9
                row[1]=DIRECTIONS[digit-1] if digit else "Группа зачищена"
            stage=heading//1458
            desc.extend([["Сигнал ранения", "Да" if heading//729%2 else "Нет"],
                         ["Уровень переднего бойца",("1","2","3 и выше")[stage]]])
        elif s>=e.STATES-e.BUILD:
            mode="build"
            m,c=self.m,self.c
            options=e.OPTIONS[c]
            names=[e.M_BUILDINGS[m+1] if m<3 else "",*(e.C_BUILDINGS[k] for k in options),"Отложить"]
            desc=[["Ветка Одержимого", e.M_BUILDINGS[m] or "Не начата"],
                  ["Ветка Сектанта",e.C_BUILDINGS[c] or "Не начата"],
                  ["Золото в наблюдении",str(100*min(self.gold,30))],
                  ["Бойцы веток", "Обе ветки живы" if self.hp[3] and (self.hp[0] or self.hp[2]) else "Одна ветка"]]
        elif e.NAV<=s<e.NAV+e.FIGHT:
            mode="battle"
            frame,code=divmod(s-e.NAV,27)
            actor,flag=divmod(frame,4)
            camp,who=divmod(actor,4)
            who_name=self.profile(who)[0]
            names=["Атака · "+e.FOES[c][0] for c in e.SQUADS[camp]]+["Защита"]
            if who==3:
                names[0]="Огонь по всему отряду"
            desc=[["Активный боец",who_name],["Здоровье ≤ 50%", "Да" if flag&1 else "Нет"],
                  ["HP не выше, чем у всех живых впереди", "Да" if flag&2 else "Нет"]]
            for i,ch in enumerate(e.SQUADS[camp]):
                bucket=code//(3**i)%3
                if bucket:
                    desc.append([e.FOES[ch][0]+" · "+str(i+1),"HP ≤ базового урона" if bucket==1 else "HP > базового урона"])
        else:
            raise ValueError("This story is the fire branch of the selected checkpoint")
        self.records.append(dict(event=len(self.events),mode=mode,state=s,chosen=a,
            alternatives=[[k,names[k],round(float(self.probs[s,k]),9)] for k in legal],
            features=[round(float(t),6) for t in self.x[s]],observation=desc,v=round(float(self.value[s]),5)))
        return a

    def log(self,kind,**meta):
        super().log(kind,**meta)
        self.events[-1]["step"]=len(self.records)

    def rewards(self):
        # The CUDA environment accrues delayed rewards to the most recent decision.
        # Export them on the event that caused them as well as by learner step.
        tally=Counter()
        total=0
        wins=0
        for act in self.records:
            act.update(reward=0,parts=[])
        for i,event in enumerate(self.events):
            tokens=[]
            kind=event["kind"]
            if kind in ("move","rest"):
                tokens.append("move")
            if kind=="pass":
                tokens.append("skip")
            if kind=="build":
                tokens.append("build")
            if kind in ("unit","copy"):
                tokens.append("fight")
            if kind in ("rest","next_day"):
                tokens.append("day")
                if event["day"]>e.MAX_DAYS:
                    tokens.append("timeout")
            if i:
                tokens.extend("death" for h,q in zip(self.events[i-1]["hp"],event["hp"]) if h and not q)
            if kind=="promote":
                tokens.append("promotion")
            if kind=="win":
                wins+=1
                tokens.append("victory")
                if wins==25:
                    tokens.append("clear")
            if kind=="loss":
                tokens.append("loss")
            tally.update(tokens)
            local=sum(REWARDS[k] for k in tokens)
            total+=local
            event.update(points=local,total=total,wins=wins)
            if event["step"]:
                act=self.records[event["step"]-1]
                act["reward"]+=local
                act["parts"]+=tokens
                act["end"]=i
        n=self.stats
        budget=(-n["map"]+13*n["houses"]-2*n["battle"]-4*n["nights"]-96*(4-n["survivors"])
                +256*n["defeated"]+64*n["upgrades"]+1152*n["wins"]-256*n["lost"]-512*int(n["nights"]==90))
        if total!=budget or sum(a["reward"] for a in self.records)!=budget or len(self.records)!=n["map"]+n["battle"]:
            raise RuntimeError("Reward ledger did not reconcile")
        return [dict(key=k,label=REWARD_NAMES[k],points=points,count=tally[k]) for k,points in REWARDS.items()]

def summary(seed):
    root=ROOT/"runs"/f"b_long_{seed}"
    rec=json.loads((root/"summary.json").read_text(encoding="utf-8"))
    data=[json.loads(line) for line in (root/"curve.jsonl").read_text(encoding="utf-8").splitlines()]
    tr,f,sm,hit=rec["training"],rec["final"],rec["stochastic"],rec["thresholds"]["90%"]
    if rec["args"]["seed"]!=seed or rec["build"]!="1b937523688d32e33e3f" or f["episodes"]!=16384:
        raise ValueError(f"Unexpected checkpoint {root.name}")
    return dict(seed=seed,steps=tr["steps"],moves=tr["totals"]["map"],seconds=tr["seconds"],
        rate=tr["steps_per_second"],at90=hit["from_train"],at90steps=hit["steps"],
        confirmed=rec["confirmed_from_train"],n=f["episodes"],wins=f["totals"]["wins"],
        rateFinal=f["win_rate"],sampled=sm["totals"]["wins"],deaths=f["totals"]["lost"],
        third=f["totals"]["all_third"],dragon=f["totals"]["dragon_encounters"],
        random=rec["random"]["win_rate"],initial=rec["initial"]["win_rate"],
        curve=[[q["update"],q["steps"],round(q["from_train"],5),q["control"]["win_rate"],
                q["train"]["win_rate"]] for q in data])


def collect():
    series=[summary(i) for i in range(42,47)]
    seed=sorted(series,key=lambda row:row["wins"])[2]["seed"]
    path=ROOT/"runs"/f"b_long_{seed}"
    info,policy=load_agent(path)
    audit=json.loads((path/"audit.json").read_text(encoding="utf-8"))
    if audit["wins"]!=info["final"]["totals"]["wins"] or audit["matched_counters"]!=66:
        raise RuntimeError("Run replay25.py on the entire selected holdout before exporting")
    ep=Recorded(info,policy,path,0)
    stats=ep.play()
    ledger=ep.rewards()
    if stats["wins"]!=1 or stats["survivors"]!=4 or ep.order[-1]!=24:
        raise ValueError("Selected episode changed")
    buildings=e.M_BUILDINGS[1:]+e.C_BUILDINGS[1:]
    prices=e.M_COST[1:]+e.C_COST[1:]
    costs=[[b,100*c,v] for b,c,v in zip(buildings,prices,BLD_TARGETS,strict=True)]
    army=[[[name,hp,dmg,need] for name,hp,dmg,need,_ in branch] for branch in e.TREE]
    total=lambda k:sum(q[k] for q in series)
    middle=lambda k:median(q[k] for q in series)
    short=dict(gpu=info["gpu"],build=info["build"],args=info["args"],episodes=total("n"),
          wins=total("wins"),sampled=total("sampled"),dragon=total("dragon"),third=total("third"),
          rate=total("steps")/total("seconds"),map_rate=total("moves")/total("seconds"),
          medianRate=middle("rate"),median90=middle("at90"),medianTime=middle("confirmed"),
          medianTrain=middle("seconds"),totalSteps=total("steps"),seconds=total("seconds"),
          chosen=seed,index=0,stats=stats,decisions=len(ep.records),events=len(ep.events),
          reward=ep.events[-1]["total"]/256,cpu=audit,series=series,
          weights_sha256=hashlib.sha256((path/"agent.npz").read_bytes()).hexdigest())
    data=dict(summary=short,units=army,foes=e.FOES,places=e.PLACES,squads=e.SQUADS,
            order=ep.order,buildings=costs,rewards=ledger,events=ep.events,actions=ep.records)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/"expedition.json").write_text(json.dumps(short,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (SITE/"data.js").write_text("window.EXPEDITION="+json.dumps(data,ensure_ascii=False,separators=(',',':'))+";\n",encoding="utf-8")
    print("Selected",seed,len(ep.records),len(ep.events),short["reward"],short["wins"],short["sampled"],short["rate"],short["median90"])


def portable():
    """Package the exact same assets for local use without network access."""
    html=(SITE/"index.html").read_text(encoding="utf-8")
    css=(SITE/"style.css").read_text(encoding="utf-8")
    html=html.replace('<link rel="stylesheet" href="style.css">','<style>'+css+'</style>')
    for js in ("data","app"):
        code=(SITE/(js+".js")).read_text(encoding="utf-8")
        html=html.replace(f'<script src="{js}.js"></script>',"<script>"+code+"</script>")
    for key in ("atlas","portraits"):
        pic=key+".webp"
        uri="data:image/webp;base64,"+base64.b64encode((SITE/pic).read_bytes()).decode()
        if html.count(pic)!=1:
            raise RuntimeError(pic+" should have exactly one reference")
        html=html.replace(pic,uri)
    if '<script src="' in html or '<link rel="stylesheet"' in html:
        raise RuntimeError("A local dependency is missing")
    (RESULTS/"expedition.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    collect()
    if (SITE/"index.html").exists():
        portable()
