"""Replay a saved policy outside CUDA, including individual rolls and HP changes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import scenario as g

UINT = 2**32-1


def mix(value):
    v=value & UINT
    v=((v ^ (v>>16))*0x7feb352d)&UINT
    v=((v ^ (v>>15))*0x846ca68b)&UINT
    return v ^ (v>>16)


def rotate(x,n):
    return ((x<<n) | (x>>(32-n))) & UINT


class Random:
    def __init__(self,index,seed):
        self.a=mix(index ^ seed)
        self.b=mix(seed+0x9e3779b9)
        if not (self.a|self.b):
            self.b=1

    def draw(self):
        x=self.a
        y=self.b ^ x
        self.a=(rotate(x,26)^y^(y<<9)) & UINT
        self.b=rotate(y,13)
        return (rotate(x*0x9e3779bb&UINT,5)*5)&UINT

    def range(self,n):
        return (self.draw()*n)>>32

    def damage(self,power):
        z=self.range(60000)
        return power+z//9297 if z<55782 else 0


STARTS,ZONES,LEGAL,_=g.board_tables()
MAX_HP=[g.STATS[u][0] for u in g.PARTY]
ORDERS=[[[v>>(3*t)&7 for t in range(7)] for v in g.battle_orders(s)] for s in g.SQUADS]


def reachable(who,hp,front):
    targets=[i for i,x in enumerate(hp) if x and i<front]
    if not targets:
        targets=[i for i,x in enumerate(hp) if x]
    return [i for i in targets if abs(who-i)<=1] or targets


def world_state(mask,pos,hp,nights,rest_hp=96,cast_hp=30):
    hurt=any(0<x<limit for x,limit in zip(hp,(rest_hp,rest_hp+20,rest_hp,cast_hp)))
    return (2*mask+int(hurt and nights+mask.bit_count()<g.MAX_DAYS))*g.N+pos


def fight_state(foe,who,hp,enemies,power):
    code=sum(3**i*((x>0)+(x>power)) for i,x in enumerate(enemies))
    focus=hp[who]<=min(x for x in hp[:3] if x)
    return g.NAV+((4*foe+who)*4+2*focus+(2*hp[who]<=MAX_HP[who]))*27+code


class Playback:
    def __init__(self,policy,seed,episode=0,trace=False,rest_hp=97,cast_hp=25,random_phase=None):
        self.obs_limits=(rest_hp,cast_hp)
        self.r=Random(episode,seed)
        self.random_phase=random_phase
        self.policy=policy
        self.stats=Counter()
        self.trace=trace
        self.events=[]
        self.hp=MAX_HP.copy()
        self.pos=STARTS[self.r.range(4)]
        self.left=63
        self.mp=10

    def log(self,kind,**event):
        if self.trace:
            self.events.append(dict(kind=kind,day=self.stats["nights"]+1,mp=2*max(0,self.mp),
                                    pos=list(divmod(self.pos,g.WIDTH)),hp=self.hp.copy(),
                                    left=self.left,**event))

    def choose(self,s,legal):
        x=self.r.draw()
        phase="map" if s<g.NAV else "fight"
        a=legal[x*len(legal)>>32] if self.random_phase in ("both",phase) else int(self.policy[s])
        if a not in legal:
            raise RuntimeError(f"Illegal action {a} in {s}. Legal set: {legal}")
        return a

    def fight(self,f):
        units=g.SQUADS[f]
        enemy=[g.STATS[u][0] for u in units]
        front=2 if units[2]=='goblin_archer' else 3
        guard=set()
        for rnd in range(g.MAX_ROUNDS):
            self.stats["rounds"]+=1
            order=ORDERS[f][self.r.range(len(ORDERS[f]))]
            for who in order:
                if who<4:
                    if not self.hp[who]:
                        continue
                    guard.discard(who)
                    power=g.STATS[g.PARTY[who]][1]
                    idx=fight_state(f,who,self.hp,enemy,power)
                    targets=[0] if who==3 else reachable(who,enemy,front)
                    a=self.choose(idx,targets+[3])
                    self.stats['battle']+=1
                    if a==3:
                        guard.add(who)
                        self.stats["guards"]+=1
                    else:
                        for k in (range(3) if who==3 else [a]):
                            enemy[k]=max(0,enemy[k]-self.r.damage(power))
                    self.log("unit",foe=f,round=rnd+1,actor=who,action=a,enemy=enemy.copy())
                    if not any(enemy):
                        return True
                else:
                    k=who-4
                    if not enemy[k]:
                        continue
                    targets=reachable(k,self.hp,3) if k<front else [j for j,x in enumerate(self.hp) if x]
                    t=min(targets,key=lambda j:self.hp[j]*(1+(j in guard)))
                    damage=self.r.damage(g.STATS[units[k]][1])
                    if t in guard:
                        damage=(damage+1)//2
                    self.hp[t]=max(0,self.hp[t]-damage)
                    self.stats["enemy_turns"]+=1
                    self.log("foe",foe=f,round=rnd+1,actor=k,target=t,damage=damage,enemy=enemy.copy())
                    if self.hp[1]==0:
                        return False
        return False

    def play(self):
        self.log("start")
        while self.stats["nights"]<g.MAX_DAYS:
            s=world_state(self.left,self.pos,self.hp,self.stats['nights'],*self.obs_limits)
            a=self.choose(s,[i for i in range(9) if LEGAL[self.pos]&(1<<i)])
            self.stats["map"]+=1
            if a==8:
                self.mp=0
                self.stats["rests"]+=1
            else:
                dy,dx=g.MOVES[a]
                self.pos+=dy*g.WIDTH+dx
                self.mp-=1
                self.log("move",action=a)
                encounter=ZONES[self.pos]&self.left
                if encounter:
                    f=encounter.bit_length()-1
                    self.mp-=5
                    self.log("attack",foe=f)
                    if not self.fight(f):
                        self.stats["lost"]=1
                        self.log("loss",foe=f)
                        break
                    self.stats["defeated"]+=1
                    self.left^=encounter
                    self.log("victory",foe=f)
                    if not self.left:
                        self.stats["wins"]=1
                        break
            if self.mp<=0:
                self.stats['nights']+=1
                self.mp=10
                self.hp=[min(mx,x+mx//5) if x else 0 for x,mx in zip(self.hp,MAX_HP)]
                self.log("rest" if a==8 else "next_day")
        self.stats["survivors"]=sum(x>0 for x in self.hp)
        self.stats["hp"]=sum(self.hp)
        return self.stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--episodes",type=int,default=1)
    p.add_argument("--first",type=int,default=0)
    p.add_argument("--trace",type=Path)
    p.add_argument("--detail",action="store_true")
    p.add_argument("--ablation",choices=["none","map","fight","both"],
                   help="replace these choices by random legal actions on separate seeds")
    args=p.parse_args()
    if args.first<0 or args.episodes<1 or args.first+args.episodes>2**32:
        p.error("positive episode count and valid episode range required")
    summary=json.loads((args.run/"summary.json").read_text(encoding="utf-8"))
    if summary.get("arena",g.NAME)!=g.NAME:
        p.error("This replay command expects the six-squad arena")
    seed=summary["args"]["seed"]^(0x1f2cbe57 if args.ablation else 0x5794dc23)
    with np.load(args.run/"agent.npz",allow_pickle=False) as model:
        policy=g.greedy_policy(model)
    counts=Counter()
    order=Counter()
    deaths=Counter()
    for k in range(args.first,args.first+args.episodes):
        play=Playback(policy,seed,k,trace=True,rest_hp=summary['args']['rest_hp'],
                      cast_hp=summary['args']['cast_hp'],random_phase=args.ablation)
        counts.update(play.play())
        order[tuple(e["foe"] for e in play.events if e["kind"]=="attack")]+=1
        for e in play.events:
            if e["kind"]=="loss":
                deaths[e["foe"]]+=1
            if args.episodes==1 and (args.detail or e["kind"] not in ("unit","foe","move")):
                print(e)
        if args.trace and k==args.first:
            args.trace.write_text(json.dumps(play.events,indent=2)+"\n",encoding="utf-8")
    print("Totals:",dict(counts))
    print("Routes:",order.most_common(5),"Deaths by enemy:",dict(deaths))
    if not args.ablation and args.first==0 and args.episodes==summary["final"]["episodes"]:
        delta={k:counts[k]-v for k,v in summary["final"]["totals"].items() if counts[k]!=v}
        print("Difference from GPU:",delta)
        if delta:
            raise RuntimeError("CPU and GPU counters differ")


if __name__=="__main__":
    main()
