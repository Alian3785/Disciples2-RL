"""Independent, scalar expedition replay using only the two exported matrices."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from replay import Random, reachable
import expedition as e

# Recompute geometry with ordinary Python tuples, without CUDA navigation buffers.
near=[]
contact=[]
for pos in range(e.N):
    y,x=divmod(pos,e.WIDTH)
    items=[]
    active=None
    for j,(r,c) in enumerate(e.PLACES):
        v,h=r-y,c-x
        dist=max(abs(h),abs(v))
        if dist<=1:
            active=j
        d=e.MOVES.index(((v>0)-(v<0),(h>0)-(h<0)))+1 if dist else 0
        items.append((dist,abs(v)+abs(h),j,d))
    near.append([[(j,d) for _,_,j,d in sorted(items[a:b])] for a,b in e.REGIONS])
    contact.append(active)

moves=e.legal_moves()
order_cache={}


def order_of(group,speed,imp,rng):
    key=e.initiative(e.SQUADS[group],speed,imp)
    if key not in order_cache:
        order_cache[key]=[[word>>(3*t)&7 for t in range(7)] for word in e.orders(key)]
    orders=order_cache[key]
    return orders[rng.range(len(orders))]


def scale(hp,old,new):
    return max(1,(hp*new+old//2)//old) if hp else 0


class Campaign:
    def __init__(self,policy,par,index,trace=False,seed=None):
        self.r=Random(index,par["seed"]^0x5794dc23 if seed is None else seed)
        self.policy=policy
        self.par=par
        self.stats=Counter()
        self.trace=trace
        self.events=[]
        self.pos=sum(a*b for a,b in zip(e.STARTS[self.r.range(4)],(e.WIDTH,1)))
        self.mask=(1<<25)-1
        self.rank=[0]*4
        self.xp=[0]*4
        self.form=0
        self.hp=[self.profile(i)[1] for i in range(4)]
        self.mp=20
        self.gold=e.START_GOLD
        self.m=self.c=0
        self.free=True
        self.order=[]
        self.killed=[]
        self.lost_to=None
        self.entered=[]

    def profile(self,i):
        return e.FORMS[self.form] if i==3 else e.TREE[i][self.rank[i]]

    def log(self,kind,**metadata):
        if self.trace:
            self.events.append(dict(kind=kind,day=self.stats["nights"]+1,pos=divmod(self.pos,e.WIDTH),
                              hp=self.hp[:],xp=self.xp[:],levels=[k+1 for k in self.rank],
                              form=self.form,mp=max(0,self.mp),gold=100*self.gold,**metadata))

    def choose(self,s,legal):
        self.r.draw() # greedy GPU runs advance their episode stream here as well
        a=int(self.policy[s])
        if a not in legal:
            raise RuntimeError(f"action {a} not in {legal}, observation {s}")
        return a

    def build(self):
        self.free=False
        alive=int(bool(self.hp[0] or self.hp[2]))+2*int(bool(self.hp[3]))
        legal=e.build_mask(self.m,self.c,self.gold,alive)
        if legal==8:
            return
        key=((alive*4+self.m)*10+self.c)*31+min(self.gold,30)
        action=self.choose(e.STATES-e.BUILD+key,[k for k in range(4) if (legal>>k)&1])
        self.stats["map"]+=1
        self.stats["build_decisions"]+=1
        if action==3:
            self.log("pass")
            return
        if action==0:
            self.m+=1
            cost=e.M_COST[self.m]
            building=e.M_BUILDINGS[self.m]
            self.stats[f"built_m{self.m}"]+=1
        else:
            self.c=e.OPTIONS[self.c][action-1]
            cost=e.C_COST[self.c]
            building=e.C_BUILDINGS[self.c]
            self.stats[f"built_c{self.c}"]+=1
        self.gold-=cost
        if self.gold<0:
            raise RuntimeError("negative balance")
        self.stats["houses"]+=1
        self.stats["spent"]+=100*cost
        self.log("build",item=building,cost=100*cost)

    def advance(self,manual):
        self.stats["nights"]+=1
        self.free=True
        self.gold+=1
        self.mp=self.budget()
        for i,h in enumerate(self.hp):
            cap=self.profile(i)[1]
            amount=(cap*(35 if i in (0,2) and self.rank[i]==3 else 20)+99)//100
            if h:
                self.hp[i]=min(cap,h+amount)
        self.log("rest" if manual else "next_day")

    def budget(self):
        return 20+(self.rank[1] if self.hp[1] else 0)

    def state(self):
        thresholds=[self.par["rest_hp"]]*3+[self.par["cast_hp"]]
        hurt=any(0<x*100<self.profile(i)[1]*thresholds[i] for i,x in enumerate(self.hp))
        hurt=int(hurt and self.stats["nights"]+self.mask.bit_count()<e.MAX_DAYS)
        front=0 if self.hp[0] else (2 if self.hp[2] else 1)
        level=min(self.rank[front],2)
        y,x=divmod(self.pos,e.WIDTH)
        dirs=[next((d for g,d in band if self.mask&(1<<g)),0) for band in near[self.pos]]
        s=((level*2+hurt)*729+dirs[0]+9*dirs[1]+81*dirs[2])*9+e.edge(y,x)
        return s,moves[e.edge(y,x)]

    def award(self,earned):
        for i in range(4):
            if not self.hp[i] or self.rank[i]>=len(e.TREE[i])-1:
                continue
            add=max(1,earned[i])
            self.stats["xp"]+=add
            self.xp[i]+=add
            cap=self.profile(i)[3]
            if self.xp[i]<cap:
                continue
            allowed=(i==1 or (i in (0,2) and self.m>self.rank[i])
                     or (i==3 and len(e.PATHS[self.c])>self.rank[i]+1))
            if allowed:
                self.rank[i]+=1
                if i==3:
                    self.form=e.PATHS[self.c][self.rank[i]]
                self.hp[i]=self.profile(i)[1]
                self.xp[i]=0
                self.stats["upgrades"]+=1
                self.log("promote",actor=i,item=self.profile(i)[0],earned=add)
            else:
                self.stats["missed_xp"]+=self.xp[i]-cap+1
                self.xp[i]=cap-1

    def strike(self,strength,accuracy):
        if accuracy==80:
            return self.r.damage(strength)
        n=max(0,197-2*accuracy)
        good=self.r.range(10000)<10000-n*(n+1)//2
        amount=strength+self.r.range(6)
        return amount if good else 0

    def battle(self,g):
        kinds=e.SQUADS[g]
        enemy=[e.FOES[c][1] for c in kinds]
        earned=[0]*4
        front=2 if kinds[2]=="a" else 3
        guard=set()
        changed={}
        stone=set()
        ward=self.form==9
        copy=None
        if g==24:
            self.stats["dragon_encounters"]+=1
            self.stats["dragon_alive"]=sum(h>0 for h in self.hp)
            self.stats["dragon_at_third"]=int(all(self.hp) and min(self.rank)>=2)
            self.stats["dragon_before_all"]=int(self.mask.bit_count()>1)

        def copy_target():
            nonlocal copy
            ids=[i for i in range(3) if self.hp[i]]
            ids+=[i+3 for i,c in enumerate(kinds) if enemy[i] and c not in "twTD"]
            if not ids:
                return False
            obs=e.GRID+64*g+sum(1<<j for j in ids)
            a=self.choose(obs,ids+[6])
            self.stats["battle"]+=1
            if a<3:
                _,hp,dmg,_,_=self.profile(a)
                copy=(hp,dmg,50,False)
            elif a<6:
                _,hp,dmg,init,_,_=e.FOES[kinds[a-3]]
                copy=(hp,dmg,init,a-3>=front)
            if copy:
                self.hp[3]=scale(self.hp[3],120,copy[0])
            self.log("copy",foe=g,action=a,enemy=enemy.copy())
            return True

        def armor(i):
            base=20 if i==1 and self.rank[1]>=3 else 0
            return base+((100-base)//2 if i in guard else 0)

        def take_hit(i,amount):
            hit=amount-amount*armor(i)//100
            self.hp[i]=max(0,self.hp[i]-hit)
            if not self.hp[i]:
                earned[i]=0
                self.killed.append((i,g,self.stats["defeated"]+1))

        if self.form==4 and self.hp[3]:
            copy_target()
        for rnd in range(e.MAX_ROUNDS):
            if not any(self.hp) or not any(enemy):
                break
            self.stats["rounds"]+=1
            speed=copy[2] if copy else e.FORM_SPEED[self.form]
            for who in order_of(g,speed,sum(1<<i for i in changed),self.r):
                if not any(self.hp) or not any(enemy):
                    break
                if who<4:
                    if not self.hp[who]:
                        continue
                    guard.discard(who)
                    rear=who==3
                    if rear:
                        stone.clear()
                    double=rear and self.form==4
                    if double and not copy and copy_target():
                        continue
                    if double and not (copy and copy[3]) and any(self.hp[:3]):
                        guard.add(who)
                        continue
                    damage=copy[1] if rear and copy else self.profile(who)[2]
                    accuracy=(80+self.rank[1] if who==1 else
                              e.FORM_ACC[self.form] if rear and not copy else 80)
                    live=[i for i in range(3) if enemy[i]]
                    witch=rear and self.form in (2,5)
                    code=sum(3**i*((x>0)+(x>damage)) for i,x in enumerate(enemy))
                    hp=self.hp[who]
                    low=2*hp<=self.profile(who)[1]
                    focus=all(x==0 or hp<=x for x in self.hp[:3])
                    s=e.NAV+(16*g+4*who+low+2*focus)*27+code
                    targets=reachable(who,enemy,front) if not rear else [0]
                    if witch or double:
                        s=e.NAV+e.FIGHT+(2*g+double)*27+code
                        targets=live
                    a=self.choose(s,targets+[3])
                    self.stats["battle"]+=1
                    if a==3:
                        guard.add(who)
                        self.stats["guards"]+=1
                    elif not rear or double:
                        enemy[a]=max(0,enemy[a]-self.strike(damage,accuracy))
                    elif witch or self.form in (7,8):
                        for i in live:
                            if witch and a!=i:
                                continue
                            threshold=2*accuracy+1
                            good=sum(max(0,min(100,threshold-j+1)) for j in range(100))
                            if self.r.range(10000)<good:
                                if self.form==7:
                                    stone.add(i)
                                else:
                                    changed[i]=rnd
                    elif g!=24 or 1 in changed:
                        for i in live:
                            enemy[i]=max(0,enemy[i]-self.r.damage(damage))
                    packet=sum(e.FOES[kinds[i]][4] for i in live if not enemy[i])
                    if packet:
                        share=packet//sum(h>0 for h in self.hp)
                        for i,h in enumerate(self.hp):
                            if h:
                                earned[i]+=share
                    self.log("unit",foe=g,actor=who,action=a,enemy=enemy.copy(),round=rnd+1,packet=packet)
                else:
                    i=who-4
                    if not enemy[i]:
                        continue
                    if i in stone:
                        stone.remove(i)
                        continue
                    if i in changed and self.r.range(100)<11+10*(rnd-changed[i]):
                        del changed[i]
                    self.stats["enemy_turns"]+=1
                    target=None
                    if g==24 and i not in changed:
                        for j,h in enumerate(self.hp):
                            if h:
                                hit=self.strike(60,75)
                                if j==3 and hit and ward:
                                    hit=0
                                    ward=False
                                take_hit(j,hit)
                    else:
                        large=kinds[i] in "twTD"
                        strength=(30 if large else 20) if i in changed else e.FOES[kinds[i]][2]
                        chance=70 if i in changed and large else 80
                        ranged=i>=front and i not in changed
                        if i in changed and i>=front and any(enemy[:front]):
                            continue
                        targets=([j for j,h in enumerate(self.hp) if h] if ranged
                                 else reachable(i,self.hp,3))

                        def priority(j, strength=strength, ranged=ranged):
                            eff=self.hp[j]+self.hp[j]*armor(j)//100
                            bonus=2000 if j==3 else 0
                            return 10000+bonus+eff if eff<=strength else (bonus if ranged else 0)-eff

                        target=max(targets,key=priority)
                        take_hit(target,self.strike(strength,chance))
                    self.log("foe",foe=g,actor=i,action=target,enemy=enemy.copy(),round=rnd+1)
        if copy:
            self.hp[3]=scale(self.hp[3],copy[0],120)
        if g==24:
            self.stats["dragon_damage"]=600-enemy[1]
        if any(enemy):
            self.stats["timeouts_in_battle"]=int(any(self.hp))
            self.lost_to=g
            return False
        self.award(earned)
        return True

    def play(self):
        st=self.stats
        self.log("start")
        while self.mask and not st["lost"] and st["nights"]<e.MAX_DAYS:
            if self.free:
                self.build()
            s,leg=self.state()
            action=self.choose(s,leg)
            st["map"]+=1
            if action==8:
                self.mp=0
                st["rests"]+=1
                self.advance(True)
                continue
            dy,dx=e.MOVES[action]
            self.pos+=dy*e.WIDTH+dx
            self.mp-=2 if self.hp[1] else 4
            self.log("move",action=action)
            g=contact[self.pos]
            if g is not None and (1<<g)&self.mask:
                self.mp=max(0,self.mp-(self.budget()+1)//2)
                self.entered.append((g,tuple(self.hp),tuple(k+1 for k in self.rank),self.form))
                self.order.append(g)
                self.log("enter",foe=g,enemy=[e.FOES[k][1] for k in e.SQUADS[g]])
                if self.battle(g):
                    self.mask^=1<<g
                    st["defeated"]+=1
                    self.log("win",foe=g)
                else:
                    st["lost"]=1
                    self.log("loss",foe=g)
                    break
            if self.mask and self.mp<(2 if self.hp[1] else 4):
                self.advance(False)
        st["wins"]=int(not self.mask)
        st["survivors"]=sum(h>0 for h in self.hp)
        st["hp"]=sum(self.hp)
        st["all_third"]=int(min(self.rank)>=2)
        st["all_alive_third"]=int(all(self.hp) and min(self.rank)>=2)
        st["leader_alive"]=int(bool(self.hp[1]))
        for g,key in ((22,"troll_wins"),(23,"chief_wins"),(24,"dragon_wins")):
            st[key]=int(not self.mask&(1<<g))
        st["enemies_early"]=7-(self.mask&127).bit_count()
        st["enemies_mid"]=15-((self.mask>>7)&32767).bit_count()
        for i,k in enumerate(self.rank):
            st[f"level_sum_{i}"]=k+1
            st[f"third_{i}"]=int(k>=2)
            st[f"alive_{i}"]=int(bool(self.hp[i]))
        st[f"form_{self.form}"]=1
        self.log("end",outcome="win" if st["wins"] else "loss" if st["lost"] else "timeout")
        return st


def load_agent(path):
    report=json.loads((path/"summary.json").read_text(encoding="utf-8"))
    if report["arena"]!=e.NAME:
        raise ValueError(f"Expected {e.NAME} weights")
    with np.load(path/"agent.npz") as weights:
        policy=e.greedy_policy(weights).tolist()
    return report,policy


def audit(report,policy,total=None):
    ref=report["final"]
    n=total or ref["episodes"]
    totals=Counter()
    lost=Counter()
    first_death=Counter()
    by_slot=Counter()
    by_level=Counter()
    arrivals=Counter()
    for i in range(n):
        run=Campaign(policy,report["args"],i)
        totals.update(run.play())
        if run.lost_to is not None:
            lost[run.lost_to]+=1
        if run.killed:
            _,g,_=run.killed[0]
            first_death[g]+=1
        by_slot.update(j for j,g,k in run.killed if g!=24)
        if run.stats["wins"]:
            by_level[tuple(k+1 for k in run.rank)]+=1
        for g,hp,rank,form in run.entered:
            if g==24:
                arrivals[sum(x>0 for x in hp)]+=1
    checks=0
    if n==ref["episodes"]:
        diff={k:(totals[k],v) for k,v in ref["totals"].items() if totals[k]!=v}
        if diff:
            raise RuntimeError(f"CPU vs GPU discrepancy {diff}")
        checks=len(ref["totals"])
    return dict(episodes=n,matched_counters=checks,wins=totals["wins"],losses=totals["lost"],
                timeouts=n-totals["wins"]-totals["lost"],defeats_by_camp=lost.most_common(),
                first_casualty=first_death.most_common(),dead_before_dragon=by_slot.most_common(),
                alive_at_dragon=arrivals.most_common(),winning_levels=by_level.most_common())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--episodes",type=int)
    cli.add_argument("--trace",type=int,help="follow just this held-out episode (zero-based)")
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    summary,policy=load_agent(args.folder)
    if args.trace is None:
        result=audit(summary,policy,args.episodes)
    else:
        run=Campaign(policy,summary["args"],args.trace,trace=True)
        result=dict(stats=run.play(),events=run.events)
    data=json.dumps(result,ensure_ascii=False,indent=2)
    if args.out:
        args.out.write_text(data+"\n",encoding="utf-8")
    else:
        print(data)
