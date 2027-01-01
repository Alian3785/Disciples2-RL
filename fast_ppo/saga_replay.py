"""Audit one CUDA course head, its legal actions, its tape and its final inventory."""
import hashlib
import json
from pathlib import Path
import numpy as np
from cuda_driver import DEV, U, I
import march as m
import march_equipment as gear
import saga_carry as carry
from saga_rules import DAYS, LIMITS, TOWN_COUNTERS, TOWN_PROFILES, FINISH_COUNTERS
import train

FIELDS=("won","reason","day","steps","victories","duke","beth","level","skills","contact",
        "key","pass","towns","remaining","explored","casts","paralysis","ai_battles","joined","events",
        "secondary_losses","baroness","rods","gold","illegal","overflow","transfers","guard_wins",
        "switches","captures","marks","items","duke_alive","boss_fights","boss_peak","boss_kill",
        "xp","direct_duke","duke_xp_gained","duke_training_xp","duke_level_gains","duke_leadership_gains","rows")
TERMINAL=("нет результата","потеря отряда Герцога","потеря отряда Бетрезена",
          "падение столицы","прорыв в разлом","лимит дней","лимит решений","победа")
CHECKS=("carry_gold_switch","duke_loss","secondary_losses","paraseus","win_condition",
        "scenario_script","caps_and_capital","boss_hp","charted_routes","guard_capture","quest_credit",
        "reinforcement_periods","optional_parties","early_orders",
        "capital_withdrawal","town_withdrawal","two_slot_defender","settlement_stores","opening_skill_choices",
        "duke_experience_credit","duke_leadership_credit","duke_victory_xp","rod_territory",
        "assault_cost","summon_city","summon_capital","scripted_planters")


def describe(outcome):
    d=dict(zip(FIELDS,map(int,outcome),strict=True))
    d["won"]=bool(d["won"])
    d["reason_text"]=TERMINAL[d["reason"]]
    return d


def load_weights(path):
    with np.load(path,allow_pickle=False) as archive:
        parts=[archive[key].reshape(m.BANKS,-1) for key in ("w1","w2")]
        w=np.concatenate(parts,axis=1).astype(np.float32).ravel()
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{path}: nonfinite parameters")
    return w


def save_weights(path,w):
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite parameters")
    w=w.reshape(m.BANKS,-1)
    np.savez(path,w1=w[:,:1024].reshape(-1,32,32),w2=w[:,1024:].reshape(-1,32,16))


def config(i,inherit,*,profile="standard",planters=None):
    if profile!="standard" and not ((i==4 and profile in ("salt-exploration","salt-clearing"))
                                    or (i==5 and profile in TOWN_PROFILES)):
        raise ValueError((i,profile))
    m.configure_mission("saga_"+str(i),DAYS[i-1],LIMITS[i-1],carry=inherit,planters=planters,
                        branch_entropy=12.,reward_scale=.05)
    m.board.SALT_EXPLORATION=profile in ("salt-exploration","salt-clearing")
    m.board.SALT_CLEARING=profile=="salt-clearing"
    m.board.TOWN_FOCUS=profile in TOWN_PROFILES
    m.board.TOWN_FINISH=profile=="town-finish"
    if m.board.TOWN_FOCUS:
        m.EXTRA_COUNTERS+=TOWN_COUNTERS
    if m.board.TOWN_FINISH:
        m.EXTRA_COUNTERS+=FINISH_COUNTERS
    if m.LIMIT!=LIMITS[i-1] or m.MAX_DAYS!=DAYS[i-1]:
        raise RuntimeError("Scenario and requested horizon disagree")
    return m.board


def config_from_run(folder,info):
    return config(info["mission"],folder/"start.json",
                  profile=info["params"].get("profile","standard"),planters=info.get("planters","both"))


def assertions(g, *, boost=True):
    b=m.board
    legal=m.inputs()[1]
    assert len(legal)==m.STATES and (legal>0).all() and (legal<=511).all()
    assert len(set(m.EXTRA_COUNTERS))==len(m.EXTRA_COUNTERS)
    assert b.CONTROL[0]==b.IDS.index(b.SCENARIO["controllers"][0])
    assert [b.IDS[k] for k in b.CONTROL]==b.SCENARIO["controllers"]
    assert len(m.GEAR.tools)<=64 and all(len(v["goods"])<=8 for v in b.SHOPS)
    assert b.MAX_HERO==2*b.MISSION+1
    assert b.MAX_BUILD==(3,3,4,5,5,5)[b.MISSION-2]
    assert b.MAX_SPELL==(3,3,4,4,5,5)[b.MISSION-2]
    for j,item in enumerate(b.ACADEMY.buildings):
        assert (item["level"]<=b.MAX_BUILD)==bool(b.BUILD>>j&1)
    for j,spell in enumerate(m.MAGIC.rows):
        if m.MAGIC.allowed>>j&1:
            assert spell["level"]<=min(4,b.MAX_SPELL)
    assert b.G<=255 and max(b.COPIES.values(),default=1)<=255
    assert all(0<=g<b.FIELDS for g in b.CONTROL)
    for j in range(len(b.CONTROL)):
        assert b.CHIEFS[b.CONTROL[j]]>=0
    assert len(b.SOURCES)<=128
    # In a fixture with every other native spell already known, select
    # the only remaining legal study and cast instead of "decline".
    actions=np.array([int(y).bit_length()-1 for y in legal]+[int(boost)],np.int32)
    # Attack instead of retreating in the one-survivor assault checks.
    battle=slice(m.NAV,m.NAV+448*16)
    actions[battle]=[(int(y)&-int(y)).bit_length()-1 for y in legal[battle]]
    picks=g.gpu.upload(actions)
    out=g.gpu.alloc(len(CHECKS)*4)
    g.gpu.prepare("saga_check",1,len(CHECKS),out,picks)()
    codes=dict(zip(CHECKS,map(int,g.gpu.download(out,len(CHECKS))),strict=True))
    if any(codes.values()):
        raise RuntimeError(f"S{99+b.MISSION} fixture failure {codes}")
    return codes


def inventory(x):
    """Only physical copies still present in this party on the given frame."""
    goods=carry.potable(x[9],x[10],x[9]>>48)
    prices=gear.sale_prices()
    for j in range(len(m.GEAR.sources)):
        if not (x[29+j//64]>>(j%64))&1:
            continue
        sold=(x[31+j//64]>>(j%64))&1
        for t in m.GEAR.tokens[m.GEAR.offsets[j]:m.GEAR.offsets[j+1]]:
            if t<0:
                q=-t-1
                charges=(x[33+q//8]>>(4*(q%8)))&15
                if charges:
                    goods.append(dict(key=m.GEAR.tools[q]["key"],charges=charges))
            else:
                key=m.GEAR.keys[t-1]
                if not (sold and key in prices):
                    goods.append(dict(key=key))
    return goods


def verify_start(b,rows):
    """Check the device state after item grants and before the first order."""
    first=list(map(int,rows[0]))
    duke,xp=carry.duke_progress(b.UNITS,first)
    if ((first[0]&255)!=0 or (first[7]&65535)!=b.CONTROL[0]+1 or
        duke.level!=b.CARRY["level"] or xp!=b.CARRY.get("xp",0) or
        first[8]>>32!=b.CARRY["skill_mask"]):
        raise RuntimeError("Initial Duke, XP or skills differ from the previous victory")
    if b.CARRY.get("schema")!=3:
        return
    expected=list(b.CARRY["items"])
    for key,count in b.FORTS[b.CAPITAL_INDEX]["items"].items():
        item=dict(key=key)
        if key in gear.db.MAGIC_BY_KEY:
            item["charges"]=gear.db.MAGIC_BY_KEY[key]["uses"]
        expected.extend([item]*count)
    sources=[key for key,_ in b.CARRY_KEYS]
    if b.FORT_CHEST[b.CAPITAL_INDEX]>=0:
        sources.append(b.FORT_CHEST[b.CAPITAL_INDEX])
    start=first
    for row in rows[1:]:
        if not sources:
            break
        x=list(map(int,row))
        if x[0]>>34 or x[0]&255 not in (44,58):
            raise RuntimeError("Incomplete initial item grants")
        if x[0]&255==58:
            if (x[5]&0xffffffff)!=sources.pop(0) or (x[7]&65535)!=b.CONTROL[0]+1:
                raise RuntimeError("Wrong treasure source or recipient")
            start=x
    if sources or carry.ranked(inventory(start))!=carry.ranked(expected):
        raise RuntimeError("Initial equipment, charges or potion counts differ from the handoff and capital stock")


def opening_choices(b,rows):
    """Audit the policy's pending level menus before any other orders."""
    mask=b.CARRY["skill_mask"]
    expected=range(mask.bit_count()+1,b.CARRY["level"]+1)
    if not expected:
        return []
    out=[]
    orders=np.flatnonzero((rows[:,0]&255)==24)
    if len(orders)<len(expected):
        raise RuntimeError("Missing skill choice after a victory")
    for level,j in zip(expected,orders):
        x,y=list(map(int,rows[j])),list(map(int,rows[j+1]))
        state=x[5]&0xffffffff
        skill=y[5]>>32
        offers=y[6]&0xffffffff
        updated=y[8]>>32
        if not (m.SKILLS.root<=state<m.SKILLS.leaves[0] and (x[0]>>8)&4095==1
                and (x[7]&65535)==b.CONTROL[0]+1 and (x[8]>>32)==mask
                and (y[0]&255)==55 and (y[5]&0xffffffff)==level
                and skill<24 and offers&(1<<skill) and (updated&mask)==mask
                and (updated^mask).bit_count()==1):
            raise RuntimeError(f"Bad pending skill selection at level {level}")
        out.append(dict(level=level,skill=carry.skills.SKILLS[skill].key,offers=carry.skills.keys(offers)))
        mask=updated
    return out


def inheritance(b,rows,episode):
    x=list(map(int,rows[-1]))
    if (x[0]&255)!=17 or not x[86]&1 or (x[7]&65535)!=b.CONTROL[0]+1:
        raise ValueError("Missing final victorious Duke snapshot")
    duke,xp=carry.duke_progress(b.UNITS,x)
    mask=x[8]>>32
    goods=inventory(x)
    if mask!=episode["skills"] or duke.level!=episode["level"] or xp!=episode.get("xp",xp):
        raise ValueError("Inconsistent level, hero or skill selection")
    record=carry.make(b.MISSION,duke.level,mask,goods,episode,xp=xp)
    if "items" in episode and len(record["eligible"])!=episode["items"]:
        raise RuntimeError("Handoff item count disagrees with final party")
    return record


class Audit:
    def __init__(self,g):
        self.g=g
        self.n=g.par.control
        self.ptr=g.gpu.alloc(self.n*4*len(FIELDS))
        self.trace=g.gpu.alloc(131072*m.TRACE_WORDS*8)
        self.index=U(0)
        self.seed=U(0)
        self.mode=I(0)
        def kernel(blocks,threads,trace):
            return g.gpu.prepare("saga_eval",blocks,threads,g.dist,g.greedy,self.ptr,
                                 trace,self.index,self.seed,self.mode)
        self.batch=kernel(self.n//g.par.threads,g.par.threads,DEV(0))
        self.single=kernel(1,1,self.trace)

    def evaluate(self,n,seed,mode=0,first=0):
        if n%self.n:
            raise ValueError("Holdout must consist of whole batches")
        out=np.empty((n,len(FIELDS)),np.int32)
        self.seed.value=seed
        self.mode.value=mode
        for j in range(0,n,self.n):
            self.index.value=first+j
            self.batch()
            out[j:j+self.n]=self.g.gpu.download(self.ptr,(self.n,len(FIELDS)))
        if np.any(out[:,24:26]) or (out[:,3]>m.LIMIT).any() or (out[:,1]==0).any():
            raise RuntimeError("Illegal, unfinished or overflowed validation episode")
        return out

    def replay(self,index,seed,mode,expected=None):
        self.seed.value=seed
        self.index.value=index
        self.mode.value=mode
        self.g.gpu.clear(self.trace,131072*m.TRACE_WORDS*8)
        self.single()
        result=self.g.gpu.download(self.ptr,len(FIELDS))
        if expected is not None and not np.array_equal(expected[:-1],result[:-1]):
            raise RuntimeError(f"Replay differs from simulation {expected} -> {result}")
        n=int(result[-1])
        if n>=131072:
            raise RuntimeError("Refusing to truncate replay")
        rows=self.g.gpu.download(self.trace,(n,m.TRACE_WORDS),np.uint64)
        verify_start(m.board,rows)
        opening_choices(m.board,rows)
        states=rows[(rows[:,0]&255)==24]
        if len(states)!=result[3] or not np.array_equal(states[:,0]>>34,np.arange(1,len(states)+1)):
            raise RuntimeError("Unrecorded policy decisions")
        codes=states[:,5]
        legal=m.inputs()[1]
        for s,a in zip(codes&0xffffffff,codes>>32,strict=True):
            if not (int(legal[int(s)])>>int(a))&1:
                raise RuntimeError(f"Unavailable action {a} in {s}")
        dynamic=states[:,73]==1
        if dynamic.any():
            idx=(codes[dynamic]&0xffffffff).astype(int)
            mask=(legal[idx,None]>>np.arange(9))&1
            probs=states[dynamic,64:73].astype(np.uint32).view(np.float32)
            if (not np.isfinite(probs).all() or (probs<0).any() or
                not np.allclose(probs.sum(axis=1),1.,atol=.00001) or
                (probs[mask==0]!=0).any()):
                raise RuntimeError("Bad contextual distribution in tape")
            if mode==1 and not np.array_equal(probs.argmax(axis=1),codes[dynamic]>>32):
                raise RuntimeError("Greedy action inconsistent with recorded logits")
        for v in states[:,6]:
            if v:
                s,a=divmod(int(v),9)
                if not (int(legal[s])>>a)&1:
                    raise RuntimeError(f"Unavailable conditional action {a} in {s}")
        if (rows[-1,0]&255)!=17:
            raise RuntimeError("Missing terminal snapshot")
        meta=dict(describe(result),index=int(index),seed=int(seed),mode=("sampled","greedy","uniform")[mode],
                  sha256=hashlib.sha256(rows.tobytes()).hexdigest())
        return rows,meta

    def weights(self):
        return self.g.gpu.download(self.g.weights,self.g.initial.shape,np.float32)

    def load(self,w):
        self.g.gpu.upload(w,self.g.weights)
        self.g.predict()
        self.g.gpu.sync()

    def export(self,folder,kind,index,seed,mode,expected,checkpoint):
        rows,meta=self.replay(index,seed,mode,expected)
        repeat,again=self.replay(index,seed,mode,expected)
        if again!=meta or not np.array_equal(repeat,rows):
            raise RuntimeError("Replay not reproducible")
        meta.update(kind=kind,checkpoint=checkpoint,scenario=m.board.scenario_config(),
                    context_decisions=int(np.count_nonzero(((rows[:,0]&255)==24)&(rows[:,73]==1))))
        # Save only the policy rows actually used by the recorded episode.
        rec=rows[(rows[:,0]&255)==24]
        visited=np.unique(np.r_[rec[:,5]&0xffffffff,rec[:,6]//9]).astype(np.int32)
        raw=self.g.gpu.download(self.g.dist,(m.STATES,8),np.float32)[visited]
        cdf=np.column_stack([np.zeros(len(visited)),raw,np.ones(len(visited))])
        probs=np.diff(cdf,axis=1)
        if not np.all(np.isfinite(probs)) or (probs<-.00001).any():
            raise RuntimeError("Invalid action distribution")
        np.savez_compressed(folder/"replay.npz",metadata=json.dumps(meta,ensure_ascii=False),rows=rows,
                            visited=visited,probabilities=probs,legal=m.inputs()[1][visited])
        if meta["won"]:
            handoff=inheritance(m.board,rows,meta)
            carry.write(folder/"duke.json",handoff)
            carry.read(folder/"duke.json",m.board.MISSION+1)
        return meta
