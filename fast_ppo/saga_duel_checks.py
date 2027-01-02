"""Compare scripted CUDA duels against full combat, including RNG and counters.

Run python -B fast_ppo/saga_duel_checks.py 2 3 5 7 from the project root.
Use --quick to restrict the sweep to troops appearing on the map.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np

import cuda_driver
from saga_ppo import params
from saga_replay import config, m, train


FIELDS = ("result", "rng_a", "rng_b", "hp_01", "hp_2", "hp_34", "hp_5",
          "defender_hp", "rounds", "enemy_actions", "guards", "moves", "tactics",
          "attacker_xp", "attacker_id", "entry_hurt", "hurt_mask", "illegal")

KERNEL = r"""
// Both lanes write their initial RNG from the same case ID, not their thread ID.
EXPORT void duel_cases(const int *cases,u32 *out,int n,int offset) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int row=tid>>1;
    unsigned peers=__ballot_sync(0xffffffffu,row<n);
    if(row>=n) return;
    const int *c=cases+8*row;
    int k=c[0],v=c[1],i=c[2],slot=c[3],j=c[4];
    int index=offset+row;
    Random r(index,20270101u+u32(index)*17u);
    Episode ep;
    Party p;
    p.units=p.hp=Six{};
    p.skills=0;p.identity=1;p.inv=p.more=p.hands=p.carried=0;
    p.leader=(index&8)?(i+1)%6:i;
    p.place(i,k,c[5]);
    // Field stack zero has no script copier on the tested missions.
    // Some tests place it on an owned city gate for the armor bonus.
    ep.side[0]=ep.side[SG_FIELDS+SG_CAPS]=2;
    ep.at[0]=c[7]?sg_fgate[SG_CAPS]:-1;
    ep.troops[0]=put(0,j,v,10);
    ep.formation_bits[0]=slot<<(4*j);
    ep.life[0]=put(0,j,c[6],10);
    ep.automatic=true;ep.focus=p.identity;
    Agent script{nullptr,nullptr,0,nullptr,0};
    int result=sg_tactics<false>(0,p,script,r,ep,0);
    // The test hook puts the actual number of fast rounds into terminal.
    // It is not otherwise used by sg_tactics or battle.
    u32 fields[]={u32(result),r.a,r.b,u32(p.hp.lo),u32(p.hp.lo>>32),u32(p.hp.hi),u32(p.hp.hi>>32),
                  u32(lane(ep.health(0),j)),u32(ep.init_rounds),u32(ep.enemy_actions),
                  u32(ep.guards),u32(ep.moves),u32(ep.tactics),u32(p.exp(i)),u32(p.id(i)),
                  u32(ep.entry_hurt),u32(ep.hurt[0]&1),u32(ep.m[M_illegal])};
    constexpr int nf=sizeof(fields)/sizeof(fields[0]);
    u32 bad=0,original=0,candidate=0;
    #pragma unroll 1
    for(int q=0;q<nf+COUNTER_N;q++) {
        u32 value=q<nf?fields[q]:u32(ep.m[q-nf]);
        u32 other=__shfl_xor_sync(peers,value,1);
        if(!bad && value!=other) {bad=q+1;original=other;candidate=value;}
    }
    if(tid&1) {
        u32 *x=out+8*row;
        x[0]=bad;x[1]=original;x[2]=candidate;x[3]=ep.terminal;
        x[4]=result;x[5]=ep.init_rounds;x[6]=ep.m[M_forced];x[7]=ep.m[M_illegal];
    }
}
"""

def differential(src):
    # Even lanes use the full battle loop and tactical observations. Odd
    # lanes run the optimized duel with the same scripted policy and seed.
    for suffix in (" {"," a=first(targets|128);"):
        call="if(ep.scripted_combat())"+suffix
        assert src.count(call)==1
        src=src.replace(call,"if((threadIdx.x&1) && ep.scripted_combat())"+suffix)
    hook="if(!learn && ep.automatic && !ep.capped()) initial_round=sg_duel_rounds(b,p,r,ep);"
    assert src.count(hook)==1
    src=src.replace(hook,hook.replace("if(!learn", "if((threadIdx.x&1) && !learn")+
                    "\n    ep.terminal=initial_round;")
    for name in ("sample","saga_eval","saga_check","roll"):
        start=src.index("EXPORT void "+name+"(")
        end=src.index("\n}",start)
        src=src[:src.index("{",start)+1]+src[end:]
    return src+KERNEL


def eligible():
    a=m.unit_arrays()
    b=m.board
    def plain(k):
        x=lambda key:int(a["unit_"+key][k])
        if (x("twice") or x("second") or x("number")==164 or x("base")==16 or
                x("size")!=1 or x("immune") or x("ward")):
            return False
        return ((x("role")<2 and x("primary")==1 and x("source")==m.element("weapon")) or
                (x("role")==3 and x("primary")==6 and x("reach")!=1))
    all_ids=[k for k in range(1,b.COMPACT) if plain(k)]
    present={k for group in b.ENEMIES for k,_ in group}
    real=[k for k in all_ids if k in present]
    key=[b.NUM[v] for v in (22,47,19,44) if b.NUM.get(v) in all_ids]
    assert b.MIZRAEL!=0 and not any(a["unit_primary"][k]==20 for k,_ in b.ENEMIES[0])
    assert max(a["unit_hp"][all_ids])<1024 and len(key)==4
    return all_ids,real,key


def samples(mission,quick=False):
    ids,real,key=eligible()
    rng=np.random.default_rng(20270101+mission)
    hp=np.asarray([u.hp for u in m.board.UNITS],dtype=np.int32)
    specs=[(key,6,6),(real,6,1)]
    if not quick:
        specs.append((ids,1,1))
    for group,lanes,variants in specs:
        # All six actual slots on both sides. For troops on the map also
        # exercise every compact lane of the defender independently.
        n=len(group)**2*36*lanes*variants
        a=np.empty((n,8),np.int32)
        data=np.arange(n)
        for col,radix in [(2,6),(3,6),(4,lanes),(0,len(group)),(1,len(group))]:
            val=data%radix
            a[:,col]=np.asarray(group)[val] if col<2 else val
            data//=radix
        if lanes==1:
            a[:,4]=rng.integers(6,size=n)
        a[:,7]=rng.integers(2,size=n)
        for col in (0,1):
            cap=hp[a[:,col]]
            a[:,5+col]=rng.integers(1,cap+1)
            mode=data if variants>1 else rng.integers(6,size=n)
            a[mode==0,5+col]=cap[mode==0]
            a[mode==col+1,5+col]=1
            a[mode==3,5+col]=np.maximum(1,cap[mode==3]-1)
        yield a


def run(mission,args):
    config(mission,None)
    par=params(mission,64,64,64)
    src=differential(train.cuda_source(m))
    names=(*FIELDS,*m.EXTRA_COUNTERS)
    assert len(names)==18+int(re.search(r"COUNTER_N=(\d+)",src)[1])
    ids,real,key=eligible()
    sizes=[len(a) for a in samples(mission,args.quick)]
    print(f"S{99+mission} compact={len(ids)} on-map={len(real)} key={len(key)} cases={sum(sizes)}",
          flush=True)
    if args.cpu_only:
        return
    options=[f"-DREST_HP={par.rest_hp}",f"-DCAST_HP={par.cast_hp}","--Ofast-compile=max","-w"]
    gpu=cuda_driver.Cuda()
    try:
        for retry in range(5):
            try:
                gpu.build(src,options)
                break
            except subprocess.CalledProcessError as e:
                if retry==4 or e.returncode not in (-1073741819,3221225477): raise
        build=gpu.build_id
        m.upload(gpu)
        gpu.call("cuCtxSetLimit",0,cuda_driver.S(65536))
        batch=16384
        cases=gpu.alloc(batch*8*4)
        out=gpu.alloc(batch*8*4)
        n,offset=cuda_driver.I(),cuda_driver.I()
        kernel=gpu.prepare("duel_cases",2*batch//64,64,cases,out,n,offset)
        count=rounds=fast=forced=0
        results={-1:0,0:0,1:0}
        for rows in samples(mission,args.quick):
            for start in range(0,len(rows),batch):
                a=rows[start:start+batch]
                n.value=len(a);offset.value=count
                gpu.upload(a,cases)
                kernel()
                y=gpu.download(out,(len(a),8),np.int32)
                bad=np.flatnonzero((y[:,0]!=0)|(y[:,3]<=0)|(y[:,7]!=0)|
                                   (y[:,3]!=np.minimum(y[:,5],75)))
                if len(bad):
                    j=int(bad[0]);code=int(y[j,0])
                    raise AssertionError(dict(index=count+j,case=a[j].tolist(),
                                              numbers=[m.board.UNITS[k].number for k in a[j,:2]],
                                              field=names[code-1] if code else "coverage",
                                              output=y[j].tolist()))
                count+=len(a);rounds+=int(y[:,5].sum())
                fast+=int(y[:,3].sum());forced+=int(y[:,6].sum())
                for k in results:
                    results[k]+=int((y[:,4]==k).sum())
            print("passed",count,"forced",forced,flush=True)
        assert count==sum(sizes)==sum(results.values()) and all(results.values()) and forced
        report=dict(mission=mission,build=build,cases=count,results=results,forced=forced,
                    rounds=rounds,fast_rounds=fast,counters=len(m.EXTRA_COUNTERS),mismatches=0)
        print(report,flush=True)
        if args.output:
            args.output.mkdir(exist_ok=True,parents=True)
            dest=args.output/("duel-"+("quick-" if args.quick else "")+str(mission)+".json")
            dest.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    finally:
        gpu.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("missions",nargs="+",type=int,choices=[2,3,5,7])
    p.add_argument("--cpu-only",action="store_true")
    p.add_argument("--output",type=Path)
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    for mission in args.missions: run(mission,args)
