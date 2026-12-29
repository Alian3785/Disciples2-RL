"""Calibrate a Frontier encounter with fixed parties and a reproducible attack policy.

No PPO weights or world decisions are involved. Each thread runs the actual CUDA
combat function, with a different battle seed. A roster may include both ranks.
"""
from pathlib import Path
import numpy as np

from cuda_driver import Cuda, I, U
import frontier as f
import frontier_map as board

KERNEL = r"""
EXPORT void matchup(const u64 *friends,const u64 *opponents,int n_party,int rolls,
                    const int *policy,u32 seed,int *out) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int match=t/rolls;
    const u64 *party=friends+5*(match%n_party);
    const u64 *enemy=opponents+4*(match/n_party);
    Party p;
    p.units=party[0];p.hp=party[1];p.elixirs=party[2];p.leader=party[3];
    if(party[4]) p.bags&=~4;
    Episode ep;
    Combat b(int(enemy[3]),p,enemy[0],int(enemy[1]),enemy[2]);
    Random r(t%rolls,seed);
    Agent agent{nullptr,policy,1,nullptr,0};
    int result=fight<false>(b,p,agent,r,ep);
    int alive=result==1?__popc(b.active):0;
    int *dest=out+4*match;
    if(result==1) atomicAdd(dest,1);
    if(alive) atomicAdd(dest+1,alive);
    atomicAdd(dest+2,ep.init_rounds);
    if(result==0 || result==-2) atomicAdd(dest+3,1);
}
"""

def side(units, armor=(), accuracy=(), strength=(), speed=(), claw=True):
    """Build a full-HP party. Buff target indices are physical slots."""
    if len(units)!=6 or sum(1<=k<=7 for k in units)!=1:
        raise ValueError("Expected one Duke in a six-slot formation")
    if any(board.UNITS[k].size==2 and (i>=3 or units[i+3]) for i,k in enumerate(units)):
        raise ValueError("A large ally requires a complete column")
    leader=next(i for i,k in enumerate(units) if 1<=k<=7)
    if sum(board.UNITS[k].size for k in units)>4+(units[leader]>=3)+(units[leader]>=6):
        raise ValueError("Insufficient leadership")
    potions=(armor,accuracy,strength,speed)
    if any(len(s)>limit or len(set(s))!=len(s) or any(not units[i] for i in s)
           for s,limit in zip(potions,(5,2,1,1),strict=True)):
        raise ValueError("Impossible potion distribution")
    return [board.pack(units,8),board.pack([board.UNITS[k].hp for k in units],10),
            board.pack([sum(1<<j for j,s in enumerate(potions) if i in s) for i in range(6)],4),
            leader,int(claw)]

def enemy(roster):
    g=roster if isinstance(roster,int) else board.ELITE
    squad=board.ENEMIES[g] if isinstance(roster,int) else board.squad(roster)
    return [board.pack([k for k,_ in squad],8),board.pack([j for _,j in squad],4),
            board.pack([board.UNITS[k].hp for k,_ in squad],10),g]

def policy(style):
    # Attack a reachable target, prioritize the master, then lethal attacks
    # and wounded enemies. Guard only if completely blocked by the front row.
    mask=f.action_mask()
    result=np.argmax(mask,axis=1).astype(np.int32)
    if style=="focus":
        targets=np.arange(f.STATES-f.NAV)//64%7-1
        result[f.NAV:]=np.where(targets<0,6,targets)
    elif style=="right":
        right=mask[f.NAV:,:6]
        result[f.NAV:]=np.where(right.any(1),5-np.argmax(right[:,::-1],axis=1),6)
    elif style!="left":
        raise ValueError(style)
    # Unreachable cache rows may combine a priority hint with a masked target.
    bad=~mask[np.arange(f.STATES),result]
    result[bad]=np.argmax(mask[bad],axis=1)
    return result

def compare(rosters,parties,rolls=4096,seed=247,style="focus"):
    if not rolls or rolls%64 or not len(rosters) or not len(parties):
        raise ValueError("Set a nonzero number of matchups, with 64-aligned samples")
    base=Path(__file__).parent
    core=f.tables()+"\n".join((base/x).read_text(encoding="utf-8") for x in
                              ("agent.cuh",*f.HEADERS))+"\n"
    gpu=Cuda()
    try:
        gpu.build(core+KERNEL,["-DREST_HP=96","-DCAST_HP=80","--diag-suppress=177"])
        f.upload(gpu)
        a=gpu.upload(np.asarray(parties,dtype=np.uint64))
        b=gpu.upload(np.asarray([enemy(x) for x in rosters],dtype=np.uint64))
        moves=gpu.upload(policy(style))
        count=len(rosters)*len(parties)
        out=gpu.alloc(count*4*4)
        gpu.prepare("matchup",count*rolls//64,64,a,b,I(len(parties)),I(rolls),moves,U(seed),out)()
        return gpu.download(out,(len(rosters),len(parties),4))
    finally:
        gpu.close()

def lineups(duke=7):
    return [(11,duke,11,0,21,0),(11,duke,11,21,21,0),(11,duke,11,21,21,21)]

def default_parties(duke=7):
    four,five,six=lineups(duke)
    incubus=(*four[:4],19,0)
    return {"4M":side(four),"4I":side(incubus),"5M":side(five),
            "4M+2":side(four,armor=(1,4)),"4I+2":side(incubus,armor=(1,4)),
            "5M+2":side(five,armor=(1,4)),"6M":side(six)}

def report(rolls=16384,seed=12789):
    """Independent combat only. No campaign, training or learned model."""
    opponents=[board.ELITE,board.MASTER]
    result={}
    for duke in (6,7):
        parties=default_parties(duke)
        counts=compare(opponents,list(parties.values()),rolls=rolls,seed=seed)
        print(f"Duke {duke}, Claw, full HP, fixed targeting. {rolls} fights per group.")
        print("Formation   "+" ".join(f"{key:>8}" for key in parties))
        for roster,row in zip(opponents,counts,strict=True):
            print(f"{board.SQUADS[roster]:11} "+" ".join(f"{100*count/rolls:7.2f}%" for count in row[:,0]))
            result[f"{duke}_{roster}"]={name:int(x) for name,x in zip(parties,row[:,0],strict=True)}
    return dict(trials=rolls,seed=seed,wins=result)

if __name__=="__main__":
    report()
