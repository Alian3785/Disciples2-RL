"""One-core, training-only screen for mutations from a live March PPO population.
Reuses the exact play<false> C++ code. GPU comparisons always have the last word.
"""
import ctypes as C
import argparse,hashlib,json,shutil,subprocess,sys,os,time
from pathlib import Path
import numpy as np
import march as m,train
from march_proposals import boost, menu_bank, read

ROOT=Path(__file__).parent.resolve()
CACHE=ROOT/".cache"
PRE=r"""
#define REST_HP 96
#define CAST_HP 80
#define __device__
#define __constant__
#define __forceinline__ inline
#define __popc __builtin_popcount
#define __popcll __builtin_popcountll
#define __ffs __builtin_ffs
#define __any_sync(mask,val) (val)
#define __syncwarp() ((void)0)
#define __funnelshift_l(x,y,n) __builtin_rotateleft32((x),(n))
#define __umulhi(x,y) (unsigned)(((unsigned long long)(x)*(unsigned)(y))>>32)
#define __double2int_rn(value) static_cast<int>(__builtin_roundeven(value))
#define API extern "C" __declspec(dllexport)
template <typename T,typename U> inline int min(T a,U b){return int(a)<int(b)?a:b;}
template <typename T,typename U> inline int max(T a,U b){return int(a)>int(b)?a:b;}
inline int abs(int a){return a>=0?a:-a;}
struct float4 {float x,y,z,w;};
"""
POST=r"""
API void screen(const int *best,int n,u32 seed,int *out) {
    for(int i=0;i<n;++i){
        Random r(i,seed);
        Agent ag{nullptr,best,1,nullptr,0};
        Episode ep=play<false>(ag,r);
        int *t=out+i*(12+COUNTER_N+CAMPS);
        t[0]=ep.moves; t[1]=ep.tactics; t[2]=ep.victories; t[3]=ep.clear; t[4]=ep.lost;
        t[5]=ep.nights; t[6]=ep.rests; t[7]=ep.enemy_actions; t[8]=ep.guards;
        t[9]=ep.survivors; t[10]=ep.hp_left; t[11]=ep.init_rounds;
        for(int j=0;j<COUNTER_N;++j)t[12+j]=ep.m[j];
        for(int j=0;j<CAMPS;++j)t[12+COUNTER_N+j]=!ep.remaining.has(j);
    }
}
"""
REF=list(train.COUNTERS+m.EXTRA_COUNTERS)
def binary(extra=""):
    # Configuration may have selected a profile with extra first-contact stats.
    REF[:] = train.COUNTERS + m.EXTRA_COUNTERS
    def readfile(f):
        return m.policy_source((ROOT/f).read_text(encoding="utf-8"))
    main=PRE+m.tables()+readfile("agent.cuh").split("// Whole warp")[0]
    main+="\n".join(readfile(f) for f in m.HEADERS)
    main+=readfile(m.SOURCE).split("D void collect(")[0]+POST+extra
    main+='\nAPI void *array(int i){switch(i){'
    main+=''.join(f'case {j}: return {name};' for j,name in enumerate(m.buffers()))
    main+='default:return nullptr;}}'
    tag=hashlib.sha256(main.encode()).hexdigest()[:16]
    lib=CACHE/f"march-{tag}.dll"
    if not lib.exists():
        cpp=lib.with_suffix('.cpp')
        cpp.write_text(main,encoding='utf-8')
        zig=shutil.which("zig") or CACHE/"cpu-tools/ziglang/zig.exe"
        subprocess.run([zig,"c++","-target","x86_64-windows-gnu","-mcpu=native","-shared",
            "-std=c++17","-O3","-nostdinc++","-nostdlib++","-fno-exceptions","-fno-rtti",
            "-Wno-unknown-pragmas","-Wno-pass-failed","-o",str(lib),str(cpp)],
            cwd=CACHE,env={**os.environ,'ZIG_GLOBAL_CACHE_DIR':str(CACHE/'zig-cache')},check=True)
    obj=C.CDLL(str(lib))
    obj.array.restype=C.c_void_p
    for i,arr in enumerate(m.buffers().values()):
        assert arr.flags.c_contiguous
        C.memmove(obj.array(i),arr.ctypes.data,arr.nbytes)
    obj.screen.argtypes=[C.c_void_p,C.c_int,C.c_uint,C.c_void_p]
    obj.screen.restype=None
    return obj

def samples(lib,best,n,seed):
    out=np.empty((n,len(REF)+len(m.board.CAMPS)),np.int32)
    assert best.dtype==np.int32 and best.flags.c_contiguous
    lib.screen(best.ctypes.data,n,seed,out.ctypes.data)
    return out

from functools import lru_cache

@lru_cache(maxsize=1)
def _inputs(observations, faction, lord, magic, gear):
    return m.features(),m.action_mask()

def inputs():
    # A single comparison process can load checkpoints with different
    # encodings of the same state numbers.
    return _inputs(m.OBSERVATIONS, m.board.FACTION, m.board.ACADEMY.lord, m.MAGIC, m.GEAR)

def actor(w,base=None,old=None):
    f,legal=inputs()
    new=np.empty(m.STATES,np.int32) if old is None else old.copy()
    for i,(l,r) in enumerate(zip(m.PHASES,(*m.PHASES[1:],m.STATES))):
        if base is not None and np.array_equal(w[i],base[i]):
            continue
        hidden=f[l:r]@w[i,:1024].reshape(32,32)
        logits=np.tanh(hidden,out=hidden)@w[i,1024:].reshape(32,16)[:,:9]
        logits[~legal[l:r]]=-np.inf
        new[l:r]=np.argmax(logits,axis=1)
    return new

def summary(arr):
    z=arr.mean(axis=0)
    d=dict(zip(REF,z))
    fields=('defeated','wins','lost','nights','deaths','forced','hero_levels','end_incubi','mizrael_wins')
    return " ".join(str(round(float(d[k]),3)) for k in fields)+" #60="+str(round(float(z[len(REF)+60]),3))

def guardian_values(x, exploration=False):
    """Reward preparation early. Rank late mutations by guardian victories."""
    impact=x[:,REF.index('mizrael_peak_damage')]/900.
    score=x[:,3]+.025*impact-.00025*x[:,REF.index('deaths')]
    if exploration:
        score+=(.003*np.minimum(x[:,2],18)+.002*np.minimum(x[:,REF.index('upgrades')],24)
                +.01*x[:,REF.index('end_incubi')]+.05*x[:,REF.index('mizrael_first_protected_pair')]
                +.12*impact+.01*x[:,REF.index('mizrael_episodes')])
    return score

def value(x,style):
    if m.OBJECTIVE=="mizrael":
        v=500*guardian_values(x,style<6 or style==15)
        if style in (20,21):
            # Maintain a second population on the far side of the low-level
            # rush optimum. These are selection scores, not game rewards.
            v+=(1.3*np.minimum(x[:,2],44)+2.5*np.minimum(x[:,REF.index('upgrades')],22)
                +9*x[:,REF.index('end_incubi')]+5*x[:,REF.index('end_knights')]
                +2*x[:,REF.index('hero_levels')]+3*x[:,REF.index('full_formation')]
                +6*x[:,REF.index('built_9')]+4*x[:,REF.index('built_3')]
                -1.0*x[:,REF.index('deaths')]+.0007*x[:,REF.index('xp')]
                -.015*x[:,5]+.15*x[:,REF.index('mizrael_peak_damage')])
        if style in (17,18,19):
            v+=(1.1*np.minimum(x[:,2],40)+1.55*np.minimum(x[:,REF.index('upgrades')],22)
                +7*np.minimum(x[:,REF.index('end_incubi')],3)+3*x[:,REF.index('end_knights')]
                +1.4*x[:,REF.index('hero_levels')]+2*x[:,REF.index('leadership_5')]
                +3*x[:,REF.index('end_two_incubi')]-0.6*x[:,REF.index('deaths')])
        if style==15:
            # Seek a population that actually completes the upper promotion
            # tiers before going to the capital. No credit for the sweep.
            v+=(1.2*np.minimum(x[:,REF.index('upgrades')],22)
                +4*x[:,REF.index('end_incubi')]+1.5*x[:,REF.index('end_knights')]
                +1.25*np.minimum(x[:,REF.index('buy_invulnerability')],3)
                -0.5*x[:,REF.index('deaths')])
        return float(v.mean())
    v=x.mean(axis=0)
    a=dict(zip(REF,v))
    sites=v[len(REF):]
    stage=a['defeated']
    # Select for both average and tail. A specialist population can
    # discover late-map solutions before its opening becomes reliable.
    reward=(stage+130*a['wins']+23*a['other_clear']+
        .25*np.percentile(x[:,2],85)+6*sites[60]+3*sites[42]+4*sites[41]
        +6*a['mizrael_wins']+1.5*a['end_incubi']+.35*a['hero_levels']
        +.2*a['upgrades']-.12*a['deaths']-.008*a['nights'])
    if style==1:
        reward+=2.6*a['hero_levels']+2*a['full_formation']-.43*a['deaths']+7*a['leadership_5']
    if style==2:
        reward+=.55*np.percentile(x[:,2],90)+9*a['outer']*.08+6*sites[60]
    if style==3:
        reward+=16*a['mizrael_wins']+8*a['mizrael_first_protected_pair']+2*a['end_two_incubi']
    if style==4:
        # Favour quick progress through the more difficult outer ring,
        # especially at the top end of the distribution.
        late=x[:,2]>=np.percentile(x[:,2],85)
        p=x[late,2]-.16*x[late,5]
        reward+=2.2*p.mean()+.55*x[:,2].max()+np.mean(x[:,2]>=72)*30
        reward+=a['bosses']*2.7+12*a['other_clear']+.7*a['outer']
    if style==5:
        late=x[:,2]>=np.percentile(x[:,2],85)
        p=x[late,2]-.1*x[late,5]
        reward+=1.2*p.mean()+.54*x[:,2].max()+np.mean(x[:,2]>=76)*35
        reward+=a['bosses']*2.7+40*a['other_clear']+.5*a['outer']+25*a['mizrael_wins']
        reward+=a['mizrael_first_protected_pair']*9+450*a['wins']+a['mizrael_last']*28
    if style in (6,7,8,9):
        # Once the whole map has been cleared, keep the direct objective
        # dominant even when the average number of wins dips slightly.
        close=x[:,2]>=74
        reward+=np.mean(close)*27+np.mean(x[:,2]>=78)*35+.25*x[:,2].max()
        reward+=62*a['other_clear']+14*a['mizrael_last']+440*a['wins']+13*a['mizrael_wins']
        reward+=9*a['mizrael_first_protected_pair']-.20*a['deaths']-.024*a['nights']
        if style==9:
            reward+=np.mean(x[:,2]>=60)*36+4*sites[40]+4*sites[60]+a['hero_levels']*3.
        if style==7:
            reward+=np.mean(x[:,2]>=45)*26+.18*np.percentile(x[:,2],22)+a['hero_levels']*2
        if style==8:
            reward+=450*a['wins']+8*a['mizrael_wins']+22*a['mizrael_first_protected_pair']
    return reward

def push(run,w,seed,serial,note):
    name=f"challenge_screen_{seed:06d}_{serial:05d}.npz"
    meta=json.loads((run/'clock.json').read_text())
    tmp=run/("proposing_"+name)
    np.savez(tmp,weights=w,seed=meta["seed"],signature=meta["signature"],parent=note)
    tmp.replace(run/name)

def soften(w,limit=4.5):
    head=w[:,1024:].reshape(m.BANKS,32,16)[:,:,:9]
    head*=np.minimum(1.,limit/np.maximum(np.std(head,axis=(1,2),keepdims=True),.0001))
    return w

def guardian_proposal(rng,base,style):
    """Correlated actor mutations for overcoming the unprepared rush plateau."""
    w=base.copy()
    pick=lambda seq:seq[int(rng.integers(len(seq)))]
    u=rng.random
    keep=lambda:pick([.025,.075,.22,.52])
    # Jointly vary early recruitment and the buildings needed to spend XP.
    if u()<.54:
        army=pick([(0,0,1,1,1),(0,1,1,0,1),(1,0,1,1,0),(1,0,0,1,1),(2,0,1,1,1)])
        boost(w,5,[(15+j,{a:12.}) for j,a in enumerate(army)],keep())
        boost(w,9,[(0,{1:10.,2:rng.uniform(8.7,11.4),0:6.,5:9. if army[0]==2 else -1.}),
                   (22,{pick([2,3,3,3]):19.}),(19,{2:4.}),(20,{2:3.})],keep())
    # Compare routes through early, middle and outer groups versus
    # settlements and supply trips. The capital always remains a legal goal.
    if u()<.64:
        e=pick([19,19,20])
        boost(w,1,[(1,{0:11.,1:9.,2:7.,3:5.,4:3.,5:rng.uniform(4.,12.),6:13.,7:-2.,8:1.}),
                   (17,{7:rng.uniform(4.,15.),8:rng.uniform(2.,11.)}),
                   (18,{7:rng.uniform(7.,19.)}),(e,{7:rng.uniform(10.,21.),8:rng.uniform(6.,20.)}),
                   (pick([10,11,12,20]),{8:rng.uniform(1.,13.)})],keep())
        boost(w,11,[(3,{0:9.}),(9,{0:rng.uniform(1.,10.)}),
                    (pick([10,14,15]),{1:rng.uniform(8.,18.)}),
                    (12,{1:rng.uniform(0.,14.)})],keep())
        boost(w,2,[(2,{0:rng.uniform(3.,16.),5:rng.uniform(6.,17.),6:4.,7:5.})],keep())
    if u()<.62:
        boost(w,3,[(3,{0:7.,1:3.,2:3.,3:3.,6:-3.,8:-3.}),
                   (19,{4:14.,5:11.}),(21,{5:11.,7:14.}),(22,{7:17.}),
                   (25,{6:28.}),(17,{1:5.,2:6.,3:7.}),(18,{2:7.,3:9.,4:11.})],keep())
        boost(w,7,[(7,{1:13.,2:10.,3:7.,4:5.})],keep())
        boost(w,6,[(18,{0:12.,1:9.})],keep())
        boost(w,4,[(15+j,{j:10.}) for j in range(6)]+[(29,{3:7.,4:6.,5:5.})],keep())
    if u()<.33:
        boost(w,0,[(0,{0:10.}),(17,{8:rng.uniform(3.,13.)}),
                   (18,{8:14.}),(19,{8:17.})],keep())
    if u()<.35:
        boost(w,12,[(j+15,{j:12.}) for j in range(6)]+[(27,{6:-8.,7:-8.,8:-8.})],keep())
    return w

def mutation(rng,base,library,style):
    w=base.copy()
    pick=lambda seq:seq[int(rng.integers(len(seq)))]
    u=rng.random()
    if m.OBJECTIVE=="mizrael" and style in (20,21) and u<.26:
        if u<.075:
            boost(w,9,[(0,{1:10.,2:rng.uniform(8.5,12.),0:6.}),
                       (22,{3:22.}),(19,{2:4.}),(20,{2:3.})],.03)
        elif u<.16:
            boost(w,1,[(1,{0:11.,1:9.,2:7.,3:5.,4:3.,5:rng.uniform(0.,13.),6:13.,7:-6.}),
                       (17,{7:rng.uniform(5.,17.)}),(18,{7:rng.uniform(10.,19.)}),
                       (19,{7:rng.uniform(8.,20.)}),(20,{7:rng.uniform(6.,19.)})],.04)
            boost(w,11,[(3,{0:11.}),(15,{1:18.}),(14,{1:7.})],.12)
        elif u<.22:
            w=guardian_proposal(rng,base,style)
        else:
            boost(w,3,[(21,{5:17.,7:16.}),(19,{4:12.,5:9.}),(25,{6:17.})],.65)
        return w
    if m.OBJECTIVE=="mizrael" and style in (18,19) and u<(.64 if style==18 else .25):
        return guardian_proposal(rng, base, style)
    if m.OBJECTIVE=="mizrael" and style in (15,16,17,19) and u<.53:
        # Correlate candidate changes in the upgrade, travel and shopping
        # policies. Only live, freshly trained actors supply weights.
        g=rng.uniform(6.,22.)
        damp=pick([.12,.32,.6,.85])
        option=int(rng.integers(8))
        if option in (0,1,2):
            branch=pick([2,3,3])
            boost(w,9,[(0,{1:g,2:g*rng.uniform(.85,1.3),0:g*.65}),
                       (19,{2:g*.5}),(20,{2:g*.65}),(22,{branch:g*1.35})],damp)
            if option:
                party=pick([(0,0,1,1,1),(0,1,1,0,1),(0,1,1,1,0),(2,0,1,1,1),(1,0,0,1,1)])
                boost(w,5,[(15+j,{a:g}) for j,a in enumerate(party)],damp)
        elif option in (3,4):
            boost(w,1,[(1,{0:g,1:.82*g,2:.66*g,3:.44*g,4:.23*g,5:g*.9,6:g*1.12,8:g*.35}),
                       (17,{7:1.13*g}),(18,{7:g*rng.uniform(.4,1.3)}),
                       (pick([19,19,20]),{7:g*rng.uniform(.5,1.7),8:g*rng.uniform(.2,1.4)})],damp)
            boost(w,11,[(3,{0:g}),(pick([10,14,15]),{1:g*rng.uniform(1.,2.)}),
                        (9,{0:g*.7}),(12,{1:g*rng.uniform(0.,1.4)})],damp)
        elif option==5:
            boost(w,3,[(21,{5:g,7:g*1.2}),(22,{7:g*1.6}),(19,{4:g}),(25,{6:g*1.4})],damp)
            boost(w,7,[(7,{1:g,2:g*.78,3:g*.54,4:g*.44})],damp)
        elif option==6:
            boost(w,2,[(2,{0:g,5:g*rng.uniform(.2,1.9),6:g*.5,7:g*.8})],damp)
            boost(w,1,[(pick([19,20,21,11,10]),{8:g*rng.uniform(.2,1.4)})],1.)
        else:
            boost(w,3,[(3,{6:-g}),(25,{6:g*2.7})],damp)
            boost(w,6,[(18,{0:g,1:g*.8})],damp)
            boost(w,4,[(15+j,{j:g}) for j in range(6)]+[(29,{3:g*.6,4:g*.5,5:g*.4})],damp)
    elif style==9 and u<.56:
        # Explore a lesson for the leader before entering the outer ring.
        # The same operation may choose a shop, revival or a regular fight
        # instead. Training costs gold and repeated visits cost time.
        g=rng.uniform(7.,32.)
        factor=pick([.34,.73,1.])
        case=int(rng.integers(10))
        if case<4:
            boost(w,3,[(23,{7:g*1.65})],factor)
            boost(w,8,[(0,{1:g*1.85}),(14,{pick([3,4,5]):g*1.2})],.27)
            if case<3:
                boost(w,15,[(16,{0:g*1.65}),(14,{0:-g*.8}),(15,{0:g*rng.uniform(-1.,1.)})],factor)
            if case==2:
                boost(w,2,[(17,{8:g*.4}),(18,{8:g*.5}),(20,{8:-g*1.4})],.77)
        elif case==4:
            boost(w,3,[(21,{5:g,7:g*.84}),(23,{7:g*.9}),(16,{0:g*.1}),(25,{6:g})],factor)
            boost(w,5,[(14,{1:g*2})],1.)
        elif case==5:
            boost(w,12,[(j+15,{j:g}) for j in range(6)]+[(22,{8:g*rng.uniform(-.35,1.)}),
                 (25,{7:g*.12}),(28,{8:g*rng.uniform(-.3,1.)})],factor)
        elif case==6:
            boost(w,1,[(pick([8,9,10,11,12,20]),{pick([0,1,2,3,4,5,8]):g}),
                       (17,{7:g*1.4}),(18,{7:g*1.4})],factor)
        elif case==7:
            boost(w,4,[(15+j,{j:g}) for j in range(6)]+[(22,{1:g*1.5}),(30,{1:g})],factor)
        elif case==8:
            boost(w,3,[(24,{6:g*rng.uniform(.25,1.1)}),(22,{7:g*1.15})],.95)
            boost(w,6,[(6,{4:g,1:g*.32}),(18,{0:g*2,1:g*1.2})],.6)
        else:
            boost(w,14,[(21,{1:g,2:g}),(25,{1:g*.9}),(26,{2:g*.9}),(23,{0:g*.4})],factor)
    elif style in (7,8) and u<.33:
        gain=rng.uniform(6,23)
        strength=pick([.3,.55,.88,1.0])
        target=pick([0,1,1,2,3,4,5,11,12,12,13,14] if style==7 else [0,1,2,3,3,4,4,6,7,11,11,12])
        if target==0:
            boost(w,0,[(18,{8:gain}),(17,{8:gain*rng.uniform(-1,.8)}),(20,{8:gain*.15})],strength)
        if target==1:
            boost(w,1,[(pick([1,17,18,19,20,21,11,12]),{pick([7,3,4,8,1,2]):gain*rng.uniform(-1.,1.)})],strength)
        if target==2:
            boost(w,2,[(pick([2,19,20]),{pick([0,5,6,7,8,4,2]):gain*rng.uniform(-1,1)})],strength)
        if target==3:
            boost(w,3,[(25,{6:gain*3}),(21,{5:gain,7:gain*.88}),(3,{8:-gain}),(16,{0:gain*.2}),(23,{7:gain*1.35})],strength)
        if target==4:
            boost(w,4,[(15+j,{j:gain}) for j in range(6)]+[(29,{3:2,4:2,5:2})],strength)
        if target==5:
            boost(w,5,[(19,{1:gain}),(18,{1:gain}),(17,{0:gain}),(16,{0:gain})],strength)
        if target==6:
            boost(w,6,[(18,{0:gain,1:gain*.7,2:gain*.3}),(6,{4:gain*.45})],strength)
        if target==7:
            boost(w,7,[(7,{1:gain,2:gain*.85,3:gain*.5,4:gain*.6})],strength)
        if target==11:
            boost(w,11,[(15,{1:gain*1.5}),(9,{0:gain*.7}),(3,{0:gain*.35}),(14,{1:gain*.2})],strength)
        if target==12:
            boost(w,12,[(j+15,{j:gain}) for j in range(6)]+[(27,{6:-gain*.32,7:-gain*.4,8:-gain*.2})],strength)
        if target==13:
            boost(w,13,[(5,{4:gain,3:gain*.8,2:gain*.6}),(13,{4:-gain*1.5})],strength)
        if target==14:
            boost(w,14,[(21,{1:gain,2:gain}),(25,{1:gain*1.3}),(26,{2:gain*1.3})],strength)
    elif u<.24 or (style in (7,8) and u<.45):
        menus=pick([(0,1,2,11),(1,),(2,15),(12,),(5,9),(3,4),(1,11),(3,6,7),(9,),(0,),(5,),(13,14),(16,17)])
        group=[menu_bank(menu) for menu in menus]
        w[group]=pick(library)[group]
    elif u<.31:
        # Keep or alter number and placement of casters, experiment
        # with non-physical damage and the best hero build.
        gang=pick([(0,0,1,1,1),(0,1,0,1,1),(1,1,0,0,1),(1,0,1,0,0),
                   (0,0,1,1,0),(2,0,1,1,0),(2,0,0,1,1),(2,0,1,0,1),(1,0,0,1,0),(1,1,1,0,0)])
        boost(w,5,[(15+j,{k:16}) for j,k in enumerate(gang)],.06)
        if gang[0]==2 or rng.random()<.25:
            branch=pick([3,3,3,2])
            boost(w,9,[(0,{1:8,2:9,3:-2,0:4,5:10 if gang[0]==2 else -3}),(22,{branch:15})],.06)
    else:
        menu=pick([0,1,1,1,1,1,1,2,2,2,3,3,3,4,5,6,7,9,11,11,12,12,12,13,14,15,16,17])
        bank=menu_bank(menu)
        b=w[bank,1024:].reshape(32,16)[:,:9]
        a=w[bank,:1024].reshape(32,32)
        scale=pick([.08,.24,.55,1.,1.4])
        if rng.random()<.45:
            if rng.random()<.72:
                j=rng.integers(9)
                b[:,j]+=rng.normal(0,max(.08,b[:,j].std())*scale,32)
            else:
                a+=rng.normal(0,.1*scale,a.shape)
        else:
            features=[
                (0,16,17,18,19,20,21,24,26),(1,1,1,8,9,10,11,12,13,14,17,18,19,20,21),
                (2,2,8,9,10,11,12,13,14,15,16,17,18,19,20),(3,12,13,14,16,17,18,19,20,21,22,23,24,25,26,27),
                tuple(range(15,32)),(5,15,16,17,18,19,21,22),(6,15,16,17,18),(7,13,14,23),
                (0,14),(0,0,15,16,17,19,20,22),(1,16),tuple(range(8,24)),
                (2,2,15,16,17,18,19,20,21,22,23,24,25,27,28),(5,12,13,14,15,16),(6,20,21,22,23,24,25,26,27,28),(7,10,11,12,13,14,15,16),
                (1,8,9,12,13,14,15),(2,8,9,10,14,15,16,17,23,24)]
            shift=pick([1.5,4,8,14,22])
            terms=[]
            for _ in range(pick([1,1,2,3])):
                flag=pick(features[menu])
                changes={int(rng.integers([9,9,9,9,6,6,5,6,6,8,8,2,9,5,3,6,3,2][menu])):rng.uniform(-shift,shift) for i in range(3)}
                terms.append((flag,changes))
            boost(w,menu,terms,pick([1.,1.,1.,.72]))
    return w

def screen(run,seconds,seed,style,parent):
    t0=time.monotonic()
    rng=np.random.default_rng(seed)
    meta=m.configure_run(run)
    lib=binary()
    if parent.startswith('seen_'):
        with np.load(run/(parent+'.npz')) as file:
            w=file['weights'].copy()
        # Revert to pre-sharpened scale for the next search.
        w[:,1024:].reshape(m.BANKS,32,16)[:,:,:9]*=.42
    else:
        w=read(run,parent)
    soften(w)
    last=(w,actor(w))
    others=sorted(run.glob("archive_*.npz"))+sorted(run.glob("initial_*.npz"))
    library=[soften(read(run,z.stem)) for z in others]+[w]
    scores=[last]
    best=-1e9
    calls=steps=sent=0
    history=run/f"screen_{seed}.jsonl"
    deadline=time.time()+seconds
    from datetime import datetime
    deadline=min(deadline,datetime.fromisoformat(meta['start_utc']).timestamp()+meta['duration']-20)
    g=0
    while time.time()<deadline:
        cycle=list(scores)
        key=int(rng.integers(1<<31))
        for _ in range(24):
            b,old=scores[int(rng.integers(len(scores)))]
            alt=mutation(rng,b,library+[i[0] for i in scores],style)
            actions=actor(alt,b,old)
            if not np.array_equal(actions,old):
                cycle.append((alt,actions))
        ranked=[]
        for c in cycle:
            n=128 if style in (6,7,8,9,16) else 40
            sample=samples(lib,c[1],n,key)
            calls+=n;steps+=int(sample[:,:2].sum())
            ranked.append((value(sample,style),c,sample))
        ranked.sort(key=lambda t:-t[0])
        scores=[]
        for v,c,s in ranked:
            if all(not np.array_equal(s[:,2],p) for p in (z[2][:,2] for z in scores)):
                scores.append((v,c,s))
            if len(scores)>=5:break
        scores=[it[1] for it in scores]
        if g%5==0 or ranked[0][2][:,3].sum()>0 and g%2==0:
            reps=1024 if style in (6,7,8,9,16) else 320
            s=samples(lib,scores[0][1],reps,int(rng.integers(1<<31)))
            calls+=reps;steps+=int(s[:,:2].sum())
            val=value(s,style)
            if val>best or g%35==0 or s[:,3].sum()>0 and g%12==0:
                note=dict(style=style,parent=parent,seed=seed,generation=g,episodes=calls,steps=steps,
                          relative_s=time.monotonic()-t0,score=val,summary=summary(s))
                with history.open("a") as f: print(json.dumps(note),file=f)
                print(g,round(time.monotonic()-t0,2),round(val,3),summary(s),flush=True)
                if (val>best+.75 or g%35==0 or s[:,3].sum()>0 and g%12==0) and g>0:
                    out=scores[0][0].copy()
                    last=out,actor(out)
                    library.append(out)
                    # Compare lower-entropy offspring while leaving the critic intact.
                    sharpen=m.OBJECTIVE=="mizrael" and style==16
                    scale=rng.choice([30.,90.,180.] if sharpen else [1.5,2.25,4.0])
                    out[:,1024:].reshape(m.BANKS,32,16)[:,:,:9]*=float(scale)
                    push(run,soften(out,512. if sharpen else 20.),seed,sent,json.dumps(note))
                    sent+=1
                best=max(best,val)
        g+=1
    print("screened",g,calls,steps,sent,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run",type=Path)
    cli.add_argument("seconds",type=int)
    cli.add_argument("seed",type=int)
    cli.add_argument("style",type=int)
    cli.add_argument("--parent",default="current")
    screen(**vars(cli.parse_args()))
