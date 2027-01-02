// Built with NVRTC, after arena constants and before the simulator.
using u32 = unsigned;
using u64 = unsigned long long;
#define D __device__ __forceinline__
#define EXPORT extern "C" __global__


D u32 hash32(u32 v) {
    v ^= v >> 16; v *= 0x7feb352du;
    v ^= v >> 15; v *= 0x846ca68bu;
    return v ^ (v >> 16);
}

D u32 rotl(u32 x, int n) { return __funnelshift_l(x, x, n); }

// xoroshiro64**. Both words are private to the episode, never shared by lanes.
struct Random {
    u32 a, b;
    D Random(u32 episode, u32 seed)
        : a(hash32(episode ^ seed)), b(hash32(seed + 0x9e3779b9u)) {
        if (!(a|b)) b=1;
    }
    D u32 draw() {
        u32 x=a, y=b;
        const u32 result=rotl(x*0x9e3779bbu, 5)*5u;
        y^=x;
        a=rotl(x,26)^y^(y<<9);
        b=rotl(y,13);
        return result;
    }
    D int range(unsigned n) { return __umulhi(draw(),n); }
    D int hit(int power) {
        // P(hit) = 9297/10000 for all fighters. Each of the six damage
        // increments independently has 9297 outcomes out of 60000.
        int r=range(60000);
        return r<55782 ? power+r/9297 : 0;
    }
};

D int nth_bit(int mask,int i) {
#ifdef FRONTIER
    while(i-->0) mask &= mask-1;
#else
    if(i>0) mask &= mask-1;
    if(i>1) mask &= mask-1;
    if(i>2) mask &= mask-1;
#endif
    return __ffs(mask)-1;
}

// The policy cache lives for a single PPO iteration. No policy parameters
// live here. Each entry is computed by the same small neural network.
struct alignas(16) Dist { float4 lo,hi; };
struct Batch { float positive,negative; unsigned count; };
struct Moments {
    unsigned steps; float squares;
#ifdef JOINT_POLICY
    unsigned joints;
#endif
};

#if defined(JOINT_POLICY) || defined(BATTLE_TOOLS)
// Encode the pair densely. This leaves 12 signed reward bits even when
// the cache grows beyond 65536 rows. Each entry is also its Batch index.
#define DENSE_RECORDS 1
static_assert(STATES*9 <= (1<<20));
#ifdef JOINT_POLICY
struct JointSample { int root,leaf; float advantage; };
D JointSample *joint_data(Moments *m) {return reinterpret_cast<JointSample*>(m+1);}
#endif
#else
static_assert(STATES<=(1<<STATE_BITS) && STATE_BITS<=16);
#endif
constexpr int REWARD_SHIFT=STATE_BITS+4;
constexpr int STATE_MASK=(1<<STATE_BITS)-1;

struct Agent {
    const Dist *dist;
    const int *greedy;
    int evaluation;
    u32 *path;
    int stride;
    int size=0;
    u32 last=0;
#ifdef CUDA_PROFILE
    ProfileStep *step=nullptr;
#endif // CUDA_PROFILE
#ifdef JOINT_POLICY
    int factors=0;
    // At most one conditional draw per actual decision. Do not advance
    // time, charge a reward or insert a second transition into GAE.
    D void condition(int idx) {
#ifdef LEGIONS_SAGA
        // Write the leaf under its own parent instead of sharing a LIFO
        // stream with variable-length, per-stack route observations.
        if(size && size<=TRAJECTORY) path[(TRAJECTORY+size-1)*stride]=idx;
#else
        path[(TRAJECTORY+factors++)*stride]=idx;
#endif
    }
#endif
    D int act(int s,int mask,Random &r) const {
#ifdef CUDA_PROFILE
        if(step) return step->draw(s,r);
#endif // CUDA_PROFILE
        u32 x=r.draw();
        if(evaluation==1) return greedy[s];
        if(evaluation==2) {
#ifdef FRONTIER
            int choices_here=legal[s];
            return nth_bit(choices_here,__umulhi(x,__popc(choices_here)));
#else
            if(s<NAV) {
#ifdef EXTRA_ACTIONS
                if(s>=GRID) {
                    int choices_mask=64|((s-GRID)&63);
                    int n=__umulhi(x,__popc(choices_mask));
                    while(n-->0) choices_mask &= choices_mask-1;
                    return __ffs(choices_mask)-1;
                }
#endif
                int pos=s%CELLS;
                return (choices[pos]>>(4*__umulhi(x,num_moves[pos])))&15;
            }
            return nth_bit(mask,__umulhi(x,__popc(mask)));
#endif
        }
        float u=float(x>>8)*0x1p-24f;
        float4 a=dist[s].lo;
        int k=(u>=a.x)+(u>=a.y)+(u>=a.z)+(u>=a.w);
#ifndef FRONTIER
        if(s<NAV)
#endif
        {
            float4 b=dist[s].hi;
            k+=(u>=b.x)+(u>=b.y)+(u>=b.z)+(u>=b.w);
        }
        return k;
    }
#if defined(STRATEGY_VIEW) || defined(DENSE_RECORDS)
    D void reward(int amount) {
        int reward=(int(last)>>REWARD_SHIFT)+amount;
        last=(last&((1u<<REWARD_SHIFT)-1u))|(u32(max(-2048,min(2047,reward)))<<REWARD_SHIFT);
    }
#else
    D void reward(int amount) {last+=u32(amount)<<REWARD_SHIFT;}
#endif
    D void append(int s,int action,int reward) {
#ifdef LEGIONS_SAGA
        if(size>=TRAJECTORY) return;
#ifdef SAGA_GROWTH
        path[(2*TRAJECTORY+size)*stride]=0;
#endif // SAGA_GROWTH
#endif
        if(size) path[(size-1)*stride]=last;
#ifdef DENSE_RECORDS
        last=u32(s*9+action)|(u32(reward)<<REWARD_SHIFT);
#else
        last=u32(s)|(u32(action)<<STATE_BITS)|(u32(reward)<<REWARD_SHIFT);
#endif
        size++;
    }
};

struct BasicCounters {
    int moves=0, tactics=0, victories=0, rests=0, nights=0, enemy_actions=0;
    int guards=0, clear=0, lost=0, survivors=0, hp_left=0, init_rounds=0;
};

// Whole warp finishes before reduction. All launches use full warps.
D void sum(u64 *out,int value) {
    #pragma unroll
    for(int d=16;d;d>>=1) value+=__shfl_down_sync(0xffffffffu,value,d);
    if(!(threadIdx.x&31)) atomicAdd(out,u64(value));
}
D void collect_common(u64 *out, const BasicCounters &ep) {
    sum(out,ep.moves);
    sum(out+1,ep.tactics);
    sum(out+2,ep.victories);
    sum(out+3,ep.clear);
    sum(out+4,ep.lost);
    sum(out+5,ep.nights);
    sum(out+6,ep.rests);
    sum(out+7,ep.enemy_actions);
    sum(out+8,ep.guards);
    sum(out+9,ep.survivors);
    sum(out+10,ep.hp_left);
    sum(out+11,ep.init_rounds);
}
