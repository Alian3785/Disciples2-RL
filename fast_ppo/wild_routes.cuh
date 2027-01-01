// The existing MLP supplies the base preference and critic. A zero-initialized
// linear residual scores each legal route from its actual episode context.
// Columns 12..15 of W2 are otherwise unused by the nine-action March heads.
// The residual and the base logits use ONE softmax and ONE clipped PPO ratio.
struct NavTrial {
    u32 options[9],party;
    int index;
    float old_prob,advantage;
};
static_assert(sizeof(NavTrial)==52);
__device__ NavTrial *nav_samples;
__device__ unsigned nav_count;
__device__ const float *nav_weights;
constexpr int NAV_SHOPS=LANDMARK_ID+6144+5*256+64;
constexpr int NAV_QUEST=NAV_SHOPS+64;
#ifdef TOWN_FINISH
__device__ float nav_base[FIELD_ID][9];
#else // TOWN_FINISH
__device__ float nav_base[NAV_QUEST+8][9];
#endif // TOWN_FINISH

#ifdef WILD_DEFENSE
D bool fort_state(int s) {
    return (s>=5120 && s<GOAL_ID) || (s>=LANDMARK_ID+2048 && s<LANDMARK_ID+6144);
}
#endif // WILD_DEFENSE
D bool nav_state(int s) {
#ifdef LEGIONS_SAGA
#ifdef TOWN_FINISH
    return s<4096 || (s>=GOAL_ID && s<LANDMARK_ID) ||
           (s>=LANDMARK_ID+2048 && s<FIELD_ID);
#else // TOWN_FINISH
    return s<4096 || (s>=GOAL_ID && s<LANDMARK_ID) ||
           (s>=LANDMARK_ID+2048 && s<LANDMARK_ID+6144);
#endif // TOWN_FINISH
#elif defined(BROKEN_SEAL)
    return s<4096 || (s>=4352 && s<5120) || (s>=GOAL_ID && s<LANDMARK_ID);
#else
#ifdef WILD_DEFENSE
    if(fort_state(s)) return true;
#endif // WILD_DEFENSE
    return s<4096 || (s>=GOAL_ID && s<LANDMARK_ID) || (s>NAV_SHOPS && s<NAV_QUEST+8);
#endif
}
D int nav_offset(int bank,int row) {
    return bank*1536+1024+row*16+12;
}
D float4 nav_w(int bank,int row) {
    return *reinterpret_cast<const float4*>(nav_weights+nav_offset(bank,row));
}
D float nav_dot(float4 l,float4 r) {return l.x*r.x+l.y*r.y+l.z*r.z+l.w*r.w;}
D float4 nav_mul(float4 l,float4 r) {return make_float4(l.x*r.x,l.y*r.y,l.z*r.z,l.w*r.w);}
D float4 nav_party(u32 v) {
#ifdef LEGIONS_SAGA
    // Current movement, health and own visible coordinates.
    return make_float4(float(v&255)/32.f,float((v>>8)&255)/255.f,
                       2.f*float((v>>16)&255)/float(SALT_SIZE)-1.f,2.f*float(v>>24)/float(SALT_SIZE)-1.f);
#elif defined(BROKEN_SEAL)
    // Own living levels, health, position in the known coordinate system.
    return make_float4(float(v&255)/8.f,float((v>>8)&255)/255.f,
                       float((v>>16)&255)/24.f-1.f,float(v>>24)/24.f-1.f);
#else
    // Living levels by occupied slots, health fraction, current and best
    // remaining distance. No progress, cost or combat bonus is hard-coded.
    return make_float4(float(v&255)/16.f,float((v>>8)&255)/128.f,
                       float((v>>16)&255)/48.f,float(v>>24)/48.f);
#endif
}
D float4 nav_option(u32 v) {
#ifdef LEGIONS_SAGA
    // Signed displacement or per-army movement and health for switching.
    return make_float4((int(v&255)-128)/40.f,(int((v>>8)&255)-128)/40.f,
                       float((v>>16)&255)/15.f,float(v>>24)/32.f);
#elif defined(BROKEN_SEAL)
    return make_float4((int(v&255)-128)/24.f,(int((v>>8)&255)-128)/24.f,
                       float((v>>16)&255)/12.f,float(v>>24)/64.f);
#else
    // Path length, signed progress per step, opponent levels and proximity.
    return make_float4(float(v&255)/48.f,(int((v>>8)&255)-128)/64.f,
                       float((v>>16)&255)/16.f,float(v>>24)/64.f);
#endif
}
D float4 nav_interactions(float4 x,float4 own) {
    return make_float4(x.x*own.y,x.y*own.z,x.z*own.x,x.w*own.y);
}
#ifdef WILD_DEFENSE
#include "wild_defense.cuh"
#endif // WILD_DEFENSE
D int nav_probs(int s,const NavTrial &t,float *probs) {
    int bank=tile_bank[s/64],mask=legal[s],winner=0;
    float4 own=nav_party(t.party),shared=nav_w(bank,18),cross=nav_w(bank,19);
    float peak=-1.e30f,total=0.f;
    #pragma unroll 1
    for(int a=0;a<9;++a) {
        float z=-1.e30f;
        if(mask&(1<<a)) {
#ifdef WILD_DEFENSE
            if(fort_state(s)) z=nav_base[s][a]+fort_logit(bank,t,a);
            else {
#endif // WILD_DEFENSE
            float4 x=nav_option(t.options[a]);
            z=nav_base[s][a]+nav_dot(nav_w(bank,a),own)+nav_dot(nav_w(bank,9+a),x)
                +nav_dot(shared,x)+nav_dot(cross,nav_interactions(x,own));
#ifdef WILD_DEFENSE
            }
#endif // WILD_DEFENSE
            if(z>peak) {peak=z; winner=a;}
        }
        probs[a]=z;
    }
    #pragma unroll
    for(int a=0;a<9;++a) {probs[a]=__expf(probs[a]-peak);total+=probs[a];}
    #pragma unroll
    for(int a=0;a<9;++a) probs[a]/=total;
    return winner;
}

#ifdef LEGIONS_SAGA
#include "saga_nav.cuh"
#elif defined(BROKEN_SEAL)
#include "seal_routes.cuh"
#else
D int nav_direction(const Party &p,int target,int at) {
    int off=target*NCELLS+at;
    // A fallen leader cannot enter a hostile settlement. Do not spend the
    // day repeatedly following an illegal edge on the normal shortest path.
    return !p.alive() && target<NCELLS ? nav_safe_next[off]:salt_next[off];
}
D int nav_distance(const Party &p,int target,int at) {
    return !p.alive() && target<NCELLS ? nav_safe_dist[target*NCELLS+at]:salt_dist(target,at);
}
D int nav_chest(const Episode &ep) {
    #pragma unroll 1
    for(int j=0;j<N_BAGS;++j) {
        int i=nav_nearest_chest[ep.pos*N_BAGS+j];
        if(!ep.bag_open(i) && salt_chest[i]!=ep.pos && salt_dist(salt_chest[i],ep.pos)<255)
            return salt_chest[i];
    }
    return -1;
}
D int nav_dest(int action,int option,const Episode &ep) {
    if(action==TOWN) return option==SHORNHELM?EMPIRE_GATE:city_gate[option];
    if(action==RETURN) return option==N_TOWNS?HOME:city_gate[option];
    if(action==TRADE) return NCELLS+SALT_RUINS+option;
    return option?ep.location(option==1?ALLEMON:GUMTIK):city_gate[SHORNHELM];
}
D int nav_near(int action,int options,const Party &p,const Episode &ep) {
    int chosen=-1,best=255;
    #pragma unroll 1
    for(int bits=options;bits;bits&=bits-1) {
        int v=nav_dest(action,first(bits),ep);
        int d=nav_distance(p,v,ep.pos);
        if(d<best) {best=d;chosen=v;}
    }
    return chosen;
}
// Look ahead along the actual path. The observation only uses living stacks
// in the current snapshot, never a future event or a simulated combat result.
__device__ __noinline__ u32 nav_preview(const Party &p,const Episode &ep,int target,int manual) {
    constexpr u32 none=128u<<8;
    if(target<0) return none;
    int at=ep.pos,objective=city_gate[SHORNHELM],current=ep.distance();
    int distance=manual>=0?1:nav_distance(p,target,at);
    int end=target<NCELLS?salt_dist(objective,target):salt_dist(target,objective);
    int gain=max(-127,min(127,(current-end)*96/max(distance,1)));
    int g=-1,near=0;
    #pragma unroll 1
    for(int k=0;k<min(distance,6);++k) {
        int d=manual>=0?manual:nav_direction(p,target,at);
        if(d>=8)break;
        at+=delta[d];
        #pragma unroll 1
        for(int j=0;j<10;j++) {
            int id=nav_guards[10*at+j]-1;
            if(id<0) break;
            if(ep.stationary.has(id)) {g=id;break;}
        }
        #pragma unroll 1
        for(u64 bits=ep.moving;bits;bits&=bits-1) {
            int m=__ffsll(bits)-1,place=ep.mobile[m],id=salt_mover[m];
            if(place==at || (g<0 && !salt_fort[at] && !salt_kin[id] && !salt_fort[place] && salt_beside(at,place))) {
                g=id;break;
            }
        }
        if(g>=0) {near=7-k;break;}
    }
    if(g<0 && target<NCELLS) g=salt_static_at(ep,target);
    if(g<0 && target>=NCELLS && target<NCELLS+SALT_RUINS) {
        int id=RUIN_FIRST+target-NCELLS;
        if(ep.remaining.has(id))g=id;
    }
    int power=g<0?0:nav_levels[g];
    return u32(distance)|(u32(128+gain)<<8)|(u32(power)<<16)|(u32(near*24)<<24);
}

// A category with several destinations describes its nearest candidate.
// The existing submenu then sees every legal destination separately.
__device__ __noinline__ void nav_describe(NavTrial &t,const Party &p,const Episode &ep,
                                          int s,int nearest,int mission) {
    int levels=0,hp=0,maximum=0;
    #pragma unroll
    for(int i=0;i<6;i++) if(p.id(i)) {
        if(p.life(i)) levels+=unit_level[p.id(i)]*unit_size[p.id(i)];
        hp+=p.life(i);maximum+=p.maximum(i);
    }
    t.party=u32(min(255,levels))|(u32(min(255,255*hp/max(1,maximum)))<<8)|
            (u32(ep.distance())<<16)|(u32(ep.best_distance)<<24);
    int mask=legal[s];
    #pragma unroll 1
    for(int a=0;a<9;++a) {
        t.options[a]=128u<<8;
        if(!(mask&(1<<a)))continue;
        int target=-1,manual=-1;
        if(s<3328) {
            if(a==8)continue;
            int ruin=salt_entrance[8*ep.pos+a]-1;
            if(ruin>=0)target=NCELLS+ruin;
            else {manual=a;target=ep.pos+delta[a];}
        } else if(s<3584) {
            if(a)target=nav_dest(TOWN,a-1,ep);
        } else if(s<4096) target=nav_dest(RETURN,a,ep);
        else if(s>=NAV_SHOPS) {
            if(a) target=nav_dest(s>=NAV_QUEST?QUEST:TRADE,a-1,ep);
        } else {
            if(a==QUEST) target=nav_near(QUEST,mission,p,ep);
            if(a==ARMY) target=nearest;
            if(a==CHEST) target=nav_chest(ep);
            if(a==TOWN) target=nav_near(TOWN,wild_towns(ep),p,ep);
            if(a==RETURN) {
                int options=ep.captured|bit(N_TOWNS),site=ep.settlement_at(ep.pos);
                if(site>=0)options&=~bit(site);
                target=nav_near(RETURN,options,p,ep);
            }
            if(a==TRADE) {
                int shops=(1<<SALT_SHOPS)-1;
                if(salt_shop[ep.pos]) shops&=~bit(salt_shop[ep.pos]-1);
                target=nav_near(TRADE,shops,p,ep);
            }
            if(a==RUIN) target=wild_target(RUIN,ep);
        }
        t.options[a]=nav_preview(p,ep,target,manual);
    }
}
#endif
template<bool learn>
__device__ __noinline__ int nav_choose(Agent &agent,Random &r,Episode &ep,const Party &p,
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
                                      int s,int cost,const int *targets) {
#else
                                      int s,int cost,int nearest=-1,int mission=0) {
#endif
    // Fixed fixture policies have no network. Ordinary rollouts, controls
    // and recorded replays all go through the same contextual softmax.
#ifdef WILD_GUIDE
    ++ep.m[M_nav_choices];
    return choice<learn>(agent,r,ep,s,cost);
#endif // WILD_GUIDE
    if(!nav_weights || agent.evaluation==2) return choice<learn>(agent,r,ep,s,cost);
    NavTrial t;
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
    nav_describe(t,p,ep,s,targets);
#else
    nav_describe(t,p,ep,s,nearest,mission);
#endif
#ifdef WILD_DEFENSE
    ++ep.m[M_nav_choices];
    return context_draw<learn>(agent,r,ep,s,cost,t);
}
template<bool learn>
D int context_draw(Agent &agent,Random &r,Episode &ep,int s,int cost,NavTrial &t) {
#endif // WILD_DEFENSE
    float probs[9];
    int a=nav_probs(s,t,probs);
    float u=float(r.draw()>>8)*0x1p-24f;
    if(agent.evaluation!=1) {
        float cumulative=0.f;
        #pragma unroll
        for(int i=0;i<9;++i) {
            cumulative+=probs[i];
            if((legal[s]&(1<<i)) && (u<cumulative || !(legal[s]>>(i+1)))) {a=i;break;}
        }
    }
#ifdef WILD_DEFENSE
#else // WILD_DEFENSE
    ++ep.m[M_nav_choices];
#endif // WILD_DEFENSE
#ifdef LEGIONS_SAGA
    if(!(legal[s]&bit(a))) ++ep.m[M_illegal];
    if(ep.trace && ep.written<MARCH_TRACE_LIMIT) {
        ep.record_choice(s,a);
        u64 *x=ep.trace+TRACE_WORDS*(ep.written-1);
        x[63]=t.party;
        for(int j=0;j<9;j++) x[64+j]=__float_as_uint(probs[j])|(u64(t.options[j])<<32);
        x[73]=1;
    }
#elif defined(RECORD_MARCH)
    if(ep.trace && ep.written<MARCH_TRACE_LIMIT) {
        u64 *x=ep.trace+TRACE_WORDS*ep.written++;
        x[0]=24|(u64(ep.nights+1)<<8)|(u64(ep.pos)<<20)|(u64(ep.moves+ep.tactics+1)<<33);
        x[5]=s|(u64(a)<<32);
#ifdef BROKEN_SEAL
        ep.record_sight(x);
        x[63]=u32(targets[a]);
        x[64]=ep.bar_at|(u64(ep.bar_hp)<<12);
        x[65]=u32(ep.location(SEAL_GYMNER));
#endif
#ifdef WILD_DEFENSE
        x[23]=fort_state(s)?2:1;x[24]=t.party;
#else // WILD_DEFENSE
        x[23]=1;x[24]=t.party;
#endif // WILD_DEFENSE
        for(int j=0;j<9;++j) {x[7+j]=__float_as_uint(probs[j]);x[25+j]=t.options[j];}
    }
#endif
#if !defined(RECORD_MARCH) || defined(LEGIONS_SAGA)
    if(learn) {
        unsigned idx=atomicAdd(&nav_count,1u);
        t.index=9*s+a;t.old_prob=probs[a];t.advantage=0.f;
        nav_samples[idx]=t;
#ifdef LEGIONS_SAGA
        agent.append(s,a,cost);
#endif
        agent.condition(idx);
    }
#endif
#ifndef LEGIONS_SAGA
    if(learn) agent.append(s,a,cost);
#endif
    ++ep.moves;
    return a;
}
