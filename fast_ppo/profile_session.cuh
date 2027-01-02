// The per-environment interpreter snapshots the unmodified game at order
// boundaries. Between boundaries use a short journal (e.g. one fight). The
// native code runs to its next policy call with the original RNG sequence.
// Replay has no learning side effects. These bytes belong to one XLA array.
struct ReferenceScore {
    int pos,previous,steps,last_action,last_mp;
    int peak_load,hero_level,defeated,engaged,won,battles,personal;
    int sales,swaps,healed,revived,spells,learned,equips,uses,rest;
    int city_seen,city_count,city_peak,permanent,hp_loss,deaths;
    int pickups,drinks,temporary,hired,visits_total,last_turns;
    int prev_hp,prev_alive,tracked,key,peak_day,loot;
    bool pending,ended;
    float total,event;
    u32 paid[(CAMPS+31)/32];
};

struct Session {
    Episode saved;
#ifndef LEGIONS_SAGA
    Party field;
#endif
    u32 rng_a,rng_b,episode;
    int movement,next,used,options;
    bool valid,morning;
    // One encoded command per strategic or tactical choice, plus any
    // conditional choice within the same native decision.
    unsigned short journal[2*TRAJECTORY+8];
    unsigned short action[ACTIONS],command[ACTIONS];
    ReferenceScore score;
    unsigned char visits[NCELLS];
    u64 chart[2*SALT_SIZE];
    int last_day,last_pos,last_sight,last_towns;
    Territory surface;
};
static_assert(sizeof(Session)%4==0);
extern "C" __device__ unsigned profile_bytes=sizeof(Session);

__device__ bool ProfileStep::resume() const {return state->valid;}
__device__ bool ProfileStep::live() const {return !initial && cursor==state->used;}

__device__ void ProfileStep::restore(Episode &ep,Random &r,Party *p,int *movement,
                                     int *contact,bool *morning) {
    auto &f=*state;
    ep=f.saved;r.a=f.rng_a;r.b=f.rng_b;
#ifdef LEGIONS_SAGA
    resuming_day=true;
    prior=f.next;
    party=&ep.heroes[ep.selected];mp=&ep.mp[ep.selected];
#else
    *p=f.field;*movement=f.movement;*contact=f.next;*morning=f.morning;
#endif
}

__device__ __noinline__ void ProfileStep::checkpoint(Episode &ep,Random &r,Party &p,
                                                     int &movement,int next,bool morning) {
    auto &f=*state;
    party=&p;mp=&movement;planned=-1;merge_travel=false;
    if(cursor!=f.used || (f.valid && !cursor)) return;
    f.saved=ep;
#ifndef LEGIONS_SAGA
    f.field=p;
#endif
    f.next=next;f.morning=morning;f.movement=movement;
    f.rng_a=r.a;f.rng_b=r.b;
    f.used=cursor=0;f.valid=true;
}

__device__ int ProfileStep::replay(Random &r) {
    r.draw();  // native Agent::act consumes one draw even for a forced choice
    return state->journal[cursor++];
}

__device__ void profile_error(float *metrics,int code) {
    metrics[PM_ERROR]=float(code);
    asm volatile("exit;" ::: "memory");
}

__device__ void ProfileStep::offer(int action,int command) {
    if(action<0 || action>=ACTIONS || mask[action] || command<0 || command>65535)
        profile_error(metrics,1);
    int i=state->options++;
    state->action[i]=action;
    state->command[i]=command;
    mask[action]=1;
}
