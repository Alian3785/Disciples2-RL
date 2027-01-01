// Read-only inputs for the S143 specialist. No alternative move executor.
// This header is inserted AFTER the regular agent and BEFORE the simulator.
struct Episode;
struct Party;
struct Combat;

struct WildAgent : Agent {
    const Episode *world=nullptr;
    const Party *party=nullptr, *team=nullptr;
    const Combat *combat=nullptr;
    int actor=0, round=0, site=0, attacker=-1, service=0;
    int moment=0,spell_foe=-1;
    int direction=0, waypoint=0, violations=0, last_foe=-1;
    int traded=0, veteran=0, stop=0, mp=0;
    int *debug=nullptr;
#ifdef WILD_PPO
    const ActorRow *policy=nullptr;
    Token *codes=nullptr;
    float *odds=nullptr;
    int *policy_rows=nullptr;
    __device__ int row(int s,int pref,int count) const;
    __device__ int sample(int s,int mask,int pref,u32 draw);
#endif // WILD_PPO
    __device__ __noinline__ int suggest(int s,int mask);
    __device__ __noinline__ int act(int s,int mask,Random &r);
};

#define Agent WildAgent
