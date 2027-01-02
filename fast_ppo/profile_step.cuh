// Compiled only by jax_profile.py. The continuation lives in an XLA array,
// never a device global. No native trajectory/reward token enters the learner.
#define CUDA_PROFILE 1
struct Session;
struct Random;
struct Episode;
struct Party;
struct Combat;
struct Turns;
struct Services;

enum ProfileChoice { NORMAL_MENU, TRAVEL_ONE, TACTIC, ABILITY, CAST_SPELL, LEARN_SPELL,
                     SERVICE, HOUSE, CITY_UPGRADE, GARRISON, ITEM_TARGET, MARKET, EQUIPMENT };

struct ProfileStep {
    Session *state;
    float *obs, *metrics, *terminal;
    unsigned char *mask;
    Episode *world=nullptr;
    Party *party=nullptr, *fighters=nullptr;
    Combat *combat=nullptr;
    Turns *order=nullptr;
    int *mp=nullptr;
    int cursor=0, actor=-1, round=0, prior=-1;
    int entry[6], xp_before=0;
    int building=0,planned=-1;
    bool merge_travel=false;
    bool resuming_day=false;
    bool initial=true;
    __device__ bool live() const;
    __device__ int replay(Random &r);
    __device__ void offer(int action,int command);
    __device__ void yield(int s,int kind);
    __device__ bool services(Random &r,Party &p,const Services &menu);
    __device__ int construction(Random &r,const Party &p);
    __device__ int garrison(Random &r,int hires,int treats,int store,int take,int shift);
    __device__ int item(Random &r,const Party &p,unsigned choices,int dead,int injured);
    __device__ int travel_options(const Party &p,int &direction,int &entrance);
    __device__ void encounter(const Combat &battle);
    __device__ void resolve(int result,const Combat &battle,const Party &p);
    __device__ int draw(int s, Random &r, int kind=NORMAL_MENU, unsigned legal_bits=0);
    __device__ bool resume() const;
    __device__ void restore(Episode &ep, Random &r, Party *p=nullptr, int *movement=nullptr,
                            int *contact=nullptr, bool *morning=nullptr);
    __device__ void checkpoint(Episode &ep, Random &r, Party &p, int &movement,
                               int next=-1, bool morning=false);
    __device__ void finish(Episode &ep, Party &p);
};
