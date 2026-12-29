EXPORT void sample(const Dist *dist,const int *greedy,u64 *out,u32 start,u32 seed,int evaluation) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    Random r(id+start,seed);
    Agent agent{dist,greedy,evaluation,nullptr,0};
    Episode ep=play<false>(agent,r);
    collect(out,ep);
}

D void sumf(float *out,float value) {
    #pragma unroll
    for(int d=16;d;d>>=1) value+=__shfl_down_sync(0xffffffffu,value,d);
    if(!(threadIdx.x&31)) atomicAdd(out,value);
}

// Full on-policy episodes. No neural-network calls are skipped based on
// rewards or prior success. The only reused inference is for identical inputs.
EXPORT void roll(const Dist *dist,const float *values,u32 *path,Batch *stats,Moments *moments,
                 u64 *out,u32 start,u32 seed,float gamma,float gae_lambda) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    Random r(id+start,seed);
    constexpr int stride=32;
    u32 *row=path+(id/stride)*stride*(TRAJECTORY)+id%stride;
    Agent agent{dist,nullptr,0,row,stride};
    Episode ep=play<true>(agent,r);
    float vnext=0,adv=0,squares=0;
    u32 tok=agent.last;
    for (int j=agent.size-1;j>=0;--j) {
        int s=tok&STATE_MASK,a=(tok>>STATE_BITS)&15;
        float reward=float(int(tok)>>REWARD_SHIFT)*(1.f/256.f);
#ifdef QUEST_VIEW
        // Once per episode. Keep these large outcome rewards outside
        // the compact signed twelve-bit immediate reward field.
        if(j==agent.size-1) {
            reward+=8.f*ep.m[M_mizrael_episodes]+64.f*ep.clear
                   +32.f*ep.m[M_mizrael_peak_damage]/unit_hp[U_MIZRAEL];
#ifdef STRATEGY_VIEW
            reward+=1.25f*min(6,ep.m[M_guardian_skips]);
#ifdef SURVIVAL_VIEW
            reward+=2.f*ep.saved_by_dose;
#endif // SURVIVAL_VIEW
#endif // STRATEGY_VIEW
        }
#endif // QUEST_VIEW
        if(j) tok=row[(j-1)*stride];
        float v=values[s];
        adv=reward+gamma*vnext-v+gamma*gae_lambda*adv;
        vnext=v;
        squares+=adv*adv;
        int idx=s*9+a;
        Batch *b=stats+idx;
        atomicAdd(adv>0.f ? &b->positive : &b->negative,adv);
        atomicAdd(&b->count,1u);
    }
    unsigned steps=agent.size;
    #pragma unroll
    for(int d=16;d;d>>=1) steps+=__shfl_down_sync(0xffffffffu,steps,d);
    if(!(threadIdx.x&31)) atomicAdd(&moments->steps,steps);
    sumf(&moments->squares,squares);
    collect(out,ep);
}
