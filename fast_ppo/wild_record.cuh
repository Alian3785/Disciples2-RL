// Event log for a single real episode. Compare all counters to the CUDA pass.
#ifdef HOST_GUIDE
API int capture(const int *x,u32 index,u32 seed,int *out,u32 *tokens,u64 *rows
#ifdef WILD_PPO
    ,const ActorRow *policy,int greedy_mode,float *odds,int *policy_rows
#endif
) {
    Random r(index,seed);
    Agent ag{};
    ag.greedy=x;
    ag.evaluation=1;
#ifdef WILD_PPO
    ag.policy=policy;
    ag.evaluation=greedy_mode;
    ag.odds=odds;
    ag.policy_rows=policy_rows;
#endif
    ag.path=tokens;
    ag.stride=1;
    Episode ep=play<true>(ag,r,rows);
    if(ag.size) tokens[ag.size-1]=ag.last;
    report(ep,ag,out);
    return ep.written;
}
#endif
