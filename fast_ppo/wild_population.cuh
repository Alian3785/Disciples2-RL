// Same episode numbers per genome, so population comparisons share the same seeds.
D void report(const Episode &ep,const Agent &ag,int *t) {
    t[0]=ep.moves; t[1]=ep.tactics; t[2]=ep.victories; t[3]=ep.clear; t[4]=ep.lost;
    t[5]=ep.nights; t[6]=ep.rests; t[7]=ep.enemy_actions; t[8]=ep.guards;
    t[9]=ep.survivors; t[10]=ep.hp_left; t[11]=ep.init_rounds;
    #pragma unroll 1
    for(int j=0;j<COUNTER_N;++j) t[12+j]=ep.m[j];
    t[12+COUNTER_N]=ep.best_distance;
    t[13+COUNTER_N]=ep.pos;
    t[14+COUNTER_N]=ag.violations;
    t[15+COUNTER_N]=ag.last_foe;
}

#ifdef HOST_GUIDE
API void screen(const int *x,int n,u32 start,u32 seed,int *out,int *debug) {
    for(int i=0;i<n;++i) {
        Random r(i+start,seed);
        Agent ag{};
        ag.greedy=x; ag.evaluation=1; ag.debug=debug;
        Episode ep=play<false>(ag,r);
        report(ep,ag,out+i*(16+COUNTER_N));
    }
}
#else
EXPORT void population(const int *genomes,int *out,int n,u32 start,u32 seed) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    Random r(id%n+start,seed);
    Agent ag{};
    ag.greedy=genomes+(id/n)*WIDTH;
    ag.evaluation=1;
    Episode ep=play<false>(ag,r);
    report(ep,ag,out+id*(16+COUNTER_N));
}
#endif
