__device__ __noinline__ void ProfileStep::yield(int s,int kind) {
    if(!state->options) profile_error(metrics,6);
    progress(*this,*world,*party,false);
    observe(*this,obs,s,kind);
    metrics[PM_KIND]=kind;
    metrics[PM_JOURNAL]=state->used;
    // The CUDA simulator has no inter-thread dependencies in this build.
    // Yield even in a nested menu. Remaining lanes run to their own yield.
    asm volatile("exit;" ::: "memory");
}

__device__ __noinline__ void ProfileStep::finish(Episode &ep,Party &p) {
    if(cursor!=state->used || initial) profile_error(metrics,7);
    auto &s=state->score;
    progress(*this,ep,p,true);
    if(s.steps!=ep.moves+ep.tactics) profile_error(metrics,11);
    bool limit=!ep.clear && !ep.lost;
    if(limit) {
        observe(*this,terminal,-1,-1);
        for(int i=0;i<NCELLS;i++) map_cell(terminal,*state,i);
    }
    metrics[PM_DONE]=1;metrics[PM_WIN]=ep.clear;metrics[PM_LOST]=ep.lost;
    metrics[PM_RETURN]=s.total;metrics[PM_LENGTH]=s.steps;
    metrics[PM_VICTORIES]=ep.victories;
    metrics[PM_PERSONAL]=s.personal;metrics[PM_SQUADS]=s.won;
    metrics[PM_TOWNS]=s.city_peak;metrics[PM_LEVEL]=p.level();
    // Salt ends after night DAYS. No order was issued on day DAYS+1.
    metrics[PM_DAYS]=min(DAYS,ep.nights+1);metrics[PM_HIRES]=ep.m[M_hires];
    metrics[PM_KILL]=s.tracked;metrics[PM_KEY]=s.key;
    metrics[PM_FRESH]=s.visits_total;metrics[PM_BAGS]=s.loot;
    metrics[PM_WALKS]=ep.m[M_walks];metrics[PM_SPELLS]=s.spells;
    metrics[PM_ENGAGED]=s.engaged;metrics[PM_PARTY]=__popc(p.occupied());
    metrics[PM_SKILL]=p.leadership();
#ifdef LEGIONS_SAGA
    metrics[PM_GUARD]=ep.m[M_guard_wins];
    if(ep.m[M_illegal]) profile_error(metrics,8);
#else
    metrics[PM_GUARD]=ep.m[M_garrison_wins];
#endif
}

__device__ __noinline__ void reset_session(Session &f,unsigned episode) {
    f.score=ReferenceScore{};
    f.episode=episode;f.used=0;f.valid=false;
    f.last_day=f.last_pos=f.last_towns=f.last_sight=-1;
    #pragma unroll 1
    for(int i=0;i<NCELLS;i++) f.visits[i]=0;
    f.visits[HOME]=1;
    #pragma unroll 1
    for(int i=0;i<2*SALT_SIZE;i++) f.chart[i]=0;
}

EXPORT void profile_advance(int count,Session *frames,const int *action,float *obs,
                            unsigned char *mask,float *metrics,float *terminal) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count) return;
    auto &f=frames[i];
    int a=action[i];
    float *row=metrics+i*PM_COUNT;
    if(a==-1) reset_session(f,i);
    else {
        int j=0;
        while(j<f.options && f.action[j]!=a) j++;
        if(j>=f.options || f.used>=2*TRAJECTORY+8) profile_error(row,9);
        f.score.last_action=a;
        f.journal[f.used++]=f.command[j];
    }
    // A terminal transition retains its own reward and metrics while the
    // observation and mask are from a fresh episode. The final observation
    // is exported separately for a time-limit bootstrap.
    for(int pass=0;pass<2;pass++) {
        f.options=0;
        ProfileStep step{&f,obs+i*OBS,row,terminal+i*OBS,mask+i*ACTIONS};
        step.initial=a==-1 || pass!=0;
        Random r(f.episode,PROFILE_SEED);
        Agent agent{nullptr,nullptr,0,nullptr,0};
        agent.step=&step;
#ifdef LEGIONS_SAGA
        Episode ep;
        sg_play<false>(ep,agent,r);
#else
        play<false>(agent,r);
#endif
        reset_session(f,f.episode+count);
    }
    profile_error(row,10);
}
