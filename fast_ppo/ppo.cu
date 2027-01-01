// Clipped PPO with a shared MLP, separate output channels for both game phases.
// There are no learned state-specific parameters. The per-observation buffer
// holds only rollout totals. They are cleared each iteration.
#ifndef HIDDEN
#define HIDDEN 32
#endif
#define OUTPUTS 16
constexpr int WEIGHTS=(32+OUTPUTS)*HIDDEN;

D int mask_for(int s) {
#ifdef FRONTIER
    return legal[s];
#else
#ifdef EXTRA_ACTIONS
    if(s>=GRID && s<NAV) return 64|((s-GRID)&63);
#endif
    return s<NAV ? int(valid[s%CELLS]) : legal_fight(s);
#endif
}

template<bool gradient>
D void distribution(int s, const float *raw,float *old,float *v,Dist *dist,int *greedy,
                    const Batch *stats,const Moments *moments,float *dy,float clip,float ent,float vf) {
    const int mask=mask_for(s);
#ifdef FRONTIER
    // The tactical bank has its own parameters, including all six target logits.
    const int base=0;
    const int value=9;
#else
    const int base=s<NAV ? 0 : 10;
    const int value=s<NAV ? 9 : 14;
#endif
    const float *z=raw;
    const float estimate=z[value];
    float p[9],peak=-1e30f;
    int winner=0;
    #pragma unroll
    for(int a=0;a<9;++a) {
        float t=(base+a<OUTPUTS && (mask&(1<<a))) ? z[base+a] : -1e30f;
        p[a]=t;
        if(t>peak) {peak=t;winner=a;}
    }
    float total=0.f;
    #pragma unroll
    for(int a=0;a<9;++a) {
        p[a]=__expf(p[a]-peak);
        total+=p[a];
    }
    float norm=1.f/total;
    if (!gradient) {
        greedy[s]=winner;
        v[s]=estimate;
        float sums[8],cumulative=0.f;
        #pragma unroll
        for(int a=0;a<9;++a) {
            old[s*9+a]=p[a]*norm;
            cumulative+=p[a];
            if (a<8) sums[a]=(mask>>(a+1)) ? fminf(1.f,cumulative*norm) : 1.f;
        }
        dist[s].lo=make_float4(sums[0],sums[1],sums[2],sums[3]);
        dist[s].hi=make_float4(sums[4],sums[5],sums[6],sums[7]);
    } else {
        const float n=float(moments->steps), inv=1.f/n;
        const float adv_scale=rsqrtf(moments->squares*inv+1.e-8f);
        float w[9],sum_w=0.f,num=0.f,sum_adv=0.f,neg_entropy=0.f;
        // For each fixed (observation, action) the importance ratio is
        // identical in the batch. Clipping is piecewise linear in A with
        // different branches for A>0 and A<0. Keep both sums separately.
        #pragma unroll
        for (int a=0;a<9;a++) {
            Batch b=stats[s*9+a];
            float pos=b.positive,neg=b.negative,count=b.count;
            num+=count;
            sum_adv+=pos+neg;
            p[a]*=norm;
            float ratio=p[a]/fmaxf(old[s*9+a],1.e-20f);
            w[a]=ratio*adv_scale*((ratio<=1.f+clip?pos:0.f)+(ratio>=1.f-clip?neg:0.f));
#ifdef JOINT_POLICY
            // Joint samples have already been clipped using both factors.
            if(s>=JOINT_ROOT) {
                sum_adv-=pos;
                w[a]=pos*adv_scale;
            }
#endif
            sum_w+=w[a];
            neg_entropy+=p[a]*__logf(fmaxf(p[a],1.e-20f));
        }
        float *g=dy;
#ifdef WILD_ROUTES
        if(nav_state(s)) {
            // Per-sample action probabilities differ even for the same base
            // MLP row. nav_loss has already computed the logit derivatives.
            float count=0.f,target=0.f;
            for(int j=0;j<9;++j) {
                Batch b=stats[9*s+j];
                count+=b.count;target+=b.negative;
                g[j]=b.positive*inv;
            }
            g[value]=vf*((estimate-v[s])*count-target)*inv;
            for(int j=10;j<16;++j)g[j]=0.f;
            return;
        }
#endif // WILD_ROUTES
#ifdef WILD_MOUNTAINS
        // The first enlistment and the construction of each upgrade line
        // occur very infrequently compared with movement and combat.
        if(s>=HIRE_ID && s<HIRE_ID+64*12) ent*=6.f;
        if(s>=BUILD_ID && s<COPY_ID) ent*=3.f;
#endif
#ifdef BINARY_VIEW
        // A fork can occur only once in several thousand decisions. Preserve
        // exploration in both directions while the rest of the policy learns.
#ifdef TEMPO_VIEW
        if(s>=BRANCH_ID && s<BRANCH_ID+18) ent*=branch_entropy[0];
#else // TEMPO_VIEW
#ifdef STUDY_VIEW
        if(s>=BRANCH_ID && s<BRANCH_ID+18) ent*=branch_entropy[0];
#ifdef MIXED_VIEW
        // Hiring and support assignments are rare, often irreversible
        // choices. Keep alternatives in the on-policy batches for longer.
#ifdef HEALER_PAIR_VIEW
        if(s>=HIRE_ID && s<HIRE_ID+64*12) ent*=ppo_hire_entropy[0];
#ifdef HEALER_SUPPLY_VIEW
        if(s>=FIELD_ID+256*30 && s<SLOT_ID) ent*=ppo_potion_entropy[0];
#ifdef HEALER_GROWTH_VIEW
        if(s>=GOAL_ID+512*8 && s<LANDMARK_ID) ent*=ppo_route_entropy[0];
#ifdef HEALER_PACE_VIEW
        // The last two goal contexts already get a factor of six below.
        if(s>=GOAL_ID+512*6 && s<GOAL_ID+512*8) ent*=ppo_patrol_entropy[0]*(1.f/6.f);
#endif // HEALER_PACE_VIEW
#endif // HEALER_GROWTH_VIEW
#endif // HEALER_SUPPLY_VIEW
#else // HEALER_PAIR_VIEW
#ifdef ENDURANCE_VIEW
#ifdef FORMATION_VIEW
        if(s>=HIRE_ID && s<HIRE_ID+64*12) ent*=ppo_hire_entropy[0];
#else // FORMATION_VIEW
        if(s>=HIRE_ID && s<HIRE_ID+64*12) ent*=48.f;
#endif // FORMATION_VIEW
#else // ENDURANCE_VIEW
        if(s>=HIRE_ID && s<HIRE_ID+64*12) ent*=24.f;
#endif // ENDURANCE_VIEW
#endif // HEALER_PAIR_VIEW
        if(s>=BRANCH_ID+24 && s<BRANCH_ID+32) ent*=8.f;
#endif // MIXED_VIEW
        // The last two patrol phases and the trainer are rare. Keep trying
        // alternative destinations even after mastering nearby encounters.
#ifdef SECTOR_VIEW
#ifdef ATTRITION_VIEW
        if(s>=FIELD_ID+256*30 && s<SLOT_ID) ent*=ppo_potion_entropy[0];
#ifdef ATTRITION_XP_VIEW
        if(s>=FIELD_ID+256*6 && s<FIELD_ID+256*11) ent*=ppo_enlist_entropy[0];
#endif // ATTRITION_XP_VIEW
#endif // ATTRITION_VIEW
        if(s>=GOAL_ID && s<LANDMARK_ID) ent*=ppo_patrol_entropy[0];
        if((s>=LANDMARK_ID+8*512 && s<FIELD_ID) || (s>=TRAINER_ID && s<BUILD_ID))
#else // SECTOR_VIEW
        if((s>=GOAL_ID+6*512 && s<GOAL_ID+8*512) ||
           (s>=LANDMARK_ID+8*512 && s<FIELD_ID) || (s>=TRAINER_ID && s<BUILD_ID))
#endif // SECTOR_VIEW
            ent*=6.f;
#else // STUDY_VIEW
        if(s>=BRANCH_ID && s<BRANCH_ID+64) ent*=branch_entropy[0];
#endif // STUDY_VIEW
#endif // TEMPO_VIEW
#endif // BINARY_VIEW
#ifdef ASSAULT_VIEW
        // Preserve exploration of irreversible decisions, independent of
        // unit identity and without giving any action a preferred logit.
        if(s>=HIRE_ID && s<HIRE_ID+64*12) ent*=32.f;
        if(s>=FIELD_ID+256*30 && s<SLOT_ID) ent*=8.f;
        if(s>=GOAL_ID+512*6 && s<LANDMARK_ID) ent*=4.f;
#endif // ASSAULT_VIEW
        #pragma unroll
        for(int k=0;k<OUTPUTS;k++) g[k]=0.f;
        #pragma unroll
        for(int a=0;a<9;a++) {
            if (base+a<OUTPUTS) {
                float entropy_grad=ent*num*p[a]*(__logf(fmaxf(p[a],1.e-20f))-neg_entropy);
#ifdef HIRE_KL
                // KL(uniform over the legal offers || policy). Its logit
                // gradient stays nonzero even for a nearly forgotten offer.
                if(s>=HIRE_ID && s<HIRE_ID+64*12 && (mask&(1<<a)))
                    entropy_grad+=ppo_hire_kl[0]*ent*num*(p[a]-1.f/__popc(mask));
#endif // HIRE_KL
                g[base+a]=(sum_w*p[a]-w[a]+entropy_grad)*inv;
            }
        }
        // Every critic target equals old value + unnormalized GAE.
        g[value]=vf*((estimate-v[s])*num-sum_adv)*inv;
#ifdef WORLD_MAGIC
        if(s>=CAST_LEAVES && s<SKILL_ROOT) g[value]=0.f;
#endif
#ifdef JOINT_POLICY
        if(s>=SKILL_LEAVES) g[value]=0.f;
#endif
    }
}

// One block per network. Gradient norm clipping within each bank and
// bias-corrected Adam. Adam's moments are persistent across PPO iterations.
EXPORT void adam(float *w,float *grad,float *m,float *v,float lr,int step,float max_norm) {
    int start=blockIdx.x*WEIGHTS;
    w+=start;grad+=start;m+=start;v+=start;
    __shared__ float buf[32];
    int i=threadIdx.x;
    float total=0.f;
    for(int j=i;j<WEIGHTS;j+=blockDim.x) total+=grad[j]*grad[j];
    #pragma unroll
    for(int d=16;d;d>>=1) total+=__shfl_xor_sync(0xffffffffu,total,d);
    if(!(i&31)) buf[i/32]=total;
    __syncthreads();
    float ss=(i&31)<blockDim.x/32 ? buf[i&31] : 0;
    #pragma unroll
    for(int d=16;d;d>>=1) ss+=__shfl_xor_sync(0xffffffffu,ss,d);
    float scale=fminf(1.f,max_norm*rsqrtf(ss+1.e-12f));
    float lrate=lr/(1.f-powf(0.9f,float(step)));
    float varscale=1.f/(1.f-powf(0.999f,float(step)));
    for(int j=i;j<WEIGHTS;j+=blockDim.x) {
        float g=scale*grad[j];
        grad[j]=0.f;
        float a=m[j]=(0.9f*m[j]+0.1f*g);
        float b=v[j]=(0.999f*v[j]+0.001f*g*g);
        w[j]-=lrate*a/(sqrtf(b*varscale)+1.e-5f);
    }
}
