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
            sum_w+=w[a];
            neg_entropy+=p[a]*__logf(fmaxf(p[a],1.e-20f));
        }
        float *g=dy;
#ifdef BINARY_VIEW
        // A fork can occur only once in several thousand decisions. Preserve
        // exploration in both directions while the rest of the policy learns.
#ifdef TEMPO_VIEW
        if(s>=BRANCH_ID && s<BRANCH_ID+18) ent*=branch_entropy[0];
#else // TEMPO_VIEW
        if(s>=BRANCH_ID) ent*=branch_entropy[0];
#endif // TEMPO_VIEW
#endif // BINARY_VIEW
        #pragma unroll
        for(int k=0;k<OUTPUTS;k++) g[k]=0.f;
        #pragma unroll
        for(int a=0;a<9;a++) {
            if (base+a<OUTPUTS) {
                float entropy_grad=ent*num*p[a]*(__logf(fmaxf(p[a],1.e-20f))-neg_entropy);
                g[base+a]=(sum_w*p[a]-w[a]+entropy_grad)*inv;
            }
        }
        // Every critic target equals old value + unnormalized GAE.
        g[value]=vf*((estimate-v[s])*num-sum_adv)*inv;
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
