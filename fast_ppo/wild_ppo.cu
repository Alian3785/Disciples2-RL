// On-policy PPO for complete S143 campaigns. Every accepted menu choice is a
// transition. A conditional spell or promotion is part of the same transition.
struct Derivatives {float actor[9],value,count;};
struct Monitor {
    float kl,clipped,entropy,loss,adv2,count,joints,off_prior;
};

EXPORT void distribution(const Estimate *weights,ActorRow *policy) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=ROWS) return;
    const Estimate &theta=weights[k];
    int n=k%9+1,m=0;
    for(int j=1;j<n;j++) if(theta.logits[j]>theta.logits[m]) m=j;
    float p[9],sum=0;
    // Keep positive support after conversion to a single precision CDF.
    for(int j=0;j<n;j++) {
        p[j]=__expf(fmaxf(-13.f,theta.logits[j]-theta.logits[m]));
        sum+=p[j];
    }
    float c=0;
    ActorRow &a=policy[k];
    #pragma unroll
    for(int j=0;j<9;j++) {
        c+=j<n?p[j]:0.f;
        a.cdf[j]=j+1<n?c/sum:1.f;
    }
    a.mode=m;
}

D float immediate(const Episode &ep,int t,u32 token,int n,float dense) {
    float r=float(int(token)>>REWARD_SHIFT)/256.f;
    for(int i=0;i<5;i++) if(t==ep.growth_step[i]) r+=9.f+7.f*i;
    for(int i=0;i<WILD_MARKS;i++) if(t==ep.approach_step[i]) r+=float(wild_bonus[i]);
    if(t==ep.first_city_step) r+=16;
    if(t==ep.shorn_step) r+=120;
    if(t==ep.allemon_step || t==ep.gumtik_step) r+=65;
    // Anchor the return to scenario completion. The native shaping including
    // the neutral inactivity penalty is deliberately small relative to a win.
    return dense*r+(t==n?float(ep.clear)-.5f:0.f);
}

EXPORT void guided_games(const int *x,const ActorRow *policy,const Estimate *theta,
                         u32 *path,Token *codes,float *advantages,int *out,
                         int *lengths,u32 start,u32 seed,int mode,float gamma,float gae,float dense) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    int base=(id/32)*TRAJECTORY*32+id%32;
    Random r(id+start,seed);
    Agent ag{};
    ag.greedy=x;
    ag.policy=policy;
    ag.evaluation=mode==1;
    ag.stride=32;
    ag.path=path+(id/32)*TRAJECTORY*64+id%32;
    ag.codes=mode<0?codes+base:nullptr;
    Episode ep=play<true>(ag,r);
    report(ep,ag,out+id*(16+COUNTER_N));
    int n=ag.size;
    lengths[id]=n;
    if(mode>=0) return;
    float vnext=0,adv=0;
    #pragma unroll 1
    for(int j=n-1;j>=0;--j) {
        u32 tok=j==n-1?ag.last:ag.path[j*32];
        int i=base+j*32;
        float value=theta[codes[i].main/9].value;
        float delta=immediate(ep,j+1,tok,n,dense)+gamma*vnext-value;
        adv=delta+gamma*gae*adv;
        advantages[i]=adv;
        vnext=value;
    }
}

D float probability(const ActorRow *a,int i) {
    int j=i%9;
    const ActorRow &r=a[i/9];
    return r.cdf[j]-(j?r.cdf[j-1]:0.f);
}

D void accumulate(Derivatives *log,int idx,float weight) {
    atomicAdd(&log[idx/9].actor[idx%9],weight);
}

D float warp_sum(float v) {
    #pragma unroll
    for(int j=16;j;j/=2) v+=__shfl_down_sync(0xffffffffu,v,j);
    return v;
}

EXPORT void gradient(const Token *codes,const int *lengths,const float *advantages,
                     const ActorRow *old,const ActorRow *now,const Estimate *before,const Estimate *current,
                     Derivatives *grad,Monitor *meter,float clip,int offset,int horizon) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int j=tid/32%horizon,env=tid/(32*horizon)*32+tid%32+offset;
    int i=(env/32)*TRAJECTORY*32+(env%32)+j*32;
    float loss=0,kl=0,clipped=0,square=0,valid=0,joint=0,off=0;
    if(j<lengths[env]) {
        Token t=codes[i];
        int row=t.main/9;
        float ratio=probability(now,t.main)/probability(old,t.main);
        if(t.leaf) {
            joint=1;
            ratio*=probability(now,t.leaf-1)/probability(old,t.leaf-1);
        }
        float adv=advantages[i];
        float residual=adv+before[row].value-current[row].value;
        atomicAdd(&grad[row].value,residual);
        atomicAdd(&grad[row].count,1.f);
        // d min(r*A, clip(r)*A)/d log(pi) including both conditional factors.
        if(!((adv>0 && ratio>1.f+clip) || (adv<0 && ratio<1.f-clip))) {
            accumulate(grad,t.main,adv*ratio);
            if(t.leaf) accumulate(grad,t.leaf-1,adv*ratio);
        }
        if(t.leaf) atomicAdd(&grad[(t.leaf-1)/9].count,1.f);
        loss=residual*residual;
        kl=ratio-1.f-logf(ratio);
        clipped=fabsf(ratio-1.f)>clip;
        valid=1;
        square=adv*adv;
        off=t.main%9!=0 || (t.leaf && (t.leaf-1)%9!=0);
    }
    loss=warp_sum(loss);kl=warp_sum(kl);clipped=warp_sum(clipped);valid=warp_sum(valid);
    square=warp_sum(square);joint=warp_sum(joint);off=warp_sum(off);
    if(!(tid%32) && valid) {
        atomicAdd(&meter->loss,loss);
        atomicAdd(&meter->kl,kl);
        atomicAdd(&meter->clipped,clipped);
        atomicAdd(&meter->count,valid);
        atomicAdd(&meter->adv2,square);
        atomicAdd(&meter->joints,joint);
        atomicAdd(&meter->off_prior,off);
    }
}

D float step_adam(float g,float &m,float &v,float bias) {
    m=.9f*m+.1f*g;
    v=.999f*v+.001f*g*g;
    return bias*m/(sqrtf(v)+1e-6f);
}

EXPORT void improve(Estimate *theta,Estimate *m,Estimate *v,const ActorRow *a,Derivatives *grad,
                    Monitor *meter,float bias,float policy_lr,float value_lr,float entropy,float nav_rate) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=ROWS) return;
    Derivatives d=grad[i];
    int n=i%9+1;
    float sum=0,h=0;
    for(int j=0;j<n;j++) {
        float p=probability(a,9*i+j);
        h-=p*logf(p);
        sum+=d.actor[j];
    }
    if(d.count) atomicAdd(&meter->entropy,h*d.count);
    // Shared scalar divisor across all states, so large states still receive
    // proportionally more gradient. Adam handles differences in visitation.
    // Consecutive steps may revisit the same routing menu hundreds of times.
    // A conservative step on these rows keeps a small change in the score
    // of one direction from reversing a whole return or siege route.
    int family=i/(STAGES*9*9);
    bool navigation=family<2 || (family>=9 && family<=13) || family==22;
    if(navigation) policy_lr*=nav_rate;
    float maximum=-1.e9f;
    for(int j=0;j<n;j++) {
        float p=probability(a,9*i+j);
        float g=d.actor[j]-p*sum-entropy*d.count*p*(logf(p)+h);
        float change=step_adam(.001f*g,m[i].logits[j],v[i].logits[j],bias);
        theta[i].logits[j]+=policy_lr*change;
        maximum=fmaxf(maximum,theta[i].logits[j]);
    }
    for(int j=0;j<n;j++) theta[i].logits[j]=fmaxf(-13.f,theta[i].logits[j]-maximum);
    float dv=step_adam(.001f*d.value,m[i].value,v[i].value,bias);
    theta[i].value=fminf(1.f,fmaxf(-1.f,theta[i].value+value_lr*dv));
    grad[i]=Derivatives{};
}
