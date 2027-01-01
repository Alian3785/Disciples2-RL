// Dynamic route contexts occupy one sample per actual decision. The policy
// still draws nine-way categorical actions. The base critic shares its row.
EXPORT void nav_reset(NavTrial *rows) {
    nav_count=0;nav_samples=rows;
}
D void nav_add4(float *dst,float4 x,float scale) {
    atomicAdd(dst,scale*x.x);atomicAdd(dst+1,scale*x.y);
    atomicAdd(dst+2,scale*x.z);atomicAdd(dst+3,scale*x.w);
}
EXPORT void nav_loss(const Moments *moments,Batch *stats,float *grad,float clip,float ent) {
    // All route heads precede FIELD_ID. Shared partials avoid contending on
    // a few trainable coefficients across the entire GPU.
#ifdef WILD_DEFENSE
    constexpr int heads=16, rows=28, size=heads*rows*4;
#else // WILD_DEFENSE
    constexpr int heads=16, size=heads*20*4;
#endif // WILD_DEFENSE
    __shared__ float local_grad[size];
    for(int k=threadIdx.x;k<size;k+=blockDim.x)local_grad[k]=0.f;
    __syncthreads();
    float inv=1.f/float(moments->steps);
    float scale=rsqrtf(moments->squares*inv+1.e-8f);
    for(unsigned i=threadIdx.x+blockIdx.x*blockDim.x;i<nav_count;i+=blockDim.x*gridDim.x) {
        const NavTrial &t=nav_samples[i];
        int s=t.index/9,a=t.index%9,bank=tile_bank[s/64];
#ifdef WILD_DEFENSE
        float *d=local_grad+bank*rows*4;
#else // WILD_DEFENSE
        float *d=local_grad+bank*80;
#endif // WILD_DEFENSE
        float probs[9];
        nav_probs(s,t,probs);
        float ratio=probs[a]/fmaxf(t.old_prob,1.e-20f);
        bool clipped=t.advantage>0.f?ratio>1.f+clip:ratio<1.f-clip;
        float w=clipped?0.f:ratio*t.advantage*scale;
        float4 own=nav_party(t.party);
        float neg_entropy=0.f;
        #pragma unroll
        for(int j=0;j<9;++j) neg_entropy+=probs[j]*__logf(fmaxf(probs[j],1.e-20f));
        #pragma unroll 1
        for(int j=0;j<9;++j) if(legal[s]&(1<<j)) {
            float p=probs[j];
            float dz=w*(p-float(j==a))+ent*p*(__logf(fmaxf(p,1.e-20f))-neg_entropy);
            atomicAdd(&stats[9*s+j].positive,dz);
#ifdef WILD_DEFENSE
            if(fort_state(s)) {
                nav_add4(d+4*j,fort_features(t.party),dz);
                nav_add4(d+4*(9+j),fort_features(t.options[0]),dz);
                nav_add4(d+4*(18+j),fort_features(t.options[1]),dz);
                nav_add4(d+4*27,fort_candidate(t,j),dz);
                continue;
            }
#endif // WILD_DEFENSE
            float4 x=nav_option(t.options[j]);
            nav_add4(d+4*j,own,dz);
            nav_add4(d+4*(9+j),x,dz);
            nav_add4(d+4*18,x,dz);
            nav_add4(d+4*19,nav_interactions(x,own),dz);
        }
    }
    __syncthreads();
    for(int k=threadIdx.x;k<size;k+=blockDim.x) {
        float v=local_grad[k];
#ifdef WILD_DEFENSE
        if(v!=0.f)atomicAdd(grad+nav_offset(k/(4*rows),k/4%rows)+(k%4),v*inv);
#else // WILD_DEFENSE
        if(v!=0.f)atomicAdd(grad+nav_offset(k/80,k/4%20)+(k%4),v*inv);
#endif // WILD_DEFENSE
    }
}
