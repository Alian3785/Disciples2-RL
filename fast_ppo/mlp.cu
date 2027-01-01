// Specialized CUDA MLP, row-major X[32] -> tanh -> H[32] -> Y[16].
// A block processes 64 observations. Fusing loss and backprop avoids running
// a full dense network on every possible observation for each PPO epoch.
constexpr int ROWS=64;
static_assert(HIDDEN==32 && OUTPUTS==16);
struct Tile {
    float x[ROWS][33],h[ROWS][33],y[ROWS][17];
};

// Keep active-row lists disjoint. Tiles in a mixed episode still use the
// policy/value pair of the decision phase that produced their observations.
#ifndef POLICY_BANKS
#define POLICY_BANKS 1
#endif
D int bank_for(int tile) {
#if POLICY_BANKS > 1
    return tile_bank[tile];
#else
    return 0;
#endif
}
D int bank_offset(int bank) {
#if POLICY_BANKS > 1
    return bank_first[bank];
#else
    return 0;
#endif
}

D float4 load4(const float *p) {return *reinterpret_cast<const float4*>(p);}
D void madd(float4 &a,float x,float4 w) {
    a.x+=x*w.x; a.y+=x*w.y; a.z+=x*w.z; a.w+=x*w.w;
}

template<bool gradient>
D int network(Tile &q,const float *features,const float *weights,const int *active) {
    int t=threadIdx.x, first=blockIdx.x*ROWS;
    int bank=bank_for(blockIdx.x);
    int count=gradient ? bank_offset(bank)+active[bank] : STATES;
    int which=first+t/2;
    int state=which<count ? (gradient ? active[POLICY_BANKS+which] : which) : -1;
    #pragma unroll
    for(int k=0;k<16;k+=4) {
        int col=(t%2)*16+k;
        float4 v=state>=0 ? load4(features+state*32+col) : make_float4(0.f,0.f,0.f,0.f);
        q.x[t/2][col]=v.x;
        q.x[t/2][col+1]=v.y;
        q.x[t/2][col+2]=v.z;
        q.x[t/2][col+3]=v.w;
    }
    __syncthreads();
    // 4 rows x 4 hidden units per thread.
    int row=t/8*4, col=t%8*4;
    float4 a[4]={};
    #pragma unroll 4
    for(int k=0;k<32;k++) {
        float4 w=load4(weights+k*32+col);
        #pragma unroll
        for(int i=0;i<4;i++) madd(a[i],q.x[row+i][k],w);
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        q.h[row+i][col]=tanhf(a[i].x);
        q.h[row+i][col+1]=tanhf(a[i].y);
        q.h[row+i][col+2]=tanhf(a[i].z);
        q.h[row+i][col+3]=tanhf(a[i].w);
    }
    __syncthreads();
    // 2 rows x 4 logits/values per thread.
    row=t/4*2;
    col=t%4*4;
    float4 b[2]={};
    #pragma unroll 4
    for(int k=0;k<32;k++) {
        float4 w=load4(weights+1024+k*16+col);
        madd(b[0],q.h[row][k],w);
        madd(b[1],q.h[row+1][k],w);
    }
    #pragma unroll
    for(int i=0;i<2;i++) {
        q.y[row+i][col]=b[i].x;
        q.y[row+i][col+1]=b[i].y;
        q.y[row+i][col+2]=b[i].z;
        q.y[row+i][col+3]=b[i].w;
    }
    __syncthreads();
    return state;
}

EXPORT void predict(const float *features,const float *weights,float *raw,float *old,
                    float *v,Dist *cdf,int *best) {
    weights+=bank_for(blockIdx.x)*WEIGHTS;
    __shared__ Tile q;
    int s=network<false>(q,features,weights,nullptr);
    int t=threadIdx.x;
    if(s<0) return;
#ifdef WILD_ROUTES
    if(s==0 && t==0) nav_weights=weights;
    if(!(t&1) && nav_state(s))
        for(int j=0;j<9;++j) nav_base[s][j]=q.y[t/2][j];
#endif // WILD_ROUTES
    #pragma unroll
    for(int k=0;k<8;k++) raw[s*16+(t%2)*8+k]=q.y[t/2][(t%2)*8+k];
    if(!(t&1)) distribution<false>(s,q.y[t/2],old,v,cdf,best,nullptr,nullptr,nullptr,0,0,0);
}

// List only the visited inputs. An unvisited state contributes zero to all
// gradients and will still be included in the next rollout's prediction.
EXPORT void select_active(const Batch *stats,int *active) {
    int s=blockDim.x*blockIdx.x+threadIdx.x;
    if(s>=STATES) return;
    unsigned seen=0;
    #pragma unroll
    for(int a=0;a<9;++a) seen|=stats[s*9+a].count;
    int bank=bank_for(s/ROWS);
    if(seen) active[POLICY_BANKS+bank_offset(bank)+atomicAdd(active+bank,1)]=s;
}

#ifdef WILD_ROUTES
#include "wild_route_loss.cuh"
#endif // WILD_ROUTES
#ifdef JOINT_POLICY
// Only visited conditional policy rows need a fresh softmax before the joint PPO loss.
// The ordinary cache and critic remain frozen at the rollout policy.
EXPORT void cast_ratios(const float *features,const float *weights,const int *active,
                        const float *old,float *ratio,Batch *stats) {
#ifdef WILD_ROUTES
    if(blockIdx.x*ROWS>=FIELD_ID && blockIdx.x*ROWS<JOINT_ROOT) return;
#else // WILD_ROUTES
    if(blockIdx.x*ROWS<JOINT_ROOT) return;
#endif // WILD_ROUTES
    int bank=bank_for(blockIdx.x);
    if(blockIdx.x*ROWS>=active[bank]+bank_offset(bank)) return;
    __shared__ Tile q;
    int s=network<true>(q,features,weights+bank*WEIGHTS,active);
    if((threadIdx.x&1) || s<0) return;
    int mask=mask_for(s);
    const float *z=q.y[threadIdx.x/2];
#ifdef WILD_ROUTES
    if(s<JOINT_ROOT) {
        if(nav_state(s)) for(int j=0;j<9;++j) {
            nav_base[s][j]=z[j];
            stats[s*9+j].positive=0.f;
        }
        return;
    }
#endif // WILD_ROUTES
    float peak=-1.e30f,denom=0.f,p[9];
    #pragma unroll
    for(int a=0;a<9;++a) if(mask&(1<<a)) peak=fmaxf(peak,z[a]);
    #pragma unroll
    for(int a=0;a<9;++a) {
        p[a]=(mask&(1<<a))?__expf(z[a]-peak):0.f;
        denom+=p[a];
    }
    #pragma unroll
    for(int a=0;a<9;++a) {
        int i=s*9+a;
        ratio[i]=p[a]/(denom*fmaxf(old[i],1.e-20f));
        stats[i].positive=0.f;
    }
}

EXPORT void cast_loss(Moments *m,const float *ratio,Batch *stats,float clip) {
    for(unsigned i=blockDim.x*blockIdx.x+threadIdx.x;i<m->joints;i+=blockDim.x*gridDim.x) {
        JointSample j=joint_data(m)[i];
        float rho=ratio[j.root]*(j.leaf<0?1.f:ratio[j.leaf]);
        if(j.advantage>0.f?rho>1.f+clip:rho<1.f-clip) continue;
        float w=rho*j.advantage;
        atomicAdd(&stats[j.root].positive,w);
        if(j.leaf>=0) atomicAdd(&stats[j.leaf].positive,w);
    }
}
#endif

EXPORT void gradient_step(const float *features,const float *weights,const int *active,
                          float *old,float *v,const Batch *stats,const Moments *moments,
                          float *grad,float clip,float ent,float vf) {
    int bank=bank_for(blockIdx.x);
    if(blockIdx.x*ROWS>=active[bank]+bank_offset(bank)) return;
    weights+=bank*WEIGHTS;
    grad+=bank*WEIGHTS;
    __shared__ Tile q;
    __shared__ float wt[16][33];
    int s=network<true>(q,features,weights,active);
    int t=threadIdx.x;
    if(!(t&1)) {
        float *y=q.y[t/2];
        if(s>=0) distribution<true>(s,y,old,v,nullptr,nullptr,stats,moments,y,clip,ent,vf);
        else {
            #pragma unroll
            for(int j=0;j<16;j++) y[j]=0.f;
        }
    }
    #pragma unroll
    for(int j=t;j<512;j+=128) wt[j%16][j/16]=weights[1024+j];
    __syncthreads();
    // W2 gradient = hidden.T @ dY
    int row=t/4, col=t%4*4;
    float4 b={};
    #pragma unroll 4
    for(int k=0;k<ROWS;k++) {
        float4 dy=make_float4(q.y[k][col],q.y[k][col+1],q.y[k][col+2],q.y[k][col+3]);
        madd(b,q.h[k][row],dy);
    }
    float *dw=grad+1024+row*16+col;
    atomicAdd(dw,b.x); atomicAdd(dw+1,b.y); atomicAdd(dw+2,b.z); atomicAdd(dw+3,b.w);
    row=t/8*4; col=t%8*4;
    float4 a[4]={};
    #pragma unroll 4
    for(int k=0;k<16;k++) {
        float4 w=make_float4(wt[k][col],wt[k][col+1],wt[k][col+2],wt[k][col+3]);
        #pragma unroll
        for(int i=0;i<4;i++) madd(a[i],q.y[row+i][k],w);
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++) {
        float *z=q.h[row+i]+col;
        z[0]=a[i].x*(1.f-z[0]*z[0]);
        z[1]=a[i].y*(1.f-z[1]*z[1]);
        z[2]=a[i].z*(1.f-z[2]*z[2]);
        z[3]=a[i].w*(1.f-z[3]*z[3]);
    }
    __syncthreads();
    // W1 gradient = features.T @ dH
    row=t/8*2;
    float4 a0={},a1={};
    #pragma unroll 4
    for(int k=0;k<ROWS;k++) {
        float4 dh=make_float4(q.h[k][col],q.h[k][col+1],q.h[k][col+2],q.h[k][col+3]);
        madd(a0,q.x[k][row],dh);
        madd(a1,q.x[k][row+1],dh);
    }
    dw=grad+row*32+col;
    atomicAdd(dw,a0.x); atomicAdd(dw+1,a0.y); atomicAdd(dw+2,a0.z); atomicAdd(dw+3,a0.w);
    atomicAdd(dw+32,a1.x); atomicAdd(dw+33,a1.y); atomicAdd(dw+34,a1.z); atomicAdd(dw+35,a1.w);
}
