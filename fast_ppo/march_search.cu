// Aggregate states visited in the training rollouts by terminal outcome.
// The policy gets the same observations as during ordinary Frontier PPO.
// One warp per block, same interleaved path format as rollout.cu.

EXPORT void distribution_counts(const Dist *dist, const int *greedy, u32 *path,
        u32 *freq, u32 *missing, u32 *summed, u32 seed, int evaluation){
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    Random r(id,seed);
    u32 *row=path+(id/32)*32*TRAJECTORY+id%32;
    Agent agent{dist,greedy,evaluation,row,32};
    Episode ep=play<true>(agent,r);
    if(agent.size) row[(agent.size-1)*32]=agent.last;
    int group=ep.clear?0:(ep.m[M_loss_mizrael]?1:ep.lost?2:ep.m[M_mizrael_wins]?3:4);
    atomicAdd(summed+group,1u);
    atomicAdd(summed+5,agent.size);
    for(int j=agent.size-1;j>=0;--j) {
        int state=row[j*32]&STATE_MASK;
        atomicAdd(freq+group*STATES+state,1u);
        if(group && j>=agent.size-96)atomicAdd(freq+5*STATES+state,1u);
    }
    if(ep.lost && ep.m[M_last_loss]) atomicAdd(summed+6+ep.m[M_last_loss]-1,1u);
    if(!ep.clear){
        for(int i=0;i<CAMPS;i++)
            if(!march_defeated(ep,i)) atomicAdd(missing+group*CAMPS+i,1u);
    }
}
