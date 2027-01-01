// Context for the same clipped PPO categorical as other March routes.
// All destination coordinates must come from the human view. The extra
// columns are observations, never a fixed preference or combat simulation.
D int seal_new_cells(const Episode &ep,int target) {
    int total=0,row=target/SALT_SIZE;
    #pragma unroll 1
    for(int y=max(1,row-SEAL_SIGHT);y<=min(SALT_SIZE-2,row+SEAL_SIGHT);++y)
        total+=__popcll(seal_vision[target*SALT_SIZE+y]&~ep.chart[y]);
    return total;
}
D u32 seal_preview(const Episode &ep,int target,int state,int a) {
    constexpr u32 none=0x8080u;
    if(target<0) {
        if(state>=GOAL_ID && a==STEP) return none|(u32(128*ep.surveyed/SEAL_INTERIOR)<<24);
        return none;
    }
    int at=target<NCELLS?target:seal_site_pos[target-NCELLS];
    if(!ep.explored(at)) return none;
    int x=at%SALT_SIZE-ep.pos%SALT_SIZE,y=at/SALT_SIZE-ep.pos/SALT_SIZE;
    int strength=0;
    if(target<NCELLS && ep.sees(at)) {
        int g=salt_contact(ep,at);
        if(g>=0) {
            u64 hp=ep.health(g),ids=ep.roster(g);
            for(int i=0;i<6;i++) if(lane(hp,i)) strength+=unit_level[lane(ids,i)]*unit_size[lane(ids,i)];
        }
    }
    // A one-cell step observes local terrain and the number of uncharted
    // cells in the scout footprint. No content inside that fringe is read.
    int fringe=ep.eyes?seal_new_cells(ep,at):0;
    int info=state<4096 && a<8?32*travel_terrain[at]+min(31,fringe):fringe;
    return u32(128+x)|(u32(128+y)<<8)|(u32(min(255,strength))<<16)|(u32(info)<<24);
}
D void nav_describe(NavTrial &t,const Party &p,const Episode &ep,int s,const int *targets) {
    int levels=0,hp=0,maximum=0;
    for(int i=0;i<6;i++) if(p.id(i)) {
        if(p.life(i)) levels+=unit_level[p.id(i)]*unit_size[p.id(i)];
        hp+=p.life(i);
        maximum+=p.maximum(i);
    }
    t.party=u32(levels)|(u32(255*hp/max(1,maximum))<<8)|
            (u32(ep.pos%SALT_SIZE)<<16)|(u32(ep.pos/SALT_SIZE)<<24);
    #pragma unroll 1
    for(int a=0;a<9;++a)
        t.options[a]=(legal[s]&bit(a))?seal_preview(ep,targets[a],s,a):0;
}
