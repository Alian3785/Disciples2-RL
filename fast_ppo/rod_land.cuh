// Only rods in this connected region can change the order of its front.
// Extract their bits from the scenario-wide mask in ascending mine order.
D int front_index(int index,u32 mask,u32 rods) {
    for(u32 q=rods&mask;q;q&=q-1) index+=1<<__popc(mask&((q&-q)-1));
    return index;
}
D int rod_front(int source,u32 rods) {
    return front_index(rod_base[source],rod_mask[source],rods);
}
D int fort_front(int source,u32 rods) {
    return front_index(fort_base[source],fort_mask[source],rods);
}

// Each leading run of friendly tiles is free to cross. Resume beyond it
// until a tile in the reachable region changes hands. This includes tiles
// repainted by a mine patch, not just those in another front's quota.
template<int Forts,int Sides>
struct LandProgress {
    static_assert(Forts+SALT_MINES<=64 && NCELLS<=65535);
    unsigned short cursor[Forts+SALT_MINES]={};
    int order_start[Forts+SALT_MINES];
    u64 valid[Sides+1]={};
    D void reset() {
        for(int s=1;s<=Sides;s++) valid[s]=0;
    }
    D void lost(int tile,int prior) {
        if(prior>0 && prior<=Sides)
            valid[prior]&=~(u64(fort_reach[tile])|(u64(rod_reach[tile])<<Forts));
    }
    D int resume(int source,int side,int start) {
        u64 flag=1ull<<source;
        if((valid[side]&flag) && order_start[source]==start) return cursor[source];
        order_start[source]=start;
        // A newly captured fort cannot reuse its previous owner's prefix.
        for(int s=1;s<=Sides;s++) valid[s]&=~flag;
        valid[side]|=flag;
        return 0;
    }
};
