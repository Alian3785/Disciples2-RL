// Campaign movement queries shared by S103 and S143.
D int salt_dist(int point,int at) {
    return point<NCELLS?salt_hops[point*NCELLS+at]:salt_routes[(point-NCELLS)*NCELLS+at];
}
D bool salt_beside(int from,int to) {
    int diff=abs(from-to);
    return diff==1 || (diff>=SALT_SIZE-1 && diff<=SALT_SIZE+1);
}
D int salt_static_at(const Episode &ep,int at) {
    int pair=salt_at[at];
    if(!pair) return -1;
    int g=(pair&255)-1;
    if(ep.stationary.has(g)) return g;
    g=(pair>>8)-1;
    return ep.stationary.has(g)?g:-1;
}
D int salt_contact(const Episode &ep,int at) {
    int g=salt_static_at(ep,at);
    #pragma unroll 1
    for(auto live=ep.moving;live;live&=live-1) {
        int i=__ffsll(live)-1;
        if(ep.mobile[i]==at) {
            int k=salt_mover[i];
            if(g<0 || k<g) g=k;
        }
    }
    return g;
}

// The original neighbour order is row-major. If the same holder covers
// both cells, the first holder around the old cell gets the battle.
D int salt_zone(const Episode &ep,int dest,bool &held) {
    if(salt_fort[dest] && salt_fort[dest]!=N_TOWNS+1) return -1;
    bool check_old=!salt_fort[ep.pos] || salt_fort[ep.pos]==N_TOWNS+1;
    int here=-1,there=-1,old_tile=NCELLS,new_tile=NCELLS;
    #pragma unroll 1
    for(int mask=salt_zones[dest];mask;mask&=mask-1) {
        int t=dest+delta[first(mask)];
        int g=salt_static_at(ep,t);
        if(g>=0 && !salt_kin[g]) {
            if(there<0) {there=g;new_tile=t;}
            held|=check_old && salt_beside(t,ep.pos);
        }
    }
    #pragma unroll 1
    for(auto live=ep.moving;live;live&=live-1) {
        int i=__ffsll(live)-1;
        int t=ep.mobile[i],g=salt_mover[i];
        if(!salt_beside(t,dest) || salt_fort[t] || salt_kin[g]) continue;
        held|=check_old && salt_beside(t,ep.pos);
        if(t<new_tile || (t==new_tile && g<there)) {there=g;new_tile=t;}
    }
    if(!held) return there;
    #pragma unroll 1
    for(int mask=salt_zones[ep.pos];mask;mask&=mask-1) {
        int t=ep.pos+delta[first(mask)];
        int g=salt_static_at(ep,t);
        if(g>=0 && !salt_kin[g]) {here=g;old_tile=t;break;}
    }
    #pragma unroll 1
    for(auto live=ep.moving;live;live&=live-1) {
        int i=__ffsll(live)-1;
        int t=ep.mobile[i],g=salt_mover[i];
        if(!salt_beside(t,ep.pos) || salt_fort[t] || salt_kin[g]) continue;
        if(t<old_tile || (t==old_tile && g<here)) {here=g;old_tile=t;}
    }
    return here;
}

D void salt_take(Party &p,Episode &ep,int source,int &mp) {
    #pragma unroll 1
    for(int i=0;i<24;i++) {
        int count=salt_bottles[24*source+i];
        for(int j=0;j<count;j++) p.receive(i);
    }
    if(salt_source[source]>=0) receive_items(p,ep,salt_source[source],mp);
}
D int salt_directions(const Party &p,const Episode &ep) {
    int mask=salt_movable[ep.pos];
    #pragma unroll
    for(int dir=0;dir<8;dir++) {
#ifdef BROKEN_SEAL
        if(!ep.explored(ep.pos+delta[dir])) {
            mask&=~bit(dir);
            continue;
        }
#endif
        int i=salt_entrance[8*ep.pos+dir]-1;
        if(i>=0 && p.alive() && ep.remaining.has(RUIN_FIRST+i)) mask|=bit(dir);
        if(!p.alive()) {
            int fort=salt_fort[ep.pos+delta[dir]]-1;
            if(fort>=0 && fort<=N_TOWNS && !ep.owned(fort)) mask&=~bit(dir);
        }
    }
    return mask;
}
// A target is ordered by (hops, scenario index). For each 32-stack
// word, intersect the live set with the zero half of each rank bit
// if possible, keeping only the nearest surviving field army.
D int salt_nearest_army(const Episode &ep) {
    constexpr int words=(RUIN_FIRST+31)/32;
    int score=255*256,target=-1;
    #pragma unroll
    for(int j=0;j<words;j++) {
        const u32 *r=salt_ranks+6*(words*ep.pos+j);
        u32 available=u32(ep.stationary.word(j>>1)>>(32*(j&1)))&r[0];
        #pragma unroll
        for(int k=1;k<=5;k++) {
            u32 mask=available&r[k];
            available=mask?mask:available;
        }
        if(available) {
            int g=32*j+first(available),pos=salt_origin[g];
            int order=256*salt_dist(pos,ep.pos)+g;
            if(order<score) {score=order;target=pos;}
        }
    }
    #pragma unroll 1
    for(auto live=ep.moving;live;live&=live-1) {
        int i=__ffsll(live)-1,g=salt_mover[i],pos=ep.mobile[i];
        int d=salt_dist(pos,ep.pos),order=256*d+g;
        if(d && order<score && salt_fort_of[g]<0) {score=order;target=pos;}
    }
    return target;
}

D int salt_transfer_slot(const Party &from,const Party &to,int i,bool take) {
    int k=from.id(i);
    if(!k || (take ? k==SALT_GUARD || unit_size[k]>to.vacant() : i==from.leader)) return -1;
    int space=63&~(to.occupied()|(to.large()<<3));
    if(unit_size[k]==2) space&=(space>>3)&7;
    int preferred=space&(i<3?7:56);
    return space&bit(i)?i:first(preferred?preferred:space);
}
