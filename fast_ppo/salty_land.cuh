// Both campaigns start with an initial hostile layer, with no red growth order.
// A single monotone bitset and a cursor per source suffice for the whole map.
struct Territory {
    u32 taken[(NCELLS+31)/32]={};
    int cursor[1+N_TOWNS]={};
    int area=START_LAND, foreign=START_FOREIGN_LAND, resources=START_MINES;

    D int owner(int tile) const {
        return taken[tile>>5]&(1u<<(tile&31)) ? 1 : int(salt_owner[tile]);
    }
#ifdef WILD_MOUNTAINS
    int rods=0;
    D int mines() const {return resources|rods;}
#else
    D int mines() const {return resources;}
#endif

    D bool claim(int tile) {
        int prior=owner(tile);
        if(prior==1) return false;
        taken[tile>>5]|=1u<<(tile&31);
        ++area;
        foreign-=prior==2;
        resources|=salt_mine[tile];
        return true;
    }
    D void grow(int source,int quota) {
        int at=salt_cursor[source]+cursor[source],end=salt_cursor[source+1],touch=0;
        #pragma unroll 1
        while(at<end && quota) {
            int tile=salt_order[at++];
            if(!claim(tile)) continue;
            touch|=salt_touch[tile];
            --quota;
        }
        cursor[source]=at-salt_cursor[source];
        // The shared mine masks already include connected patches. Paint
        // after taking the quota: a patch must not free a place in this pass.
        #pragma unroll 1
        for(;touch;touch&=touch-1) {
            int mine=__ffs(touch)-1;
            #pragma unroll 1
            for(int j=salt_patch[mine];j<salt_patch[mine+1];j++) claim(salt_paint[j]);
        }
    }
};
