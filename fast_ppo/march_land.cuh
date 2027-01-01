// Ownership bits in four traversal orders. A set bit means the owner of
// this source can claim the tile. The first three orders share one side,
// the fourth belongs to the opposing capital. A neutral tile is free to both.
struct Territory {
    int area=START_LAND, foreign_area=START_FOREIGN_LAND;
    int friendly_mines=0, foreign_mines=0, cities=0, calendar=0;
    u32 covered[3]={land_daily[2],land_daily[3],land_daily[4]};
    int head[4]={}, stamp[4]={}, previous_levels=-1;
    bool fixed=false;
#ifdef EVENT_TERRAIN
    int stage=0;
#else
    static constexpr int stage=0;
#endif
    D bool materialized() const {
#if defined(EVENT_TERRAIN) && !defined(EVENT_CALENDAR)
        if(stage) return true;
#endif
        return cities!=0;
    }
    D int tile(int pos) const {return stage*NCELLS+pos;}
    // Materialized only at the first city capture. All earlier queries can
    // use the immutable calendar, including healing on the preceding day.
    u32 free_cells[4*LAND_BLOCKS];

    D int mines() const {return friendly_mines;}
    D u32 stacks(int w) const {return covered[w];}
    D int owner(int pos) const {
        int rank=land_home_rank[tile(pos)];
        if(rank>=LAND_WIDTH) return land_initial[pos];
        const u32 *words=materialized()?free_cells:land_available+calendar*4*LAND_BLOCKS;
        if(!(words[rank>>5]&(1u<<(rank&31)))) return 1;
        if(!FOREIGN_GROWTH) return 0;
        int other=(land_links[2*(stage*4*LAND_WIDTH+rank)+1]>>11)&2047;
        return (words[3*LAND_BLOCKS+(other>>5)]&(1u<<(other&31)))?0:2;
    }
    D u64 token() const {
        return u64(area)|(u64(foreign_area)<<12)|(u64(friendly_mines)<<24)|
               (u64(foreign_mines)<<30)|(u64(cities)<<36);
    }
    D void release(int src,int rank) {
        int word=rank>>5;
        free_cells[src*LAND_BLOCKS+word]|=1u<<(rank&31);
        // A cell reclaimed by the other side must be reconsidered, even
        // when it is behind yesterday's first unclaimed block.
        head[src]=min(head[src],word);
    }
    D void take(int src,int rank) {
        free_cells[src*LAND_BLOCKS+(rank>>5)]&=~(1u<<(rank&31));
    }
    D bool available(int src,int rank) const {
        return (free_cells[src*LAND_BLOCKS+(rank>>5)]>>(rank&31))&1;
    }
    D int paint(int link,bool foe) {
        link+=stage*4*LAND_WIDTH;
        u32 lo=land_links[2*link], hi=land_links[2*link+1];
        int a=lo&2047,b=(lo>>11)&2047,c=hi&2047,d=(hi>>11)&2047;
        // A mine's patch can include the cell just painted or overlap
        // another patch. Count an actual change of owner exactly once.
        if(foe) {
            if(!available(3,d)) return 0;
            take(3,d);
            ++foreign_area;
            if(!available(0,a)) {
                --area;
                release(0,a); release(1,b); release(2,c);
            }
        } else {
            if(!available(0,a)) return 0;
            take(0,a); take(1,b); take(2,c);
            ++area;
            if(FOREIGN_GROWTH && !available(3,d)) {
                --foreign_area;
                release(3,d);
            }
        }
        // Neutral field armies lose the terrain bonus on either colour.
        int camp=lo>>22;
        if(camp<CAMPS) covered[camp>>5]|=1u<<(camp&31);
        return hi>>22;
    }
    D int grow(int src,int quota) {
        if(!quota) return 0;
        int length=land_counts[4*stage+src], w=head[src], end=length, touched=0;
        bool foe=src==3;
        #pragma unroll 1
        while(32*w<length && quota) {
            u32 mask=free_cells[src*LAND_BLOCKS+w];
            #pragma unroll 1
            while(mask) {
                int rank=32*w+__ffs(mask)-1;
                // The synthetic tail stores off-front ownership but is
                // never a legal candidate for ordinary growth.
                if(rank>=length) {w=LAND_BLOCKS; break;}
                touched|=paint(src*LAND_WIDTH+rank,foe);
                mask&=mask-1;
                if(--quota==0) {end=rank+1; break;}
            }
            if(!mask) ++w;
        }
        head[src]=w;
        // Finish the source's ordinary quota first, then paint every
        // touched mine, its neighbours and any chained patches for free.
        if(touched) {
            #pragma unroll 1
            for(int j=land_offsets[65*stage+touched];j<land_offsets[65*stage+touched+1];++j)
                paint(land_patch[j],foe);
            int mines=land_mines[64*stage+touched];
            friendly_mines=foe?(friendly_mines&~mines):(friendly_mines|mines);
            foreign_mines=foe?(foreign_mines|mines):(foreign_mines&~mines);
        }
        return end|(touched<<12);
    }
#ifdef EVENT_TERRAIN
    D void change(int next) {
        if(stage==next) return;
#ifdef EVENT_CALENDAR
        // The next daily snapshot already uses the new rank order.
        if(!cities) {stage=next; return;}
#endif
        // Only two of the four orders are needed to identify every owner.
        u32 owned[2*LAND_BLOCKS];
        const u32 *words=materialized()?free_cells:land_available+calendar*4*LAND_BLOCKS;
        #pragma unroll 1
        for(int w=0;w<LAND_BLOCKS;w++) {
            owned[w]=~words[w];
            owned[LAND_BLOCKS+w]=FOREIGN_GROWTH?~words[3*LAND_BLOCKS+w]:0;
        }
        int prior=stage;
        stage=next;
        area=START_LAND;foreign_area=START_FOREIGN_LAND;
        fixed=false;previous_levels=-1;
        for(int i=0;i<4;i++) head[i]=0;
        for(int i=0;i<3;i++) covered[i]=land_daily[2+i];
        #pragma unroll 1
        for(int i=0;i<4*LAND_BLOCKS;i++) free_cells[i]=~0u;
        #pragma unroll 1
        for(int w=0;w<LAND_BLOCKS;w++) {
            #pragma unroll 1
            for(int j=0;j<32;j++) {
                int a=32*w+j, pos=land_tiles_by_rank[prior*LAND_WIDTH+a];
                if(pos>=NCELLS) continue;
                int b=(land_links[2*(prior*4*LAND_WIDTH+a)+1]>>11)&2047;
                bool ours=owned[w]&(1u<<j);
                bool theirs=owned[LAND_BLOCKS+(b>>5)]&(1u<<(b&31));
                if(!(ours || theirs)) continue;
                int rank=land_home_rank[tile(pos)];
                if(rank<LAND_WIDTH) paint(rank,theirs);
            }
        }
    }
#endif
    D void capture(int src,int level) {
        if(!materialized()) {
            #pragma unroll 1
            for(int i=0;i<4*LAND_BLOCKS;++i)
                free_cells[i]=land_available[calendar*4*LAND_BLOCKS+i];
        }
        cities|=1<<(src-1);
        fixed=false;
        previous_levels=-1;
        grow(src,city_quota[level]*CAPTURE_PERCENT/100);
    }
    D void night(int nights,int levels) {
        if(!materialized()) {
            calendar=min(nights,LAST_SOLO_DAY);
            const u32 *row=land_daily+5*calendar;
            area=row[0]&4095;
            foreign_area=row[0]>>12;
            friendly_mines=row[1]&63;
            foreign_mines=row[1]>>6;
            for(int w=0;w<3;++w) covered[w]=row[2+w];
            return;
        }
        if(fixed && previous_levels==levels) return;
        // Each source paints its entire visited prefix plus its mine mask.
        // Two consecutive identical sets of writes in identical order give
        // exactly the same board. Invalidate this shortcut on capture or upgrade.
        bool same=previous_levels==levels;
        #pragma unroll 1
        for(int src=0;src<4;++src) {
            int amount=src==0?CAPITAL_GROWTH:FOREIGN_GROWTH;
            if(src==1 || src==2)
                amount=(cities&(1<<(src-1)))?city_quota[(levels>>(3*(src-1)))&7]:0;
            int painted=grow(src,amount);
            same&=stamp[src]==painted;
            stamp[src]=painted;
        }
        fixed=same;
        previous_levels=levels;
    }
};
