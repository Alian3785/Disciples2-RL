// S100 has two expanding realms. Small override planes retain the SG's
// original owner for untouched tiles; re-colouring never counts a tile twice.
struct Territory {
    LandProgress<N_TOWNS+2,2> progress;
    u32 touched[(NCELLS+31)/32]={}, red[(NCELLS+31)/32]={};
    int rod_count=0;
    unsigned char rod_order[SALT_MINES]={};
    int area=START_LAND, foreign=START_FOREIGN_LAND;
    // resources and clan cache the colour of the mine tiles only. The rod
    // masks identify occupied approaches and never confer ownership.
    int resources=START_MINES,clan=CLAN_MINES,rods=0,ours=0,rod_mines=0;
    D int mines() const {return resources;}
    D int enemy_mines() const {return clan;}
    D int excluded_from_planting(int side) const {return side==1?(resources|ours):(clan|rods);}
    D int owner(int tile) const {
        u32 flag=1u<<(tile&31);
        return (touched[tile>>5]&flag)?((red[tile>>5]&flag)?2:1):int(salt_owner[tile]);
    }
    D bool claim(int tile,int side) {
        int prior=owner(tile);
        if(prior==side) return false;
        progress.lost(tile,prior);
        int word=tile>>5;
        u32 flag=1u<<(tile&31);
        touched[word]|=flag;
        if(side==2) red[word]|=flag; else red[word]&=~flag;
        area+=int(side==1)-int(prior==1);
        foreign+=int(side==2)-int(prior==2);
        int mine=salt_mine[tile];
        if(mine) {
            resources=(resources&~mine)|(side==1?mine:0);
            clan=(clan&~mine)|(side==2?mine:0);
            rod_mines&=~mine;
        }
        return true;
    }
    D void paint_mines(int touch,int side) {
        #pragma unroll 1
        for(;touch;touch&=touch-1) {
            int mine=__ffs(touch)-1;
            #pragma unroll 1
            for(int j=salt_patch[mine];j<salt_patch[mine+1];j++) claim(salt_paint[j],side);
        }
    }
    D void spread(const unsigned short *order,int start,int end,int quota,int side,int source) {
        int at=start+progress.resume(source,side,start);
        int touch=0;
        #pragma unroll 1
        while(at<end && quota) {
            int tile=order[at++];
            if(!claim(tile,side)) continue;
            touch|=salt_touch[tile];
            --quota;
        }
        paint_mines(touch,side);
        progress.cursor[source]=at-start;
    }
    D void grow(int source,int quota,int side=1) {
        int front=fort_front(source,ours|rods);
        spread(fort_soil,fort_start[front],fort_start[front+1],quota,side,source);
    }
    D void grow_rod(int tile,int side,bool planting) {
        if(planting) {
            claim(tile,side);
            paint_mines(salt_touch[tile],side);
        }
        int front=rod_front(tile,ours|rods);
        int source=N_TOWNS+2+__ffs(salt_touch[tile])-1;
        spread(rod_soil,rod_start[front],rod_start[front+1],ROD_GROWTH,side,source);
    }
    D void remove_rods(int mask) {
        if(!((ours|rods)&mask)) return;
        // The remaining rods continue in planting order. Old colours stay.
        int kept=0;
        for(int i=0;i<rod_count;i++) {
            int j=rod_order[i];
            if(!(mask&(1<<j))) rod_order[kept++]=j;
        }
        rod_count=kept;
        ours&=~mask;
        rods&=~mask;
    }
};
