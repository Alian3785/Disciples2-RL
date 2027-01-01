// Tile IDs stay local to the configured mission. Targets >= NCELLS denote
// whole areas, not necessarily a passable tile at the centre of an object.
#define SG_FN __device__ __noinline__
using sg_byte=unsigned char;
using sg_word=unsigned short;
constexpr int SG_WORDS=(CAMPS+63)/64;
constexpr int SG_ZONE=NCELLS, SG_VAULT=SG_ZONE+SG_PLACES;
constexpr int SG_SHOP=SG_VAULT+SALT_RUINS, SG_MINE=SG_SHOP+SG_SHOPS;
D int sg_data(int g,int field) {return sg_info[16*g+field];}
D int sg_slot(int g) {return sg_data(g,13);}
D int sg_gap(int a,int b) {
    return max(abs(a/SALT_SIZE-b/SALT_SIZE),abs(a%SALT_SIZE-b%SALT_SIZE));
}
D bool sg_inside(int pos,int loc) {
    return pos>=0 && max(abs(pos/SALT_SIZE-sg_y[loc]),abs(pos%SALT_SIZE-sg_x[loc]))<=sg_radius[loc];
}
D bool sg_sees(int a,int b,int radius) {
    if(a<0 || b<0) return false;
    int x=abs(a%SALT_SIZE-b%SALT_SIZE),y=abs(a/SALT_SIZE-b/SALT_SIZE);
    return max(x,y)<=radius && (x+y<2*radius || x+y==0);
}
D int sg_facing(int a,int b) {
    int y=b/SALT_SIZE-a/SALT_SIZE,x=b%SALT_SIZE-a%SALT_SIZE;
    int off=(abs(x)*2<abs(y)?0:x<0?-1:x>0)+SALT_SIZE*(abs(y)*2<abs(x)?0:y<0?-1:y>0);
    for(int k=0;k<8;k++) if(delta[k]==off) return k;
    return 0;
}
struct Territory {
    // Eight 4-bit owners per word, including the initial scenario state.
    u32 colors[(NCELLS+7)/8];
    D Territory() {
        #pragma unroll 1
        for(int i=0;i<(NCELLS+7)/8;i++) colors[i]=sg_initial_colors[i];
    }
    LandProgress<SG_FORTS,4> progress;
    // One slot per approach ring. Destroying a rod does not clear land.
#ifdef TRADE_TRAIN
    // The scenario has no mines. Keep storage valid even in unreachable
    // rod helpers, without adding a mine or an approach to the map.
    sg_word rod_at[1]={};
    sg_byte rod_side[1]={};
    sg_byte rod_order[1];
#else // TRADE_TRAIN
    sg_word rod_at[SALT_MINES]={};
    sg_byte rod_side[SALT_MINES]={};
    sg_byte rod_order[SALT_MINES];
#endif // TRADE_TRAIN
    u32 rods=0,rod_mines=0;
    D int owner(int tile) const {
        return (colors[tile>>3]>>((tile&7)*4))&15;
    }
    D int mine(int j) const {return owner(sg_mines[j]);}
    D u32 our_mines() const {
        u32 mask=0;
        #pragma unroll 1
        for(int j=0;j<SALT_MINES;j++) if(mine(j)==1) mask|=1u<<j;
        return mask;
    }
    D void recolor(int tile,int side,int prior) {
        progress.lost(tile,prior);
        colors[tile>>3]^=u32(prior^side)<<((tile&7)*4);
    }
    D bool claim(int tile,int side,bool from_rod=false) {
        int prior=owner(tile);
        if(prior==side) return false;
        recolor(tile,side,prior);
        // Attribute income only until the mine's next change of owner,
        // even if another fort takes it back before the next income tick.
        if(from_rod && side==1) rod_mines|=sg_mine_bit[tile];
        else rod_mines&=~sg_mine_bit[tile];
        return true;
    }
    D void paint_mines(u32 touch,int side,bool from_rod) {
        #pragma unroll 1
        for(;touch;touch&=touch-1) {
            int j=__ffs(touch)-1;
            #pragma unroll 1
            for(int i=sg_patch[j];i<sg_patch[j+1];i++) claim(sg_paint[i],side,from_rod);
        }
    }
    SG_FN void spread(const sg_word *order,int start,int end,int quota,int side,int source) {
        int at=start+progress.resume(source,side,start);
        bool from_rod=source>=SG_FORTS;
        u32 touch=0;
        // Each tile occurs once in this order. Patches are painted after
        // the growth quota, so the owner checks can run independently.
        constexpr int width=8;
        #pragma unroll 1
        while(at<end && quota) {
            u32 changed=0,previous=0;
            int count=min(width,end-at);
            #pragma unroll
            for(int j=0;j<width;j++) {
                int tile=order[at+min(j,count-1)];
                int prior=owner(tile);
                previous|=u32(prior)<<(4*j);
                changed|=u32(prior!=side)<<j;
            }
            changed&=(1u<<count)-1;
            int stop=count;
            #pragma unroll 1
            for(;changed;changed&=changed-1) {
                int j=__ffs(changed)-1,tile=order[at+j];
                recolor(tile,side,(previous>>(4*j))&15);
                touch|=sg_touch[tile];
                if(!--quota) {stop=j+1;break;}
            }
            at+=stop;
        }
        paint_mines(touch,side,from_rod);
        progress.cursor[source]=at-start;
    }
    D void grow(int f,int quota,int side,int stage) {
        if(!side) return;
        int front=fort_front(stage*SG_FORTS+f,rods),start=fort_start[front];
        spread(fort_soil,start,fort_start[front+1],quota,side,f);
    }
    D void grow_rod(int j,int stage) {
        int source=rod_front(stage*NCELLS+rod_at[j],rods);
        spread(rod_soil,rod_start[source],rod_start[source+1],ROD_GROWTH,rod_side[j],SG_FORTS+j);
    }
    D void grow_rods(int stage) {
        #pragma unroll 1
        for(int i=0;i<__popc(rods);i++) grow_rod(rod_order[i],stage);
    }
    D void remove(int j) {
        int kept=0;
        for(int i=0;i<__popc(rods);i++)
            if(rod_order[i]!=j) rod_order[kept++]=rod_order[i];
        rods&=~(1u<<j);
        rod_side[j]=0;
        rod_at[j]=0;
    }
    D void plant(int j,int tile,int stage,int side) {
        rod_order[__popc(rods)]=j;
        rods|=1u<<j;
        rod_at[j]=tile;
        rod_side[j]=side;
        // The centre triggers mine contact even on existing friendly soil.
        // Its patch is resolved before spending the normal growth allowance.
        claim(tile,side);
        paint_mines(sg_touch[tile],side,true);
        grow_rod(j,stage);
    }
};
