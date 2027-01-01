// The only PPO action for this second party is hire / skip. Her movement,
// purchases and interceptions never advance the Duke's decision counters.
#ifdef NO_AGENT_PLANTERS
constexpr bool BARONESS_ENABLED=false;
#else // NO_AGENT_PLANTERS
constexpr bool BARONESS_ENABLED=true;
#endif // NO_AGENT_PLANTERS
D bool seal_may_hire(const Party &p,const Episode &ep) {
    return BARONESS_ENABLED && !ep.bar_hp && ep.bar_hired_day!=ep.nights && p.gold>=BARONESS_COST &&
           !ep.m[M_capital_losses] && !ep.lost && !ep.clear;
}
D bool seal_hire_baroness(Party &p,Episode &ep) {
    if(!seal_may_hire(p,ep)) return false;
    p.gold-=BARONESS_COST;
    ep.m[M_spent]+=BARONESS_COST;
    ep.m[M_rod_cost]+=BARONESS_COST;
    ep.bar_hp=unit_hp[U_BARONESS];
    ep.bar_at=HOME;
    ep.bar_mp=BARONESS_MP;
    ep.bar_target=-1;
    ep.bar_hired_day=ep.nights;
    ep.m[M_baroness_episodes]=1;
    ++ep.m[M_baroness];
    ep.discover(ep.bar_at);
    ep.check_gymner();
    EVENT(80,ep.bar_at,ep.bar_hp);
    return true;
}
template<bool learn>
D void seal_baroness_offer(Party &p,Agent &agent,Random &r,Episode &ep) {
    if(!seal_may_hire(p,ep)) return;
    int pool=ep.rod_targets(1);
    int ctx=min(3,(p.gold-BARONESS_COST)/ROD_COST)+4*min(3,__popc(pool))+
            16*bool(ep.rods_visible())+32*bool(ep.m[M_baroness_dead])+64*int(ep.nights>0)+128*ep.temple;
    ++ep.m[M_baroness_offers];
    if(choice<learn>(agent,r,ep,BARONESS_ID+ctx,-1)) seal_hire_baroness(p,ep);
}
D int seal_bar_destination(const Episode &ep,int j) {
    if((ep.land.rods&bit(j)) && ep.sees(ep.rod_at[j])) return ep.rod_at[j];
    return clan_access_tile(ep.bar_at,SALT_GATE+j);
}
D int seal_bar_nearest(const Episode &ep,int targets) {
    int selected=-1,least=65535;
    for(int q=targets;q;q&=q-1) {
        int j=first(q);
        int dist=clan_distance(ep.bar_at,seal_bar_destination(ep,j));
        if(dist<least) {selected=j;least=dist;}
    }
    return selected;
}
// A day's path fits in 60 bits even on roads. Check the entire route
// for visible blockers, and stop on the step that first reveals a new one.
struct BarPath {
    int mine=-1,dest=-1,stop=BARONESS_MP+1;
    u64 dirs=0;
    D void blocker(const Episode &ep,int tile,int n) {
        if(ep.sees(tile)) {stop=0;return;}
        int here=ep.bar_at;
        for(int i=0;i<min(n,min(stop,BARONESS_MP));++i) {
            here+=delta[(dirs>>(3*i))&7];
            if(ep.in_sight(here,tile)) {stop=i+1;return;}
        }
    }
    D void edge(const Episode &ep,int at,int dir,int n) {
        if(n<BARONESS_MP) dirs|=u64(dir)<<(3*n);
        int next=at+delta[dir],f=salt_fort[next]-1;
        if(f>=0 && f<=N_TOWNS && !ep.owned(f)) {stop=0;return;}
        if(salt_contact(ep,next)>=0) blocker(ep,next,n);
        for(int q=salt_zones[next];q;q&=q-1) {
            int tile=next+delta[first(q)];
            if(salt_beside(tile,at) && salt_static_at(ep,tile)>=0) blocker(ep,tile,n);
        }
        for(int q=ep.moving;q;q&=q-1) {
            int tile=ep.mobile[first(q)];
            if(!salt_fort[tile] && salt_beside(tile,at) && salt_beside(tile,next)) blocker(ep,tile,n);
        }
    }
};

// A shortcut through fog cannot change which known mine is nearest.
// For cache misses relax all visible approaches on the explored subgraph.
// The low seven bits implement the same (mine, approach) tie order as
// clan_access. Only a day's prefix is kept after route validation.
__device__ __noinline__ BarPath seal_bar_detour(const Episode &ep,int targets) {
    u32 costs[NCELLS];
    u64 reached[SALT_SIZE]={},tasks[SALT_SIZE]={},rows=0;
    int rods=ep.rods_visible();
    #pragma unroll 1
    for(int q=targets;q;q&=q-1) {
        int mine=first(q);
        for(int d=0;d<8;d++) {
            int at=seal_mine_pos[mine]+delta[d];
            if((rods&bit(mine)) && ep.rod_at[mine]!=at) continue;
            if(!ep.explored(at) || !salt_movable[at] || rod_base[at]<0) continue;
            int y=at/SALT_SIZE;
            u64 b=flag64(at%SALT_SIZE);
            if(reached[y]&b) continue;
            rows|=flag64(y);
            reached[y]|=b;
            tasks[y]|=b;
            costs[at]=8*mine+d;
        }
    }
    int cursor=0;
    u32 limit=~0u;
    #pragma unroll 1
    while(rows) {
        u64 ahead=rows&(~0ull<<cursor);
        int y=__ffsll(ahead?ahead:rows)-1;
        cursor=y+1;
        u64 work=tasks[y];
        rows&=~flag64(y);
        tasks[y]=0;
        #pragma unroll 1
        for(;work;work&=work-1) {
            int at=y*SALT_SIZE+__ffsll(work)-1;
            u32 cost=costs[at]+128*tile_cost[4+travel_terrain[at]];
            if(cost>=limit) continue;
            for(int q=salt_movable[at];q;q&=q-1) {
                int next=at+delta[first(q)],r=next/SALT_SIZE;
                u64 b=flag64(next%SALT_SIZE);
                if(!(ep.chart[r]&b) || ((reached[r]&b) && costs[next]<=cost)) continue;
                if(next==ep.bar_at) limit=cost;
                costs[next]=cost;
                reached[r]|=b;
                tasks[r]|=b;
                rows|=flag64(r);
            }
        }
    }
    BarPath path;
    int at=ep.bar_at;
    if(!(reached[at/SALT_SIZE]&flag64(at%SALT_SIZE))) return path;
    path.mine=(costs[at]&127)/8;
    path.dest=seal_mine_pos[path.mine]+delta[costs[at]&7];
    #pragma unroll 1
    for(int n=0;at!=path.dest && path.stop;n++) {
        int dir=-1;
        for(int q=salt_movable[at];q;q&=q-1) {
            int next=at+delta[first(q)];
            if((reached[next/SALT_SIZE]&flag64(next%SALT_SIZE)) &&
               costs[next]+128*tile_cost[4+travel_terrain[next]]==costs[at]) {dir=first(q);break;}
        }
        if(dir<0) return BarPath{};
        path.edge(ep,at,dir,n);
        at+=delta[dir];
    }
    return path;
}

D BarPath seal_bar_path(const Episode &ep,bool broke=false) {
    BarPath path;
    int free_targets=broke?ep.rods_visible():0;
    int targets=free_targets?free_targets:ep.rod_targets(1);
    path.mine=seal_bar_nearest(ep,targets);
    if(path.mine<0) return path;
    path.dest=seal_bar_destination(ep,path.mine);
    int at=ep.bar_at;
    #pragma unroll 1
    for(int i=0;at!=path.dest;++i) {
        int dir=clan_next[path.dest*NCELLS+at];
        if(dir>=8 || !ep.explored(at+delta[dir])) return seal_bar_detour(ep,targets);
        if(path.stop) path.edge(ep,at,dir,i);
        at+=delta[dir];
    }
    return path;
}
D bool seal_bar_plant(Party &p,Episode &ep,int j) {
    if(!BARONESS_ENABLED || !ep.bar_hp || unsigned(j)>=SALT_MINES) return false;
    bool replace=ep.remove_enemy_rod(j,ep.bar_at,1);
    if(p.gold<ROD_COST || !ep.plant_rod(j,ep.bar_at,1)) {
        if(replace) EVENT(79,j,ep.bar_at);
        return false;
    }
    p.gold-=ROD_COST;
    ep.m[M_spent]+=ROD_COST;
    ep.m[M_rod_cost]+=ROD_COST;
    ep.m[M_rod_replaced]+=replace;
    ep.m[M_rod_episodes]=1;
    ++ep.m[M_rod_count];
    ++ep.m[M_rod_0+j];
    ep.bar_target=-1;
    EVENT(82,j,ep.bar_at,replace);
    return true;
}
D void seal_bar_vacate(Episode &ep) {
    int at=ep.bar_at;
    if(!seal_on_rod(ep,at,ep.land.ours)) return;
    for(int q=salt_movable[at];q;q&=q-1) {
        int dir=first(q),to=at+delta[dir];
        if(!ep.explored(to) || !seal_free_step(ep,to,ep.bar_mp)) continue;
        BarPath path;
        path.edge(ep,at,dir,0);
        if(!path.stop) continue;
        int cost=tile_cost[4+travel_terrain[to]];
        ep.bar_mp-=cost;
        ep.m[M_baroness_mp]+=cost;
        ++ep.m[M_baroness_steps];
        ep.bar_at=to;
        ep.bar_target=-1;
        ep.discover(to);
        ep.check_gymner();
        EVENT(81,SALT_MINES,to,ep.bar_mp);
        return;
    }
}
D void seal_baroness_turn(Party &p,Episode &ep) {
    if(!BARONESS_ENABLED || !ep.bar_hp) return;
    #pragma unroll 1
    for(int visit=0;visit<SALT_MINES && ep.bar_mp>0;visit++) {
        BarPath path=seal_bar_path(ep,p.gold<ROD_COST);
        int j=path.mine;
        ep.bar_target=j;
        if(j<0) {
            seal_bar_vacate(ep);
            return;
        }
        int dest=path.dest,start=ep.bar_at,n=0;
        EVENT(86,j,dest);
        if(salt_contact(ep,start)>=0) path.stop=0;
        #pragma unroll 1
        while(ep.bar_at!=dest && n<path.stop && ep.bar_mp>0) {
            int next=ep.bar_at+delta[(path.dirs>>(3*n))&7];
            int cost=tile_cost[4+travel_terrain[next]];
            if(cost>ep.bar_mp) break;
            ep.bar_mp-=cost;
            ep.m[M_baroness_mp]+=cost;
            ++ep.m[M_baroness_steps];
            ep.bar_at=next;
            ++n;
            ep.discover(next);
            ep.check_gymner();
        }
        if(start!=ep.bar_at) EVENT(81,j,ep.bar_at,ep.bar_mp);
        if(n==path.stop) {
            ++ep.m[M_baroness_blocks];
            EVENT(83,j,ep.bar_at);
            if(!n) seal_bar_vacate(ep);
            return;
        }
        if(ep.bar_at!=dest) return;
        if((ep.land.rods&bit(j)) && ep.bar_at!=ep.rod_at[j]) continue;
        if(!seal_bar_plant(p,ep,j)) {
            if(ep.land.mines()&bit(j)) continue;
            if(p.gold<ROD_COST) {
                ++ep.m[M_baroness_wait_gold];
                EVENT(84,j,ep.bar_at);
            }
            return;
        }
    }
}
