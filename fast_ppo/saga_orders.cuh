#ifdef WILD_ROUTES
#include "wild_routes.cuh"
#endif // WILD_ROUTES
template<bool learn>
D int sg_decision(Agent &agent,Random &r,Episode &ep,const Party &p,int s,int cost,const int *targets) {
    if(unsigned(s)>=STATES || ep.capped()) {++ep.m[M_illegal];return 0;}
#ifdef WILD_ROUTES
    if(!nav_state(s)) {++ep.m[M_illegal];return 0;}
    return nav_choose<learn>(agent,r,ep,p,s,cost,targets);
#else // WILD_ROUTES
    return choice<learn>(agent,r,ep,s,cost);
#endif // WILD_ROUTES
}
// These are conditional policy menus. A destination is an explicit PPO
// action. No winning path, look-ahead rollout or opponent policy selects it.
D bool sg_way_known(const Episode &ep,int loc) {
    return ep.scouted(sg_waypoint[loc]);
}
D int sg_quest(const Episode &ep) {
#ifdef TRADE_TRAIN
    // The goal is the full set of six. Only route to an army in sight.
    int best=255,goal=-1;
    for(int g=1;g<SG_FIELDS;g++) if(ep.visible(g)) {
        int d=ep.dist(ep.at[g],ep.pos);
        if(d<best) {goal=ep.at[g];best=d;}
    }
    return goal;
#else // TRADE_TRAIN
#ifdef SIMPLER_CAPITAL
    // A fixed gate remains on the chart. The army behind it is live-sight only.
    return ep.assault_ready() && ep.scouted(EMPIRE_GATE)?EMPIRE_GATE:-1;
#endif // SIMPLER_CAPITAL
    if(SG_MISSION<=3) return sg_way_known(ep,SG_MARKER)?SG_ZONE+SG_MARKER:-1;
    if(SG_MISSION==4) {
        if(ep.stage) return sg_way_known(ep,SG_END)?SG_ZONE+SG_END:-1;
        if(ep.heroes[0].quest&1) return sg_way_known(ep,SG_MARKER)?SG_ZONE+SG_MARKER:-1;
        return ep.scouted(sg_entrance[SG_KEY])?SG_VAULT+SG_KEY:-1;
    }
#ifdef SIMPLER_TIMES
    if(SG_GOALS) {
        int best=255,goal=-1;
        for(int i=0;i<__popc(SG_GOALS);i++) {
#else // SIMPLER_TIMES
    if(SG_MISSION==5) {
        int best=255,goal=-1;
        for(int i=0;i<3;i++) {
#endif // SIMPLER_TIMES
            int f=sg_opening[i],tile=sg_fgate[f];
            if(ep.owner(f)==1 || !ep.scouted(tile)) continue;
            int d=ep.dist(tile,ep.pos);
            if(d<best) {goal=tile;best=d;}
        }
        return goal;
    }
    if(ep.visible(SG_OBJECTIVE)) return ep.at[SG_OBJECTIVE];
    if(SG_MISSION==7 && sg_way_known(ep,SG_MARKER)) return SG_ZONE+SG_MARKER;
    return -1;
#endif // TRADE_TRAIN
}
D int sg_near(int origin,int tile,int prior) {
    return prior<0 || sg_gap(tile,origin)<sg_gap(prior,origin)?tile:prior;
}
D bool sg_known_pass(const Episode &ep,int tile) {
    if(!ep.scouted(tile)) return false;
    int g=ep.field(tile);
#ifdef SIMPLER_CAPITAL
    // A visible field army (Edwin) at the gate is a separate opponent.
    if(tile==EMPIRE_GATE && !ep.assault_ready() && (g<0 || !ep.sees(tile))) return false;
#endif // SIMPLER_CAPITAL
    return g<0 || (!ep.sees(tile) || ep.hostile(g,1));
}
SG_FN int sg_frontier(const Episode &ep,int *targets) {
    int best[8],mask=0;
    for(int j=0;j<8;j++) {best[j]=999;targets[j]=-1;}
    // A frontier is a known, walkable tile on the edge of the shared chart.
    // Two words per row are necessary for the 72 and 96 tile maps.
    for(int y=1;y<SALT_SIZE-1;y++) for(int w=0;w<1+(SALT_SIZE>64);w++) {
        int key=2*y+w;
        u64 row=ep.chart[key],adj=(row<<1)&(row>>1);
        adj|=(w==0 || (ep.chart[key-1]>>63))?(row>>1)&1:0;
        adj|=(w==1 || (ep.chart[key+1]&1))?(row<<1)&flag64(63):0;
        if(y>1) adj&=ep.chart[key-2];
        if(y<SALT_SIZE-2) adj&=ep.chart[key+2];
        u64 edge=row&~adj;
        if(!w) edge&=~2ull;
        if((SALT_SIZE-2)/64==w) edge&=~flag64((SALT_SIZE-2)&63);
        for(;edge;edge&=edge-1) {
            int tile=y*SALT_SIZE+64*w+__ffsll(edge)-1;
            if(!ep.walk(tile) || tile==ep.pos) continue;
            int j=sg_facing(ep.pos,tile),d=sg_gap(ep.pos,tile);
            if(d<best[j] && sg_known_pass(ep,tile)) {best[j]=d;targets[j]=tile;mask|=bit(j);}
        }
    }
    return mask;
}
SG_FN int sg_menu(Episode &ep,Party &p,int *targets,int *enemy,int *directions) {
    int from=ep.pos,goal=sg_quest(ep);
    for(int j=0;j<9;j++) targets[j]=-1;
    for(int j=0;j<8;j++) enemy[j]=-1;
    int seen=0;
    if(goal>=0 && ep.dist(goal,from)) {
        targets[1]=goal;
#ifdef SIMPLER_TIMES
        ep.m[M_quest_seen]=1;
#else // SIMPLER_TIMES
        if(SG_MISSION<=5 || ep.visible(SG_OBJECTIVE)) ep.m[M_quest_seen]=1;
#endif // SIMPLER_TIMES
    }
    #pragma unroll 1
    for(int w=0;w<SG_WORDS;w++) {
        u64 choices=ep.visible_candidates(w);
        #pragma unroll 1
        for(;choices;choices&=choices-1) {
            int g=64*w+__ffsll(choices)-1;
            if((g>=RUIN_FIRST && g<SG_FIRST) || !ep.hostile(g,1) || !ep.visible(g)) continue;
            int tile=ep.at[g];
            if(tile==from) continue;
            int j=sg_facing(from,tile);
            seen|=bit(j);
            if(enemy[j]<0 || sg_gap(from,tile)<sg_gap(from,ep.at[enemy[j]])) enemy[j]=g;
            targets[2]=sg_near(from,tile,targets[2]);
        }
    }
    *directions=seen;
    for(int j=0;j<N_BAGS;j++) if(!(ep.picked[j>>5]&(1u<<(j&31))) && ep.scouted(sg_chest[j]))
        targets[3]=sg_near(from,sg_chest[j],targets[3]);
    int best=999;
    for(int f=0;f<SG_FORTS;f++) {
        int tile=sg_fgate[f],d=sg_gap(tile,from);
        // A visibly empty capital no longer has a target in the enemy menu.
        if(f<SG_CAPS && (ep.exists(SG_FIELDS+f) || !ep.sees(tile))) continue;
        if(d && ep.scouted(tile) && ep.owner(f)!=1 && d<best) {targets[4]=tile;best=d;}
    }
    for(int j=0;j<SALT_RUINS;j++) {
        int tile=sg_entrance[j],d=sg_gap(tile,from);
        if(ep.scouted(tile) && !(ep.closed&bit(j)) && ep.exists(RUIN_FIRST+j) && d<best) {
            targets[4]=SG_VAULT+j;best=d;
        }
    }
    if(from!=HOME) targets[5]=HOME;
    best=999;
    for(int i=0;i<SG_SHOPS;i++) {
        int tile=sg_site[i],d=sg_gap(tile,from);
        if(ep.scouted(tile) && d<best && sg_shop[from]!=i+1) {targets[6]=SG_SHOP+i;best=d;}
    }
    targets[7]=p.alive()?0:-1;
    int valid=0;
    for(int i=1;i<=7;i++) if(targets[i]>=0) valid|=bit(i-1);
    int ctx=int(!p.alive() || p.wounded()>=2)+2*int(p.load>=2)+4*(p.level()>=3)+
            8*int(ep.settlement())+16*int(ep.selected!=0)+32*int(ep.selected==1 || ep.stage || ep.heroes[0].quest);
#ifdef SIMPLER_CAPITAL
    // The single Duke has no scripted stages. Reuse that bit in the policy.
    if(ep.assault_ready()) ctx|=32;
#endif // SIMPLER_CAPITAL
    return GOAL_ID+valid+128*ctx;
}
D int sg_contact(const Episode &ep,int tile) {
    int enemy=ep.ahead(tile,1);
    return enemy>=0?enemy:sg_zone(ep,ep.pos,tile,1);
}
D int sg_danger(const Episode &ep,int tile) {
    int enemy=sg_contact(ep,tile);
    if(enemy>=0 && ep.visible(enemy)) return enemy;
    return sg_entry_enemy(ep,sg_control[ep.selected],tile,1,true);
}
D int sg_direct(const Episode &ep,const Party &p,int mp) {
    int choices=0;
    for(int q=ep.walk(ep.pos);q;q&=q-1) {
        int d=first(q),tile=ep.pos+delta[d];
        if(!sg_known_pass(ep,tile)) continue;
        if(sg_stride(p,ep.enchantments,tile)<=mp) choices|=bit(d);
        else if(mp>0) {
            // A visible attack is legal even on the last movement point.
            // The mask must not give away an unseen enemy.
            int enemy=sg_contact(ep,tile);
            if(enemy>=0 && ep.visible(enemy)) choices|=bit(d);
        }
    }
    return choices;
}
D int sg_center(int target) {
    if(target<NCELLS) return target;
    if(target<SG_VAULT) return sg_waypoint[target-SG_ZONE];
    if(target<SG_SHOP) return sg_entrance[target-SG_VAULT];
    return sg_site[target-SG_SHOP];
}
// Build a legal route only after PPO names a destination. Use the cached
// distance field if the entire path is already charted. Never follow a
// partially discovered shortest path through an unseen obstacle or unit.
SG_FN int sg_navigate(const Episode &ep,int target,sg_word *route) {
    int origin=ep.pos,center=sg_center(target);
    int at=origin,d=ep.dist(target,at);
    if(!d) return 0;
    if(d==1 && target<NCELLS && !sg_known_pass(ep,target)) return 0;
    if(d<255) {
        int n=0;
        #pragma unroll 1
        for(;n<d;n++) {
            int dir=sg_next_step(ep,target,at,false);
            int next=dir<8 ? at+delta[dir] : -1;
            if(next<0 || !sg_known_pass(ep,next)) {
                next=-1;
                for(int q=ep.walk(at);q;q&=q-1) {
                    int t=at+delta[first(q)];
                    if(ep.dist(target,t)!=d-n-1 || !sg_known_pass(ep,t)) continue;
                    next=t;break;
                }
            }
            if(next<0) break;
            at=next;
            if(n<48) route[n]=next;
        }
        if(n==d) return min(d,48);
    }
    // A disconnected revealed area or an occupied gate can require a
    // detour. The local search uses known tiles, never a hidden shortcut.
    // The parent chain cannot repeat a tile. The old one-step fallback
    // could cycle around a three-cell triangle until all MP were spent.
    constexpr int limit=96;
    sg_word tiles[limit],score[limit];
    sg_byte parent[limit],cost[limit];
    u32 visited[32]={},open[3]={1,0,0};
    tiles[0]=origin;score[0]=0;parent[0]=0;cost[0]=0;
    visited[(origin/SALT_SIZE)&31]=1u<<((origin%SALT_SIZE)&31);
    int count=1,best=0;
    int near=4*sg_gap(origin,center)+abs(origin%SALT_SIZE-center%SALT_SIZE)+abs(origin/SALT_SIZE-center/SALT_SIZE);
    #pragma unroll 1
    while(count<limit) {
        int j=-1,value=65536;
        #pragma unroll
        for(int w=0;w<3;w++) {
            #pragma unroll 1
            for(u32 bits=open[w];bits;bits&=bits-1) {
                int k=w*32+__ffs(bits)-1;
                if(score[k]<value) {value=score[k];j=k;}
            }
        }
        if(j<0) break;
        open[j>>5]&=~(1u<<(j&31));
        if(cost[j]>=15) continue;
        #pragma unroll 1
        for(int q=ep.walk(tiles[j]);q && count<limit;q&=q-1) {
            int tile=tiles[j]+delta[first(q)],r=tile/SALT_SIZE,c=tile%SALT_SIZE;
            u32 mask=1u<<(c&31);
            if(visited[r&31]&mask) continue;
            visited[r&31]|=mask;
            if(!sg_known_pass(ep,tile)) continue;
            int k=count++,dx=abs(c-center%SALT_SIZE),dy=abs(r-center/SALT_SIZE);
            tiles[k]=tile;parent[k]=j;cost[k]=cost[j]+1;
            if(tile==target || (target>=NCELLS && !ep.dist(target,tile))) {
                best=k;count=limit;break;
            }
            int h=max(dx,dy),remaining=4*h+dx+dy;
            score[k]=256*(cost[k]+h)+dx+dy;
            open[k>>5]|=1u<<(k&31);
            if(remaining<near) {near=remaining;best=k;}
        }
    }
    int n=cost[best];
    for(int k=best;k;k=parent[k]) route[cost[k]-1]=tiles[k];
    return n;
}
template<bool learn>
SG_FN void sg_market(Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    int sh=sg_shop[ep.pos]-1;
    if(sh<0 || !p.alive()) return;
    int type=sg_kind[sh];
    if(type==4) return; // the regular service menu covers the trainer
    if(type==1) autosell(p,ep);
#ifdef SIMPLER_TIMES
    // At most eight products plus skip per decision. Advance to the next
    // page on skip or when the current page has no affordable stock.
    int left=sg_offsets[sh],end=min(left+8,sg_offsets[sh+1]);
#else // SIMPLER_TIMES
    int left=sg_offsets[sh],end=sg_offsets[sh+1];
#endif // SIMPLER_TIMES
    #pragma unroll 1
    while(!ep.done()) {
        int mask=0;
        for(int j=left;j<end;j++) {
            int cost=purchase_price(p,sg_product[3*j]),stock=sg_product[3*j+1],item=sg_product[3*j+2];
            if(p.gold<cost || ep.sold[j]>=stock) continue;
            if(type==2 && (ep.learned&bit(item))) continue;
            if(type==3 && (unit_size[item]>p.vacant() || !recruit_squares(p,item))) continue;
            if(type==1) {
                int token=item+ep.sold[j];bool room=true;
                for(int q=0;q<24;q++) if(sg_loot[token*26+2+q] && p.count(q)>=(q<4?255:15)) room=false;
                if(!room) continue;
            }
            mask|=bit(j-left);
        }
#ifdef SIMPLER_TIMES
        int row=sg_product_row[left];
#ifdef CUDA_PROFILE
        int choice_id=mask?agent.step->draw(left,r,MARKET,1+2*mask)-1:-1;
        ep.moves+=mask!=0;
#else // CUDA_PROFILE
        int choice_id=mask?choice<learn>(agent,r,ep,row+mask,-1)-1:-1;
#endif // CUDA_PROFILE
        if(choice_id<0) {
            if(end>=sg_offsets[sh+1]) return;
            left=end;end=min(left+8,sg_offsets[sh+1]);
            continue;
        }
#else // SIMPLER_TIMES
        if(!mask) return;
        int choice_id=choice<learn>(agent,r,ep,4352+256*(type-1)+mask,-1)-1;
        if(choice_id<0) return;
#endif // SIMPLER_TIMES
        int j=left+choice_id,cost=purchase_price(p,sg_product[3*j]),item=sg_product[3*j+2];
        p.gold-=cost;ep.m[M_spent]+=cost;
        if(type==1) {
            sg_treasure(p,ep,item+ep.sold[j],mp);
            ++ep.m[M_buy_equipment];
        } else if(type==2) {
            ep.learned|=bit(item);
            ++ep.m[M_bought_spells];
            ++ep.m[M_event_learned_0+item];
        } else {
            p.place(first(recruit_squares(p,item)),item,unit_hp[item]);
            p.load+=unit_size[item];
            ++ep.m[M_hires];
        }
        ++ep.sold[j];
        ++ep.m[M_purchases];
        ep.record(p,78,j,cost,sh);
    }
}
// A choice refers to a formation square, never to the compact army index.
// The Duke keeps the selected fighter's HP and XP. Taking the last defender
// vacates the garrison without defeating it or changing the town owner.
D int sg_take_dest(const Party &p,int k,int slot) {
    if(!k || k==SALT_GUARD || unit_size[k]>p.vacant()) return -1;
    int empty=63&~(p.occupied()|(p.large()<<3));
    if(unit_size[k]==2) empty&=(empty>>3)&7;
    int row=empty&(slot<3?7:56);
    return empty&bit(slot)?slot:first(row?row:empty);
}
D int sg_reserve_at(const Episode &ep,const Party &p) {
    if(ep.selected || p.identity!=SG_DUKE || ep.defending || ep.automatic ||
       !p.alive() || p.vacant()<=0 || !ep.control(SG_DUKE) || ep.at[SG_DUKE]!=ep.pos) return -1;
    int f=sg_fort[ep.pos]-1;
    if(f<0 || ep.owner(f)!=1) return -1;
    int g=SG_FIELDS+f;
    return ep.at[g]==ep.pos?g:-1;
}
D bool sg_takeable(const Episode &ep,const Party &p,int g,int j) {
    int s=sg_lane(ep,g,j);
    if(!lane(ep.health(g),j) || (g<SG_FIELDS+SG_CAPS && s==sg_data(g,7))) return false;
    return sg_take_dest(p,lane(ep.roster(g),j),s)>=0;
}
D int sg_take_mask(const Episode &ep,const Party &p) {
    int g=sg_reserve_at(ep,p),mask=0;
    if(g<0) return 0;
    for(int j=0;j<6;j++) if(sg_takeable(ep,p,g,j)) mask|=bit(sg_lane(ep,g,j));
    return mask;
}
SG_FN bool sg_take(Episode &ep,Party &p,int s) {
    int g=sg_reserve_at(ep,p);
    if(g<0 || unsigned(s)>=6) return false;
    for(int j=0;j<6;j++) if(sg_lane(ep,g,j)==s && sg_takeable(ep,p,g,j)) {
        int k=lane(ep.roster(g),j),dest=sg_take_dest(p,k,s);
        p.place(dest,k,lane(ep.health(g),j),ep.army_xp[6*g+j]);
        p.load+=unit_size[k];
        ep.peak[0]=ep.peak_load=max(ep.peak_load,p.load);
        ep.army_xp[6*g+j]=0;
        ep.troops[g]=put(ep.troops[g],j,0,10);
        ep.formation_bits[g]=int(put(ep.formation_bits[g],j,0,4));
        ep.set_health(g,put(ep.health(g),j,0,10));
        if(!ep.health(g)) {
            ep.place(g,-1);
            ep.cursed[g>>6]&=~flag64(g&63);
            sg_empty_guard(ep,g);
        }
        ++ep.m[M_duke_transfers];
        ep.record(p,89,g,k,s|(dest<<8));
        return true;
    }
    return false;
}
template<bool learn>
SG_FN void sg_withdraw(Party &p,Agent &agent,Random &r,Episode &ep) {
    #pragma unroll 1
    while(!ep.done()) {
        int mask=sg_take_mask(ep,p);
        if(!mask) return;
        int context=min(4,p.vacant())-1+4*int(sg_fort[ep.pos]<=SG_CAPS);
        int a=choice<learn>(agent,r,ep,5632+mask+64*context,-1);
        if(!a) return;
        if(!sg_take(ep,p,a-1)) {++ep.m[M_illegal];return;}
    }
}
template<bool learn>
SG_FN void sg_garrison(Party &p,Agent &agent,Random &r,Episode &ep) {
    int f=sg_fort[ep.pos]-1;
    if(f<SG_CAPS || ep.owner(f)!=1) return;
    int g=SG_FIELDS+f;
    sg_empty_guard(ep,g);
    int cap=sg_guard_capacity(ep,f);
    int available=0;
    for(int j=0;j<5;j++) if(p.gold>=price[j] && (j!=3 || p.shrine) &&
       sg_room(ep,g,offer[j],cap)>=0) available|=bit(j);
    if(!available || ep.done()) return;
    int pick=choice<learn>(agent,r,ep,5120+available+256*int(ep.exists(g)),-1)-1;
    if(pick>=0 && sg_grow_army(ep,g,offer[pick],sg_room(ep,g,offer[pick],cap))) {
        p.gold-=price[pick];ep.m[M_spent]+=price[pick];
        ++ep.m[M_fort_hires];
#ifdef TOWN_FOCUS
        if(SG_GOALS&bit(f)) ++ep.m[M_target_hires];
#endif // TOWN_FOCUS
    }
}
#ifdef SALT_EXPLORATION
// Reward and diagnostics only. None of these distances enter the policy
// input, route planner, availability checks or the choice of movement.
// Each leg has its own minimum. Revisiting a tile yields no further credit.
D int sg_salt_advance(Episode &ep) {
    int phase=ep.stage?2:int((ep.heroes[0].quest&1)!=0);
    int target=phase==0?SG_VAULT+SG_KEY:SG_ZONE+(phase==1?SG_MARKER:SG_END);
    int d=ep.dist(target,ep.pos);
    if(!phase) ep.nearest=min(ep.nearest,d);
    if(phase!=ep.salt_phase || ep.salt_best==255) {
        ep.salt_phase=phase;ep.salt_best=d;ep.salt_active=ep.day();
        return 0;
    }
    int gain=max(0,ep.salt_best-d);
    if(gain) {
        ep.salt_best=d;ep.salt_active=ep.day();
#ifdef SALT_CLEARING
        // Slots 4 and 5 reward field victories instead of early scouting.
#else // SALT_CLEARING
        if(!phase && d<=40) ep.mark(4,10);
        if(!phase && d<=20) ep.mark(5,18);
#endif // SALT_CLEARING
    }
    return gain;
}
#ifdef SALT_CLEARING
D int sg_salt_travel_reward(const Episode &ep,int gain,int explored) {
    int progress=(ep.salt_phase>0 || ep.salt_cleared>=8)?64*gain:0;
    return min(1024,progress+min(36,explored/2));
}
#endif // SALT_CLEARING
#endif // SALT_EXPLORATION
D void sg_objective_progress(Episode &ep) {
#ifdef SIMPLER_CAPITAL
    if(ep.visible(MIZRAEL)) ep.m[M_quest_seen]=1;
    if(!ep.assault_ready()) return;
    // Distance is a training signal only. Never supply an uncharted gate
    // to the policy, navigator, manual moves or target menu.
    int distance=ep.dist(EMPIRE_GATE,ep.pos);
    if(distance<=18) ep.mark(6,SG_APPROACH_18);
    if(distance<=10) ep.mark(7,SG_APPROACH_10);
    if(distance<=5) ep.mark(8,SG_APPROACH_5);
    if(distance<=1) ep.mark(9,SG_APPROACH_1);
    if(ep.visible(MIZRAEL)) ep.mark(2,SG_SIGHT_PAY);
    if(ep.scouted(EMPIRE_GATE)) ep.nearest=min(ep.nearest,distance);
    return;
#endif // SIMPLER_CAPITAL
    int g=sg_control[ep.selected];
    if(SG_MISSION<=3 && g!=SG_OBJECTIVE) return;
#ifdef TOWN_FINISH
    // A once-only training signal. Neither the distance field nor the
    // uncharted gate enters the policy, legal masks or path selection.
    if(__popc(SG_GOALS&ep.posts)==2) {
        int f=first(SG_GOALS&~ep.posts);
        int j=f==sg_opening[0]?0:f==sg_opening[1]?1:2;
        if(!ep.m[M_target_unique_0+j]) {
            int gate=sg_fgate[f],d=ep.dist(gate,ep.pos);
            if(d<=26) ep.mark(15,150);
            if(d<=19) ep.mark(16,300);
            if(d<=12) ep.mark(17,480);
            if(ep.scouted(gate)) {
                ep.mark(18,800);
                if(sg_gap(gate,ep.pos)<=1) ep.mark(19,1200);
            }
        }
    }
#endif // TOWN_FINISH
    // Discovering each *actual* gate is separate from holding one, two
    // or three towns. No credit for hidden coordinates or repeat visits.
#ifdef TOWN_FOCUS
    for(int j=0;j<3;j++) {
        int f=sg_opening[j],gate=sg_fgate[f];
        if(!ep.scouted(gate)) continue;
        ep.mark(j==0?0:3+j,28);
        if(ep.owner(f)!=1 && sg_gap(gate,ep.pos)<=1) ep.mark(6+j,24);
    }
#else // TOWN_FOCUS
#ifdef SIMPLER_TIMES
    if(SG_GOALS)
        for(int j=0;j<__popc(SG_GOALS);j++)
#else // SIMPLER_TIMES
    if(SG_MISSION==5)
        for(int j=0;j<3;j++)
#endif // SIMPLER_TIMES
            if(ep.scouted(sg_fgate[sg_opening[j]])) ep.mark(j==0?0:3+j,28);
#endif // TOWN_FOCUS
    int goal=sg_quest(ep);
    if(goal<0) return;
    int d=ep.dist(goal,ep.pos);
#ifdef SALT_EXPLORATION
    if(!ep.stage && !(ep.heroes[0].quest&1)) ep.nearest=min(ep.nearest,d);
#else // SALT_EXPLORATION
    ep.nearest=min(ep.nearest,d);
#endif // SALT_EXPLORATION
    if(SG_MISSION<=3 && ep.control(g)) {
        if(d<=32) ep.mark(0,20);
        if(d<=20) ep.mark(1,35);
        if(d<=12) ep.mark(2,55);
        if(d<=6) ep.mark(3,85);
    }
#ifdef SALT_CLEARING
    if(!ep.stage && !ep.heroes[0].quest && ep.salt_cleared>=8 && d<6) ep.mark(0,22);
#else // SALT_CLEARING
    if(SG_MISSION==4 && !ep.stage && !ep.heroes[0].quest && d<6) ep.mark(0,45);
#endif // SALT_CLEARING
    if(SG_MISSION==4 && !ep.stage && ep.heroes[0].quest && d<10) ep.mark(2,70);
    if(SG_MISSION==7 && d<3 && goal>=NCELLS) ep.mark(0,35);
    if(SG_MISSION>=6 && ep.visible(SG_OBJECTIVE)) {ep.m[M_quest_seen]=1;ep.mark(2,50);}
}
// A route step and a manual direction use the same attack and entry rules.
// Return true only if the party actually reached the next tile.
template<bool learn>
D bool sg_step(Episode &ep,Party &p,Agent &agent,Random &r,int tile) {
    int i=ep.selected,g=sg_control[i],&mp=ep.mp[i];
    if(mp<=0 || ep.done()) return false;
    int contact=sg_contact(ep,tile);
#ifdef SIMPLER_CAPITAL
    if(tile==EMPIRE_GATE && !ep.assault_ready() && (contact<0 || contact==MIZRAEL)) return false;
#endif // SIMPLER_CAPITAL
    if(contact>=0) {
        // Attacking a stack or crossing its zone leaves the party in place.
        sg_engage<learn>(ep,agent,r,contact,false);
        return false;
    }
    int ground=ground_spell(tile,p)&~ep.declined_terrain;
    if(ground && (ep.learned&ground))
        magic_window<learn>(p,agent,r,ep,TERRAIN_MAGIC,-1,mp,ground);
    int cost=sg_stride(p,ep.enchantments,tile);
    if(cost>mp || ep.done()) {mp=0;return false;}
    if(ep.field(tile)>=0) return false;
    int oldpos=ep.pos;
    // A visible target can be prepared for while still on the previous
    // cell. After committing the step there is no spell or loot window.
    if(ep.learned) {
        int seen=sg_entry_enemy(ep,g,tile,1,true);
        if(seen>=0) {
            sg_engage<learn>(ep,agent,r,seen,false,true);
            if(ep.done() || !ep.control(g) || ep.at[g]!=oldpos || mp<cost || !ep.exists(seen)) return false;
        }
    }
    mp-=cost;
    ep.place(g,tile);sg_look(ep,i);
#ifdef TRADE_TRAIN
    if(trainer_access[tile] && !trainer_access[oldpos]) ++ep.m[M_trainer_visits];
#endif // TRADE_TRAIN
    ++ep.m[M_walks];ep.m[M_walk_mp]+=cost;
    ep.note(87,oldpos,tile,u32(mp)|(u64(cost)<<32));
    int fort=sg_fort[tile]-1;
    if(fort>=0 && ep.owner(fort)!=1) sg_capture(ep,fort,1,g);
    int defender=sg_entry_enemy(ep,g,tile,1);
    if(defender>=0) {
        sg_engage<learn>(ep,agent,r,defender,false,false,true);
        if(!ep.done() && ep.control(g) && ep.at[g]==tile) sg_enter(ep,g);
        return false;
    }
    sg_collect(p,ep,mp);
    sg_enter(ep,g);
    return true;
}
template<bool learn>
SG_FN void sg_travel(Episode &ep,Party &p,Agent &agent,Random &r) {
    int i=ep.selected,g=sg_control[i],&mp=ep.mp[i];
#ifdef CUDA_PROFILE
    int entrance=-1,direction=-1;
    int mask=agent.step->travel_options(p,direction,entrance);
    int d=agent.step->planned<0?agent.step->draw(mask,r,TRAVEL_ONE,mask|256):agent.step->planned;
    ++ep.moves;
    ++ep.m[M_goals];
    if(d==8) {++ep.rests;mp=0;ep.note(2,g);return;}
    ++ep.m[M_manual_moves];
    if(d==direction) {sg_engage<learn>(ep,agent,r,entrance,false);return;}
    if(sg_step<learn>(ep,p,agent,r,ep.pos+delta[d]) && !ep.done() && ep.control(g))
        sg_objective_progress(ep);
#else // CUDA_PROFILE
    int targets[9],foe[8],sectors=0;
    int row=sg_menu(ep,p,targets,foe,&sectors);
    int action=sg_decision<learn>(agent,r,ep,p,row,-4,targets);
#ifdef TOWN_FOCUS
    ep.m[M_target_offered]+=targets[1]>=0;
#endif // TOWN_FOCUS
    ++ep.m[M_goals];++ep.m[M_route_0+action];
    if(action==0 || ep.done()) {++ep.rests;mp=0;ep.note(2,g);return;}
    int goal=targets[action];
    if(action==8) {
        int mask=sg_direct(ep,p,mp);
        if(!mask) {mp=0;return;}
        int ctx=min(3,p.wounded())+4*int(i!=0);
        for(int j=0;j<8;j++) targets[j]=ep.pos+delta[j];
        int d=sg_decision<learn>(agent,r,ep,p,mask+256*ctx,-1,targets);
        if(d>=8) {mp=0;return;}
        goal=ep.pos+delta[d];
        ++ep.m[M_manual_moves];
    } else if(action==7) {
        int front[9],mask=sg_frontier(ep,front);front[8]=-1;
        if(!mask) {mp=0;return;}
        int ctx=(i!=0)+2*(ep.pos/SALT_SIZE>=SALT_SIZE/2)+4*(ep.pos%SALT_SIZE>=SALT_SIZE/2);
#ifdef TOWN_FINISH
        // Keep the learned opening. After the first pair use a distinct
        // policy for the very same visible frontier and eight directions.
        if(ep.m[M_quest_city_peak]>=2) ctx+=8;
#endif // TOWN_FINISH
        int pick=sg_decision<learn>(agent,r,ep,p,LANDMARK_ID+4096+mask+256*ctx,-1,front);
        goal=front[pick];
    } else if(action==2) {
        int enemy=ep.ahead(goal,1);
        if(sectors&(sectors-1)) {
            for(int j=0;j<8;j++) targets[j+1]=foe[j]<0?-1:ep.at[foe[j]];
            int index=sg_decision<learn>(agent,r,ep,p,LANDMARK_ID+2048+sectors+
                  256*(int(i!=0)+2*int(p.wounded()>=2)+4*int(p.load>1)),-1,targets)-1;
            if(index>=0) {
                enemy=foe[index];goal=ep.at[enemy];
                ++ep.m[M_manual_targets];
            }
        }
        if(!ep.done() && ep.learned && ep.hostile(enemy,1) && sg_gap(ep.pos,goal)>1) {
            sg_engage<learn>(ep,agent,r,enemy,false,true);
            if(!ep.exists(enemy) || ep.frozen(enemy)) return;
        }
    }
    if(goal<0 || ep.done()) return;
    int prior=ep.m[M_explored],iterations=0,previous_events=ep.scenarios;
    ep.note(59,action,goal,mp);
    sg_word route[48];
    int length=action==8?1:sg_navigate(ep,goal,route);
    if(action==8) route[0]=goal;
    #pragma unroll 1
    while(mp>0 && !ep.done() && iterations++<48) {
        if(!ep.dist(goal,ep.pos)) {
            if(goal>=SG_VAULT && goal<SG_SHOP) {
                int enc=RUIN_FIRST+goal-SG_VAULT;
                if(ep.visible(enc) && ep.hostile(enc,1)) sg_engage<learn>(ep,agent,r,enc,false);
                else mp=0;
            } else if(iterations==1) mp=0;
            break;
        }
        if(iterations>length) {
            if(!length) mp=0;
            break;
        }
        int tile=route[iterations-1];
        if(!sg_step<learn>(ep,p,agent,r,tile) || ep.done() || !ep.control(g)) break;
        sg_objective_progress(ep);
        if(ep.queue || ep.scenarios!=previous_events || sg_fort[tile] || action==8 ||
            (action==6 && sg_shop[tile]) || (action==3 && (ep.picked[0] || ep.picked[1] || ep.picked[2]) &&
                sg_gap(tile,goal)<=1)) break;
        if(action==2 && ep.field(goal)<0 && !sg_fort[goal]) break;
    }
#ifdef SALT_EXPLORATION
    int gain=sg_salt_advance(ep);
#ifdef SALT_CLEARING
    if(learn && !ep.done()) agent.reward(sg_salt_travel_reward(ep,gain,ep.m[M_explored]-prior));
#else // SALT_CLEARING
    if(learn && !ep.done()) agent.reward(min(1536,256*gain+4*(ep.m[M_explored]-prior)));
#endif // SALT_CLEARING
#else // SALT_EXPLORATION
    if(learn && !ep.done()) agent.reward(min(36,(ep.m[M_explored]-prior)/2));
#endif // SALT_EXPLORATION
#endif // CUDA_PROFILE
}
