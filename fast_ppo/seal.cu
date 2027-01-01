// S100. A destination is a navigation choice, not a preselected build,
// route or tactic. All contacts use March's ordinary tactical policy.
enum SealAction { REST, QUEST, ARMY, CHEST, TOWN, RETURN, TRADE, RUIN, STEP };

#include "wild_routes.cuh"

// Use displacements for selection, not an all-map distance oracle. Resolve
// the actual route on charted terrain only, after the policy has chosen.
D int seal_nearest(const Episode &ep,u64 candidates,bool field=false) {
    int best=255,target=-1;
    #pragma unroll 1
    for(u64 q=candidates;q;q&=q-1) {
        int g=__ffsll(q)-1,point=ep.location(g);
        if(ep.is_ruin(g) || (field && salt_fort[point])) continue;
        int d=clan_range(point,ep.pos);
        if(d && d<best) {best=d;target=point;}
    }
    return target;
}
D int salt_target(int a,const Party &p,const Episode &ep) {
    if(a==QUEST) return p.alive() && ep.visible(SEAL_GYMNER)?ep.location(SEAL_GYMNER):-1;
    if(a==ARMY) return seal_nearest(ep,ep.armies_visible(),true);
    int target=-1,best=255;
    if(a==CHEST) {
        #pragma unroll 1
        for(int q=int(ep.notebook)&((1<<N_BAGS)-1);q;q&=q-1) {
            int at=salt_chest[first(q)],dist=clan_range(at,ep.pos);
            if(dist<best) {best=dist;target=at;}
        }
    } else if(a==TOWN || a==RETURN) {
        if(a==RETURN) {target=HOME;best=clan_range(HOME,ep.pos);}
        for(int i=0;i<N_TOWNS;i++) if(ep.owned(i)==(a==RETURN) && (ep.notebook&flag64(Episode::FORT_BIT+i))) {
            int dist=clan_range(city_gate[i],ep.pos);
            if(dist && dist<best) {best=dist;target=city_gate[i];}
        }
    } else if(a==RUIN || a==TRADE) {
        int lo=a==RUIN?0:SALT_RUINS,hi=a==RUIN?SALT_RUINS:SALT_GATE;
        for(int i=lo;i<hi;i++) {
            if(!ep.site_known(i)) continue;
            if(a==TRADE && (salt_shop[ep.pos]==i-SALT_RUINS+1 ||
               (i==SALT_RUINS+1 && (ep.learned&YOLAN_MASK)==YOLAN_MASK))) continue;
            int dist=clan_range(seal_site_pos[i],ep.pos);
            if(dist<best) {best=dist;target=NCELLS+i;}
        }
    }
    return target;
}
D int seal_rod_target(const Episode &ep) {
    int target=-1,best=255;
    for(int q=ep.rods_visible();q;q&=q-1) {
        int at=ep.rod_at[first(q)],d=clan_range(at,ep.pos);
        if(d && d<best) {best=d;target=at;}
    }
    return target;
}
D int seal_menu(const Party &p,const Episode &ep,int *targets) {
    int severity=!p.alive()?3:min(2,p.wounded());
    targets[REST]=targets[STEP]=-1;
    targets[QUEST]=salt_target(QUEST,p,ep);
    targets[ARMY]=p.alive()?seal_nearest(ep,ep.armies_visible()):-1;
    if(p.alive() && targets[ARMY]<0) targets[ARMY]=seal_rod_target(ep);
    targets[CHEST]=salt_target(CHEST,p,ep);
    targets[TOWN]=p.alive()?salt_target(TOWN,p,ep):-1;
    targets[RETURN]=ep.settlement()?-1:salt_target(RETURN,p,ep);
    targets[TRADE]=p.alive()?salt_target(TRADE,p,ep):-1;
    targets[RUIN]=p.alive()?salt_target(RUIN,p,ep):-1;
    int mask=0;
    for(int i=1;i<=7;++i) if(targets[i]>=0) mask|=bit(i-1);
    int injury=p.live()!=p.occupied()?3:severity;
    int context=injury+4*(p.load>=3)+8*(ep.nights-ep.last_progress>=3)+16*ep.temple+32*(ep.nights+1>=SEAL_MARCH);
    return GOAL_ID+mask+128*context;
}
template<bool learn>
D int seal_destination(int a,int nearest,Party &p,Agent &agent,Random &r,Episode &ep) {
    if(a!=ARMY && a!=TRADE) return nearest;
    int pick[9]={-1,-1,-1,-1,-1,-1,-1,-1,-1};
    if(a==ARMY) {
        u64 seen=ep.armies_visible();
        pick[1]=seal_nearest(ep,seen&~SEAL_CLANS);
        pick[2]=seal_nearest(ep,seen&SEAL_CLANS&~flag64(MIZRAEL));
        if(seen&flag64(SEAL_MESSENGER)) pick[3]=ep.location(SEAL_MESSENGER);
        if(seen&flag64(MIZRAEL)) pick[4]=EMPIRE_GATE;
        pick[5]=seal_rod_target(ep);
    } else {
        for(int i=0;i<2;++i) if(ep.site_known(SALT_RUINS+i) && salt_shop[ep.pos]!=i+1 &&
                (!i || (ep.learned&YOLAN_MASK)!=YOLAN_MASK)) pick[i+1]=NCELLS+SALT_RUINS+i;
    }
    int mask=0;
    for(int i=1;i<=5;i++) if(pick[i]>=0 && pick[i]!=ep.pos) mask|=bit(i-1);
    if(!mask) return -1;
    if((mask&(mask-1))==0) return pick[first(mask)+1];
    return pick[nav_choose<learn>(agent,r,ep,p,(a==TRADE?4608:4352)+mask,-1,pick)];
}

// The eight compass sectors contain the nearest explored, walkable tile
// touching fog. The ninth action asks for the nearest such tile in any sector.
__device__ __noinline__ int seal_frontiers(const Episode &ep,int *targets) {
    int best[9],mask=0;
    for(int j=0;j<9;++j) {best[j]=255;targets[j]=-1;}
    constexpr u64 inside=(1ull<<(SALT_SIZE-1))-2;
    for(int y=1;y<SALT_SIZE-1;++y) {
        u64 row=ep.chart[y],unknown=~row&inside;
        u64 border=(unknown<<1)|(unknown>>1);
        if(y>1) border|=~ep.chart[y-1];
        if(y<SALT_SIZE-2) border|=~ep.chart[y+1];
        #pragma unroll 1
        for(u64 q=border&row&seal_walk[y];q;q&=q-1) {
            int x=__ffsll(q)-1,dy=y-ep.pos/SALT_SIZE,dx=x-ep.pos%SALT_SIZE;
            int d=max(abs(dx),abs(dy));
            if(!d) continue;
            int j=abs(dx)>2*abs(dy)?(dx<0?3:4):abs(dy)>2*abs(dx)?(dy<0?1:6):
                  (dy<0?0:5)+(dx>0?2:0);
            if(d<best[j]) {best[j]=d;targets[j]=y*SALT_SIZE+x;mask|=bit(j);}
            if(d<best[8]) {best[8]=d;targets[8]=y*SALT_SIZE+x;}
        }
    }
    return mask;
}

// Certify the canonical shortest path before using a cached step. When
// valid it is also the first shortest path on the explored subgraph.
D bool seal_cached_route(const Episode &ep,int target) {
    int at=ep.pos;
    #pragma unroll 1
    while(true) {
        int dir=salt_next[target*NCELLS+at];
        if(dir>=8) return dir==9;
        at+=delta[dir];
        if(!ep.explored(at)) return false;
        int fort=salt_fort[at]-1;
        if(!ep.eyes && fort>=0 && fort<=N_TOWNS && !ep.owned(fort)) return false;
    }
}
// Reverse breadth-first expansion, one machine word per row. Only used
// when the all-terrain cache would cut a corner through unknown cells.
__device__ __noinline__ int seal_chart_step(const Episode &ep,int target) {
    u64 wave[SALT_SIZE]={};
    int anchor=target<NCELLS?target:seal_site_pos[target-NCELLS];
    if(target<NCELLS) wave[target/SALT_SIZE]=flag64(target%SALT_SIZE);
    else for(int i=0;i<8;i++) {
        int at=anchor+delta[i];
        if(ep.explored(at) && salt_routes[(target-NCELLS)*NCELLS+at]==0)
            wave[at/SALT_SIZE]|=flag64(at%SALT_SIZE);
    }
    int y=ep.pos/SALT_SIZE;
    if(wave[y]&flag64(ep.pos%SALT_SIZE)) return 9;
    #pragma unroll 1
    for(int k=0;k<NCELLS;k++) {
        for(int q=salt_movable[ep.pos];q;q&=q-1) {
            int dir=first(q),dest=ep.pos+delta[dir];
            if(wave[dest/SALT_SIZE]&flag64(dest%SALT_SIZE)) return dir;
        }
        bool added=false;
        int lo=max(1,anchor/SALT_SIZE-k-2),hi=min(SALT_SIZE-2,anchor/SALT_SIZE+k+2);
        u64 prev=wave[lo-1];
        #pragma unroll 1
        for(int j=lo;j<=hi;++j) {
            u64 old=wave[j],around=prev|old|wave[j+1];
            u64 next=(around|(around<<1)|(around>>1))&ep.chart[j]&seal_walk[j];
            if(!ep.eyes) {
                for(int f=0;f<=N_TOWNS;++f) {
                    int at=f<N_TOWNS?city_gate[f]:EMPIRE_GATE;
                    if(!ep.owned(f) && j==at/SALT_SIZE) next&=~flag64(at%SALT_SIZE);
                }
            }
            added|=bool(next&~old);
            wave[j]=next;
            prev=old;
        }
        if(!added) break;
    }
    return 8;
}
template<bool learn>
D int seal_move(Party &p,Agent &agent,Episode &ep,int dir,int &mp) {
    int ruin=salt_entrance[8*ep.pos+dir]-1;
    if(ruin>=0) return RUIN_FIRST+ruin;
    int dest=ep.pos+delta[dir],enemy=salt_contact(ep,dest);
    if(enemy>=0) return enemy;
    bool held=false;
    enemy=salt_zone(ep,dest,held);
    if(held) {++ep.m[M_blocked_zones];return enemy;}
    int type=travel_terrain[dest],profile=p.alive()?(army[7]?0:(p.forestwalk()?2:1)):5;
    int charge=min(mp,tile_cost[4*profile+type]);
    mp-=charge;
    ep.pos=dest;
    ++ep.m[M_walks];
    ++ep.m[M_walk_plain+type];
    ep.m[M_walk_mp]+=charge;
    ep.m[M_walk_flying]+=profile==0;
    ep.m[M_zone_stops]+=enemy>=0;
    int before=ep.surveyed;
    if(p.alive()) ep.discover(dest);
    ep.check_gymner();
    int fresh=ep.surveyed-before;
    if(fresh) ep.last_progress=ep.nights;
    // No reward for moving towards the scenario's hidden target. A tile
    // pays only once, regardless of which friendly army discovered it.
    if(learn) agent.reward(2*fresh-4);
    int town=ep.city();
    if(town>=0 && !ep.owned(town) && p.alive()) salt_capture(p,ep,town,mp);
    EVENT(2,dir,mp);
    if(enemy<0) {
        int pickups=salt_pickup(p,ep,mp);
        if(learn && pickups) agent.reward(48*pickups);
        if(p.valuables && salt_shop[dest]==1) autosell(p,ep);
    }
    seal_triggers(p,ep);
    ep.check_gymner();
    return ep.lost?-1:enemy;
}

template<bool learn>
D int salt_route(Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    int targets[9];
    int row=seal_menu(p,ep,targets);
    bool can_quest=p.alive() && ep.visible(SEAL_GYMNER);
    ep.m[M_quest_offers]+=can_quest;
    ep.m[M_quest_errors]+=bool(legal[row]&bit(QUEST))!=can_quest;
    int a=nav_choose<learn>(agent,r,ep,p,row,-5,targets);
    ++ep.m[M_goals];
    ++ep.m[M_goal_0+a];
    if(a==REST) {
        if(learn) agent.reward(-min(60,mp));
        ++ep.rests;
        mp=0;
        return -1;
    }
    if(ep.capped()) return -1;
    int target=-1;
    if(a==STEP) {
        int valid=salt_directions(p,ep);
        int severity=!p.alive()?3:min(2,p.wounded());
        bool explore=p.alive() && ep.surveyed<SEAL_INTERIOR;
        int step_row=valid+256*(severity+4*int(explore)+8*int(ep.near_boss()));
        for(int j=0;j<8;++j) {
            int ruin=salt_entrance[8*ep.pos+j]-1;
            targets[j]=ruin<0?ep.pos+delta[j]:NCELLS+ruin;
        }
        targets[8]=-1;
        int dir=nav_choose<learn>(agent,r,ep,p,step_row,-2,targets);
        if(dir<8) return seal_move<learn>(p,agent,ep,dir,mp);
        if(!explore || ep.capped()) {++ep.rests;mp=0;return -1;}
        int sectors=seal_frontiers(ep,targets);
        if(!sectors) {++ep.rests;mp=0;return -1;}
        int side=nav_choose<learn>(agent,r,ep,p,4864+sectors,-1,targets);
        target=targets[side];
        ++ep.m[M_scout_orders];
    } else {
        target=seal_destination<learn>(a,targets[a],p,agent,r,ep);
    }
    if(a==QUEST && (!can_quest || target!=ep.location(SEAL_GYMNER))) {
        ++ep.m[M_quest_errors];
        return -1;
    }
    if(target<0) {if(learn) agent.reward(-64);mp=0;return -1;}
    if(ep.capped()) return -1;
    EVENT(50,a,target);
    bool cached=seal_cached_route(ep,target);
    #pragma unroll 1
    while(mp>0 && !ep.clear && !ep.lost) {
        // A newly discovered quest target interrupts the march. A lost
        // contact also cancels it, including a target selected via ARMY.
        if(can_quest!=bool(p.alive() && ep.visible(SEAL_GYMNER))) break;
        if(a==ARMY && !ep.sees(target)) break;
        int dir=cached?salt_next[target*NCELLS+ep.pos]:seal_chart_step(ep,target);
        if(dir==9) {
            if(target>=NCELLS && target<NCELLS+SALT_RUINS && ep.visible(RUIN_FIRST+target-NCELLS))
                return RUIN_FIRST+target-NCELLS;
            if(!salt_pickup(p,ep,mp) && !salt_shop[ep.pos] && a==CHEST) mp=0;
            break;
        }
        if(dir>=8) {mp=0;break;}
        ++ep.m[M_route_steps];
        u64 before=ep.opened;
        int fired=ep.fired;
        int g=seal_move<learn>(p,agent,ep,dir,mp);
        if(g>=0) return g;
        if(ep.opened!=before || ep.fired!=fired) break;
        if(ep.settlement() || (a!=TRADE && salt_shop[ep.pos])) break;
    }
    return -1;
}

D void salt_finish(Party &p,Episode &ep) {
    ep.m[M_explored]=ep.surveyed;
    ep.m[M_quest_episodes]=ep.m[M_goal_1]>0;
    ep.m[M_quest_win_episodes]=ep.clear && ep.m[M_goal_1]>0;
    ep.m[M_quest_win_orders]=ep.clear?ep.m[M_goal_1]:0;
    ep.survivors=__popc(p.live());
    for(int i=0;i<6;i++) {
        ep.hp_left+=p.life(i);
        if(i!=p.leader && unit_level[p.id(i)]>SEAL_BUILD) ++ep.m[M_low_tier_errors];
    }
    ep.m[M_won_days]=ep.clear*(ep.nights+1);
    ep.m[M_hero_levels]=p.level();
    ep.m[M_skill_pending]=max(0,p.level()-p.skill_level());
    ep.m[M_alive_leader]=p.alive();
    ep.m[M_guardian_hp]=ep.reserve.life(SALT_SLOT);
    ep.m[M_guardian_dead]=!ep.reserve.alive();
    ep.m[M_decision_limit]=ep.capped() && !ep.clear && !ep.lost;
    ep.m[M_day_limit]=ep.nights>=DAYS && !ep.clear && !ep.lost;
    ep.m[M_land_tiles]=ep.land.area;
    ep.m[M_foreign_tiles]=ep.land.foreign;
    ep.m[M_final_gold]=p.gold;
    ep.m[M_magic_active]=ep.m[M_spell_casts]!=0;
    ep.m[M_magic_wins]=ep.clear && ep.m[M_magic_active];
    ep.m[M_clans_treasury]=ep.ai_gold;
    ep.m[M_baroness_survived]=ep.bar_hp>0;
    ep.m[M_rod_held]=__popc(ep.land.ours);
    for(int k=0;k<6;k++) {
        ep.m[M_owned_gold+k]=__popc(ep.land.mines()&salt_mine_group[k]);
        ep.m[M_foreign_gold+k]=__popc(ep.land.enemy_mines()&salt_mine_group[k]);
    }
    for(int k=0;k<5;k++) ep.m[M_mana_infernal+k]=ep.mana[k];
    EVENT(17,ep.clear,ep.lost);
}

D int salt_next_defense(Party &p,Episode &ep) {
    ep.defending=!ep.pending;
    int &queue=ep.defending?ep.pending_fort:ep.pending;
    int bird=salt_mobile_index[SEAL_BIRD];
    int i=(queue&bit(bird))?bird:first(queue),g=salt_mover[i];
    queue&=~bit(i);
    ep.defense_town=ep.defending?ep.post_target[i]-1:-1;
    ep.post_target[i]=0;
    if(ep.defending) {
        int f=ep.defense_town;
        // A previous assault queued for this same turn may already have won.
        if(f>=0 && (!ep.owned(f) || !ep.towns[f].live())) {
            ep.defending=false;ep.defense_town=-1;ep.promises[i]=0;
            return -1;
        }
        Party &def=f>=0?ep.towns[f]:ep.reserve;
        def.built=p.built;
        ep.defender_armor=f>=0?city_rest[ep.town_level(f)]:50;
        ep.m[M_town_defenses]+=int(f>=0);
        ++ep.m[M_garrison_battles];
    } else {
        int city=ep.city();
        ep.defender_armor=ep.pos==HOME?50:(ep.owned(city)?city_rest[ep.town_level(city)]:0);
        ++ep.m[M_party_defenses];
        int n=ep.promises[i]-1;
        if(n==3 || n==7 || n==9) seal_party_spell(p,ep,n==7?30:15,n==9?S_DEATH:S_WATER);
    }
    EVENT(60,g,ep.defender_armor);
    return g;
}

template<bool learn>
D void salt_battle(int g,int summon,bool forced,Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    int rank=p.rank_moves(),before=ep.m[M_upgrades],tactics=ep.tactics;
    int xp_before=ep.m[M_xp],hp=ep.reserve.life(SALT_SLOT);
    if(!summon) {
        if(!forced) mp=max(0,mp-(p.moves()+1)/2);
        if(ep.fought.has(g)) ++ep.m[M_repeat_battles];
        else ep.fought.toggle(g);
    }
    if(g==SEAL_GYMNER) {
        if(!ep.contact_step) ep.contact_step=ep.moves+ep.tactics;
        ep.m[M_gymner_contact]=1;
        ++ep.m[M_gymner_battles];
    }
    int f=ep.defense_town;
    Party &active=ep.defending?(f>=0?ep.towns[f]:ep.reserve):p;
#ifdef RECORD_MARCH
    ep.entry_hurt=active.wounded();
#endif
    int outcome=battle<learn>(g,active,agent,r,ep,summon);
    if(g==SEAL_GYMNER) {
        int left=0;
        if(outcome!=1) for(int i=0;i<6;i++) left+=lane(ep.health(g),i);
        ep.gymner_damage=max(ep.gymner_damage,ep.gymner_hp-left);
    }
    if(ep.defending) {
        ep.m[M_garrison_decisions]+=ep.tactics-tactics;
        ep.m[M_defender_damage]+=max(0,hp-ep.reserve.life(SALT_SLOT));
        ep.m[M_garrison_wins]+=outcome==1;
    } else ep.m[M_party_defense_wins]+=forced && outcome==1;
    if(outcome==1) {
        salt_victory(g,p,ep,mp,summon!=0 || ep.defending);
        int xp=ep.m[M_xp]-xp_before,promotions=ep.m[M_upgrades]-before;
        if(!ep.defending && !summon) {
            ep.m[M_party_battle_xp]+=xp;
            ep.m[M_party_promotions]+=promotions;
        }
        if(learn) agent.reward(ep.defending?32:(summon?112:264+min(400,xp)+240*min(3,promotions)));
    } else if(ep.defending && f>=0 && (outcome==-1 || outcome==0)) {
        for(int s=0;s<6;s++) active.place(s,0,0);
        active.load=0;
        ++ep.m[M_town_losses];
        clan_capture(ep,p,f);
    } else if(!summon && (outcome==-1 || (ep.defending && outcome==0))) {
        ep.lost=1;
        ++ep.m[M_loss_0+g];
        ep.m[M_capital_losses]=ep.defending;
    } else if(!summon && !ep.capped()) {
        if(learn) agent.reward(-160);
        if(!forced) mp=0;
    }
    if(forced) {
        ep.cursed[0]&=~flag64(g);
        ep.promises[salt_mobile_index[g]]=0;
        if(g==SEAL_BIRD) seal_remove(ep,g);
    }
    EVENT(61,g,outcome);
    ep.defense_town=-1;
    ep.defender_armor=0;
    ep.defending=false;
    ep.refresh_sight(p);
    if(!summon && !ep.lost && !forced) {
        int gain=max(0,p.rank_moves()-rank);
        ep.m[M_rank_mp]+=gain;
        mp=min(p.moves(),mp+gain);
    }
}

#include "campaign_play.cuh"
