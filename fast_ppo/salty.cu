// S103. The actor clicks a destination or chooses a single direction.
// Each step on a click route uses the same AP, ZOC and event resolver.
enum SaltAction { REST, QUEST, ARMY, CHEST, TOWN, RETURN, TRADE, RUIN, STEP };

D int salt_target(int a,const Party &p,const Episode &ep) {
    if(a==QUEST) return NCELLS+(ep.key?SALT_GATE:SALT_KEY-RUIN_FIRST);
    int target=-1,best=255;
    if(a==CHEST) {
        #pragma unroll 1
        for(int i=0;i<N_BAGS;i++) if(!(ep.opened&flag64(i))) {
            int dist=salt_dist(salt_chest[i],ep.pos);
            if(dist<best) {best=dist;target=salt_chest[i];}
        }
    } else if(a==ARMY) {
        return salt_nearest_army(ep);
    } else if(a==TOWN || a==RETURN) {
        if(a==RETURN) {target=HOME;best=salt_dist(HOME,ep.pos);}
        #pragma unroll 1
        for(int i=0;i<N_TOWNS;i++) if(ep.owned(i)==(a==RETURN)) {
            int dist=salt_dist(city_gate[i],ep.pos);
            if(dist<best) {best=dist;target=city_gate[i];}
        }
    } else if(a==RUIN || a==TRADE) {
        int lo=a==RUIN?0:SALT_RUINS,hi=a==RUIN?SALT_RUINS:SALT_GATE;
        #pragma unroll 1
        for(int i=lo;i<hi;i++) {
            if(a==RUIN && (!ep.remaining.has(RUIN_FIRST+i) || RUIN_FIRST+i==SALT_KEY)) continue;
            if(a==TRADE && ((i==SALT_RUINS+3 && (ep.learned&YOLAN_MASK)==YOLAN_MASK) ||
                           (i==SALT_RUINS+2 && ep.bought_talisman && !p.valuables))) continue;
            int dest=NCELLS+i,dist=salt_dist(dest,ep.pos);
            if(dist<best && (dist || a==RUIN)) {best=dist;target=dest;}
        }
    }
    return target;
}

template<bool learn>
D int salt_move(Party &p,Agent &agent,Random &r,Episode &ep,int dir,int &mp) {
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
    int dist=ep.distance();
    // Charge for travel even when a single click crosses several cells.
    // Progress is paid once per new minimum, separately for both legs.
    if(learn) agent.reward(-4);
    if(dist<ep.best_distance) {
        ep.last_progress=ep.nights;
        ep.m[ep.key?M_return_distance:M_outbound_distance]+=ep.best_distance-dist;
        if(learn) agent.reward((ep.key?128:60)*(ep.best_distance-dist));
        ep.best_distance=dist;
    }
    int town=ep.city();
    if(town>=0 && !ep.owned(town) && p.alive()) salt_capture(p,ep,town);
    if(!salt_routes[SALT_GATE*NCELLS+dest]) {
        ep.m[M_duke_at_gate]|=p.alive();
        ep.m[M_finish_no_key]|=!ep.key;
    }
    EVENT(2,dir,mp);
    if(enemy<0) {
        int pickups=salt_pickup(p,ep,mp);
        if(learn && pickups) agent.reward(54*pickups);
        if(p.valuables && salt_shop[dest] && salt_shop[dest]<=3) autosell(p,ep);
    }
    salt_events(p,ep,true);
    if(enemy<0 && !ep.pending && !ep.pending_fort) ep.clear=salt_goal(p,ep);
    return enemy;
}

template<bool learn>
D int salt_route(Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
#ifdef CUDA_PROFILE
    int mask=salt_directions(p,ep);
    int dir=agent.step->planned<0?agent.step->draw(mask,r,TRAVEL_ONE,mask|256):agent.step->planned;
    ++ep.moves;
    ++ep.m[M_goals];
    if(dir==8) {++ep.rests;mp=0;return -1;}
    return salt_move<learn>(p,agent,r,ep,dir,mp);
#else // CUDA_PROFILE
    int severity=!p.alive()?3:min(2,p.wounded());
    int mask=bit(STEP-1);
    if(p.alive()) {
        mask|=bit(QUEST-1)|bit(TRADE-1);
        if(ep.captured!=(1<<N_TOWNS)-1) mask|=bit(TOWN-1);
        if(ep.m[M_ruins_cleared]-int(ep.key)<SALT_RUINS-1) mask|=bit(RUIN-1);
    }
    if(!ep.settlement()) mask|=bit(RETURN-1);
    if(ep.m[M_bags_opened]<N_BAGS) mask|=bit(CHEST-1);
    if(ep.victories<CAMPS-1) mask|=bit(ARMY-1);
    // STEP always exists and TRADE follows QUEST (living hero). Store
    // only the six independent availability bits, see salty_map.inputs.
    int code=(mask&31)|((mask>>1)&32);
    int live=p.live();
    int injury=live!=p.occupied()?3:severity;
    int phase=ep.key?3:(ep.m[M_siege_kills]<__popc(SALT_SIEGE)?0:(ep.nights<19?1:2));
    int context=injury+4*(__popc(live)>=4)+8*(ep.nights-ep.last_progress>=3)
                +16*ep.temple+32*phase;
    int a=choice<learn>(agent,r,ep,GOAL_ID+code+64*context,-5);
    ++ep.m[M_goals];
    ++ep.m[M_goal_0+a];
    if(a==REST) {
        if(learn) agent.reward(-min(60,mp));
        ++ep.rests;
        mp=0;
        return -1;
    }
    if(a==STEP) {
        if(ep.capped()) return -1;
        int valid=salt_directions(p,ep);
        int row=valid+256*(severity+4*int(ep.key)+8*int(ep.near_boss()));
        int dir=choice<learn>(agent,r,ep,row,-2);
        if(dir==8) {++ep.rests;mp=0;return -1;}
        return salt_move<learn>(p,agent,r,ep,dir,mp);
    }
    int target=salt_target(a,p,ep);
    if(target<0) {if(learn) agent.reward(-80);mp=0;return -1;}
    EVENT(50,a,target);
    #pragma unroll 1
    while(mp>0 && !ep.clear && !ep.pending && !ep.pending_fort) {
        int dir=salt_next[target*NCELLS+ep.pos];
        if(dir==9) {
            if(target>=NCELLS && target<NCELLS+SALT_RUINS) return RUIN_FIRST+target-NCELLS;
            break;
        }
        // Routes only contain walkable tiles. A leaderless party still
        // cannot enter a hostile settlement.
        if(dir>=8) {mp=0;break;}
        if(!p.alive()) {
            int fort=salt_fort[ep.pos+delta[dir]]-1;
            if(fort>=0 && fort<=N_TOWNS && !ep.owned(fort)) {mp=0;break;}
        }
        ++ep.m[M_route_steps];
        u64 before=ep.opened;
        int g=salt_move<learn>(p,agent,r,ep,dir,mp);
        if(g>=0) return g;
        if(ep.opened!=before) break;
        if(ep.settlement() || (a!=TRADE && salt_shop[ep.pos])) break;
    }
    return -1;
#endif // CUDA_PROFILE
}

D void salt_finish(Party &p,Episode &ep) {
    ep.survivors=__popc(p.live());
    for(int i=0;i<6;i++) ep.hp_left+=p.life(i);
    ep.m[M_key_delivered]=ep.clear;
    ep.m[M_key_loss]=ep.lost && ep.key;
    ep.m[M_won_days]=ep.clear*(ep.nights+1);
    ep.m[M_loss_day]=ep.lost*(ep.nights+1);
    ep.m[M_hero_levels]=p.level();
    ep.m[M_skill_pending]=max(0,p.level()-p.skill_level());
    ep.m[M_alive_leader]=p.alive();
    ep.m[M_guardian_hp]=ep.reserve.life(SALT_SLOT);
    ep.m[M_guardian_dead]=!ep.reserve.alive();
    ep.m[M_capital_retained]=!ep.m[M_capital_losses];
    ep.m[M_held_without_duke]=ep.m[M_garrison_wins]>0 && !ep.m[M_capital_losses];
    ep.m[M_siege_cleared]=ep.m[M_siege_kills]==__popc(SALT_SIEGE);
    ep.m[M_decision_limit]=ep.capped() && !ep.clear && !ep.lost;
    ep.m[M_day_limit]=ep.nights>=DAYS && !ep.clear && !ep.lost;
    ep.m[M_chest_episodes]=ep.opened!=0;
    ep.m[M_city_episodes]=ep.town_claimed!=0;
    ep.m[M_land_tiles]=ep.land.area;
    ep.m[M_foreign_tiles]=ep.land.foreign;
    ep.m[M_final_gold]=p.gold;
    ep.m[M_magic_active]=ep.m[M_spell_casts]!=0;
    ep.m[M_magic_wins]=ep.clear && ep.m[M_magic_active];
    for(int k=0;k<6;k++) ep.m[M_owned_gold+k]=__popc(ep.land.mines()&salt_mine_group[k]);
    for(int k=0;k<5;k++) ep.m[M_mana_infernal+k]=ep.mana[k];
    EVENT(17,ep.clear,ep.lost);
}


// A forced encounter always pre-empts management, travel and REST.
// The party defends an occupied fort first. Only the garrison uses the
// non-retreating tactical menu. Combat itself is shared across all modes.
D int salt_next_defense(Party &p,Episode &ep) {
    ep.defending=!ep.pending;
    int &queue=ep.defending?ep.pending_fort:ep.pending;
    int i=first(queue),g=salt_mover[i];
    queue&=~bit(i);
    if(ep.defending) {
        ep.reserve.built=p.built;
        ep.defender_armor=50;
        ++ep.m[M_garrison_battles];
    } else {
        int city=ep.city();
        ep.defender_armor=ep.pos==HOME?50:(ep.owned(city)?city_rest[ep.town_level(city)]:0);
        ep.m[M_party_defenses]+=ep.pos==HOME;
        ep.m[M_ambush_fights]+=g==SALT_AMBUSH && ep.location(g)!=ep.pos;
        ep.m[M_pursuit_fights]+=ep.location(g)==ep.pos && ep.pos!=HOME;
    }
    EVENT(60,g,ep.defender_armor);
    return g;
}

template<bool learn>
D void salt_battle(int g,int summon,bool forced,Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    int rank=p.rank_moves(),before=ep.m[M_upgrades],tactics=ep.tactics;
    int xp_before=ep.m[M_xp];
    int hp=ep.reserve.life(SALT_SLOT);
    bool siege=forced && !ep.defending && ep.pos==HOME;
    if(!summon) {
        if(!forced) mp=max(0,mp-(p.moves()+1)/2);
        if(ep.fought.has(g)) ++ep.m[M_repeat_battles];
        else ep.fought.toggle(g);
    }
    if(g==SALT_KEY) {
        ++ep.m[M_key_battles];
        ep.m[M_approach_key]=1;
    }
    ep.m[M_reached_dragon]|=g==DRAGONS;
    Party &active=ep.defending?ep.reserve:p;
#ifdef RECORD_MARCH
    ep.entry_hurt=active.wounded();
#endif
    int outcome=battle<learn>(g,active,agent,r,ep,summon);
    if(ep.defending) {
        ep.m[M_garrison_decisions]+=ep.tactics-tactics;
        ep.m[M_defender_damage]+=max(0,hp-ep.reserve.life(SALT_SLOT));
        ep.m[M_garrison_wins]+=outcome==1;
    }
    ep.m[M_party_defense_wins]+=siege && outcome==1;
    if(outcome==1) {
        salt_victory(g,p,ep,mp,summon!=0 || ep.defending);
        // A field victory advances the expedition when surviving units
        // earn experience. The garrison and summons have separate rewards.
        int xp=ep.m[M_xp]-xp_before, promotions=ep.m[M_upgrades]-before;
        if(!ep.defending && !summon) {
            ep.m[M_party_battle_xp]+=xp;
            ep.m[M_party_promotions]+=promotions;
        }
        if(learn) {
            int gain=320+min(640,2*xp)+256*min(3,promotions);
            agent.reward(ep.defending?32:(summon?112:gain));
        }
    } else if(!summon && (outcome==-1 || (ep.defending && outcome==0))) {
        ep.lost=1;
        ++ep.m[M_loss_0+g];
        ep.m[M_capital_losses]=ep.defending || siege;
        ep.m[M_lost_to_dragon]=g==DRAGONS;
        ep.m[M_lost_to_ymir]=g==SALT_KEY;
    } else if(!summon && !ep.capped()) {
        if(learn) agent.reward(-160);
        // A retreat does not remove a besieger. It can attack again on
        // the next enemy turn if the hero leaves the fort.
        if(!forced) mp=0;
    }
    EVENT(61,g,outcome);
    ep.defender_armor=0;
    ep.defending=false;
    if(!summon && !ep.lost) {
        int gain=max(0,p.rank_moves()-rank);
        ep.m[M_rank_mp]+=gain;
        mp=min(p.moves(),mp+gain);
    }
    if(!ep.lost && !summon && outcome==1) ep.clear=salt_goal(p,ep);
}

#include "campaign_play.cuh"
