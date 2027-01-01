// S143, full Legions campaign. Movement, services, magic and both types of
// defense belong to a single PPO actor. A route is interrupted by contact.
enum WildAction { REST, QUEST, ARMY, CHEST, TOWN, RETURN, TRADE, RUIN, STEP };

D int wild_target(int a,const Episode &ep) {
    int target=-1,best=255;
    if(a==CHEST) {
        #pragma unroll 1
        for(int i=0;i<N_BAGS;i++) if(!ep.bag_open(i)) {
            int d=salt_dist(salt_chest[i],ep.pos);
            if(d && d<best) {best=d;target=salt_chest[i];}
        }
    } else if(a==RUIN) {
        #pragma unroll 1
        for(int i=0;i<SALT_RUINS;i++) {
            if(!ep.remaining.has(RUIN_FIRST+i)) continue;
            int dest=NCELLS+i,d=salt_dist(dest,ep.pos);
            if(d<best) {best=d;target=dest;}
        }
    }
    return target;
}
D int wild_towns(const Episode &ep) {
    // All non-quest cities, plus the passive Undead capital.
    int options=0;
    for(int i=0;i<N_TOWNS;i++) {
        if(i!=SHORNHELM && !ep.owned(i)) options|=bit(i);
    }
    if(!ep.m[M_enemy_capital]) options|=bit(SHORNHELM);
    return options;
}

#ifdef WILD_DEFENSE
D void wild_approach(Episode &ep,const Party &p,int dist) {
    if(dist>wild_radius[0] || !p.alive()) return;
    #pragma unroll
    for(int i=0;i<WILD_MARKS;++i) if(dist<=wild_radius[i] && !ep.approach_step[i]) {
        ep.approach_step[i]=ep.moves+ep.tactics;
        ep.m[M_approach_21+i]=1;
    }
}
#endif // WILD_DEFENSE
template<bool learn>
D int wild_move(Party &p,Agent &agent,Random &r,Episode &ep,int dir,int &mp) {
    int ruin=salt_entrance[8*ep.pos+dir]-1;
    if(ruin>=0) return RUIN_FIRST+ruin;
    int origin=ep.pos,dest=ep.pos+delta[dir],enemy=salt_contact(ep,dest);
    if(enemy>=0) return enemy;
    bool held=false;
    enemy=salt_zone(ep,dest,held);
    if(held) {++ep.m[M_blocked_zones];return enemy;}
    int type=travel_terrain[dest],profile=p.alive()?(army[7]?0:1):5;
    if(profile==1) {
        profile+=p.forestwalk() || p.kit.faster(T_FOREST) || (ep.enchantments&FOREST_SPELLS);
        profile+=2*(p.kit.faster(T_WATER) || (ep.enchantments&WATER_SPELLS));
    }
    int charge=min(mp,tile_cost[4*profile+type]);
    mp-=charge;
    ep.pos=dest;
    ++ep.m[M_walks];
    ++ep.m[M_walk_plain+type];
    ep.m[M_walk_mp]+=charge;
    ep.m[M_walk_flying]+=profile==0;
    ep.m[M_zone_stops]+=enemy>=0;
    int dist=ep.distance();
#ifdef WILD_DEFENSE
    wild_approach(ep,p,dist);
#endif // WILD_DEFENSE
    if(learn) agent.reward(-2);
    if(dist<ep.best_distance) {
        ep.last_progress=ep.nights;
        ep.m[M_objective_progress]+=ep.best_distance-dist;
        if(learn) agent.reward(98*(ep.best_distance-dist));
        ep.best_distance=dist;
    }
    int town=ep.city();
    if(town>=0 && !ep.owned(town) && p.alive()) wild_capture(p,ep,r,town,mp);
    EVENT(2,dir,mp);
    if(enemy<0) {
        int pickups=wild_pickup(p,ep,mp);
        if(learn && pickups) agent.reward(50*pickups);
        if(p.valuables && shop_access[dest]) autosell(p,ep);
    }
    wild_events(p,ep,r,WILD_ENTRY,origin);
    if(enemy<0) ep.clear=wild_goal(ep);
    return ep.lost?-1:enemy;
}

#ifdef WILD_ROUTES
#include "wild_routes.cuh"
#endif // WILD_ROUTES
template<bool learn>
D int wild_route(Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
#ifdef WILD_GUIDE
    agent.mp=mp;
#endif // WILD_GUIDE
    int current=ep.settlement_at(ep.pos);
    int friendly=ep.captured|bit(N_TOWNS);
    if(current>=0) friendly&=~bit(current);
    int mission=int(ep.pos!=city_gate[SHORNHELM]);
    if(ep.owned(SHORNHELM)) {
        mission|=2*ep.remaining.has(ALLEMON)+4*ep.remaining.has(GUMTIK);
    }
    int mask=bit(STEP-1);
    if(p.alive()) {
        if(mission) mask|=bit(QUEST-1);
        mask|=bit(TRADE-1);
        if(wild_towns(ep)) mask|=bit(TOWN-1);
        if(ep.m[M_ruins_cleared]<SALT_RUINS) mask|=bit(RUIN-1);
    }
    if(friendly) mask|=bit(RETURN-1);
    if(ep.m[M_bags_opened]<N_BAGS) mask|=bit(CHEST-1);
    int nearest=salt_nearest_army(ep);
    if(nearest>=0) mask|=bit(ARMY-1);
    int injury=0;
    #pragma unroll
    for(int i=0;i<6;i++) {
        int k=p.id(i);
        if(!k) continue;
        int hp=p.life(i),top=p.maximum(i);
        injury=max(injury,!hp?3:hp*2<=top?2:hp<top?1:0);
    }
    int levels=ep.army_levels(p);
    int phase=(levels>6)+(levels>10)+(levels>14);
    int code=1792+(mask&127)+128*(injury>=2);
    if((mask|16)==255) {
        int sector=(ep.pos/SALT_SIZE)/15*5+(ep.pos%SALT_SIZE)/15;
        if(ep.owned(SHORNHELM)) sector=27;
        else if(ep.pos==HOME) sector=25;
        else if(ep.settlement()) sector=26;
        bool magic=ep.learned&~ep.once&(BOOK_DAMAGE|BOOK_SUMMON)&funds(ep,cast_funds);
        code=bool(friendly)+2*injury+8*int(p.vacant()>0)+16*(ep.nights-ep.last_progress>=3)
             +32*magic+64*sector;
    }
#ifdef WILD_ROUTES
    int a=nav_choose<learn>(agent,r,ep,p,GOAL_ID+code+2048*phase,-4,nearest,mission);
#else // WILD_ROUTES
    int a=choice<learn>(agent,r,ep,GOAL_ID+code+2048*phase,-4);
#endif // WILD_ROUTES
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
        int row=valid==salt_movable[ep.pos] && wild_tile[ep.pos]<3072?
                int(wild_tile[ep.pos]):3072+valid;
#ifdef WILD_ROUTES
        int dir=nav_choose<learn>(agent,r,ep,p,row,-2);
#else // WILD_ROUTES
        int dir=choice<learn>(agent,r,ep,row,-2);
#endif // WILD_ROUTES
        if(dir==8) {++ep.rests;mp=0;return -1;}
        return wild_move<learn>(p,agent,r,ep,dir,mp);
    }
    if(ep.capped()) return -1;
    int target=-1;
    if(a==TOWN) {
        int cities=wild_towns(ep);
#ifdef WILD_ROUTES
        int which=nav_choose<learn>(agent,r,ep,p,3328+cities,-1)-1;
#else // WILD_ROUTES
        int which=choice<learn>(agent,r,ep,3328+cities,-1)-1;
#endif // WILD_ROUTES
        if(which<0) return -1;
        target=which==SHORNHELM?EMPIRE_GATE:city_gate[which];
    } else if(a==RETURN) {
#ifdef WILD_ROUTES
        int which=(friendly&(friendly-1))?nav_choose<learn>(agent,r,ep,p,3584+friendly,-1):first(friendly);
#else // WILD_ROUTES
        int which=(friendly&(friendly-1))?choice<learn>(agent,r,ep,3584+friendly,-1):first(friendly);
#endif // WILD_ROUTES
        target=which==N_TOWNS?HOME:city_gate[which];
    } else if(a==TRADE) {
        int shops=(1<<SALT_SHOPS)-1;
        if(salt_shop[ep.pos]) shops&=~bit(salt_shop[ep.pos]-1);
#ifdef WILD_ROUTES
        int which=nav_choose<learn>(agent,r,ep,p,LANDMARK_ID+6144+5*256+64+shops,-1)-1;
#else // WILD_ROUTES
        int which=choice<learn>(agent,r,ep,LANDMARK_ID+6144+5*256+64+shops,-1)-1;
#endif // WILD_ROUTES
        if(which<0) return -1;
        target=NCELLS+SALT_RUINS+which;
    } else if(a==QUEST) {
        int which=(mission&(mission-1))?
#ifdef WILD_ROUTES
            nav_choose<learn>(agent,r,ep,p,LANDMARK_ID+6144+5*256+128+mission,-1)-1:first(mission);
#else // WILD_ROUTES
            choice<learn>(agent,r,ep,LANDMARK_ID+6144+5*256+128+mission,-1)-1:first(mission);
#endif // WILD_ROUTES
        if(which<0) return -1;
        target=which?ep.location(which==1?ALLEMON:GUMTIK):city_gate[SHORNHELM];
    } else if(a==ARMY) target=nearest;
    else target=wild_target(a,ep);
    if(target<0 || target==ep.pos) {
        if(learn) agent.reward(-48);
        mp=0;
        return -1;
    }
    EVENT(50,a,target);
    #pragma unroll 1
    while(mp>0 && !ep.clear && !ep.lost) {
#ifdef WILD_ROUTES
        int dir=nav_direction(p,target,ep.pos);
        if(a==RETURN && dir!=salt_next[target*NCELLS+ep.pos]) ++ep.m[M_return_detours];
#else // WILD_ROUTES
        int dir=salt_next[target*NCELLS+ep.pos];
#endif // WILD_ROUTES
        if(dir==9) {
            if(target>=NCELLS && target<NCELLS+SALT_RUINS) return RUIN_FIRST+target-NCELLS;
            break;
        }
        if(dir>=8) {mp=0;break;}
        if(!p.alive()) {
            int fort=salt_fort[ep.pos+delta[dir]]-1;
#ifdef WILD_ROUTES
            if(fort>=0 && fort<=N_TOWNS && !ep.owned(fort)) {
                if(a==RETURN) ++ep.m[M_return_blocked];
                mp=0;break;
            }
#else // WILD_ROUTES
            if(fort>=0 && fort<=N_TOWNS && !ep.owned(fort)) {mp=0;break;}
#endif // WILD_ROUTES
        }
        ++ep.m[M_route_steps];
        int before=ep.m[M_bags_opened];
        int g=wild_move<learn>(p,agent,r,ep,dir,mp);
        if(g>=0) return g;
        if(ep.m[M_bags_opened]!=before || ep.settlement() || (a!=TRADE && salt_shop[ep.pos])) break;
    }
    return -1;
}

D int wild_next_defense(Party &p,Episode &ep) {
    // Party contacts pre-empt remote sieges. Drop remaining invitations to
    // a city lost to an earlier attacker in this same enemy turn.
    while(ep.pending || ep.pending_fort) {
        ep.defending=!ep.pending;
        u64 &queue=ep.defending?ep.pending_fort:ep.pending;
        int i=wild_first(queue),g=salt_mover[i];
        queue&=queue-1;
        if(!ep.remaining.has(g)) continue;
        int site=ep.settlement_at(ep.mobile[i]);
        if(ep.defending) {
            if(!ep.controlled(site)) continue;
            ep.fort=site;
            Party &def=ep.defenders[site];
            if(!def.live()) {wild_fall(p,ep,site,g);if(ep.lost) break;continue;}
            def.built=p.built;
            ++ep.m[M_garrison_battles];
            ++ep.m[site==N_TOWNS?M_capital_defenses:M_city_defenses];
        } else {
            ep.m[M_party_defenses]+=ep.controlled(site);
            ++ep.m[M_army_contacts];
        }
        ep.defender_armor=ep.armor_at(site);
        EVENT(60,g,ep.defender_armor);
        return g;
    }
    ep.defending=false;
    return -1;
}
template<bool learn>
D void wild_battle(int g,int summon,bool forced,Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    int rank=p.rank_moves(),before=ep.m[M_upgrades],tactics=ep.tactics,xp_before=ep.m[M_xp];
    int hp=ep.defenders[N_TOWNS].life(SALT_SLOT);
    int hero_xp=p.exp(p.leader),hero=p.id(p.leader);
    bool siege=forced && !ep.defending && ep.settlement();
    bool first_visit=!ep.fought.has(g);
    if(!summon) {
        if(!forced) mp=max(0,mp-(p.moves()+1)/2);
        if(first_visit) ep.fought.toggle(g);
        else ++ep.m[M_repeat_battles];
    }
    ep.m[M_shornhelm_contact]|=salt_fort_of[g]==SHORNHELM;
    Party &active=ep.defending?ep.defenders[ep.fort]:p;
#ifdef RECORD_MARCH
    ep.entry_hurt=active.wounded();
#endif
    int outcome=battle<learn>(g,active,agent,r,ep,summon);
    if(forced) ep.cursed[g>>6]&=~flag64(g&63);
    if(ep.defending) {
        ep.m[M_garrison_decisions]+=ep.tactics-tactics;
        ep.m[M_guard_damage]+=max(0,hp-ep.defenders[N_TOWNS].life(SALT_SLOT));
        ep.m[M_garrison_wins]+=outcome==1;
        ep.m[ep.fort==N_TOWNS?M_capital_wins:M_city_wins]+=outcome==1;
    }
    ep.m[M_party_defense_wins]+=siege && outcome==1;
    if(outcome==1) {
        bool at_home=ep.location(g)==HOME;
        wild_victory(g,p,ep,r,mp,summon!=0 || ep.defending);
        int xp=ep.m[M_xp]-xp_before, promotions=ep.m[M_upgrades]-before;
        if(!ep.defending && !summon) {
            ep.m[M_party_battle_xp]+=xp;
            ep.m[M_party_promotions]+=promotions;
            int earned=max(0,(hero==p.id(p.leader)?p.exp(p.leader):int(unit_threshold[hero]))-hero_xp);
            ep.m[M_hero_experience]+=earned;
            if(!at_home && p.alive()) {
                ++ep.m[M_field_wins];
                // Only genuine victories with the Duke can set a new high.
                // Exchanging a fighter, healing or waiting cannot pay again.
                int strength=ep.army_levels(p);
                #pragma unroll
                for(int j=0;j<5;j++) if(ep.peak_level<8+4*j && strength>=8+4*j)
                    ep.growth_step[j]=ep.moves+ep.tactics;
                ep.peak_level=max(ep.peak_level,strength);
                if(learn && (g<WILD_FIRST || ep.m[M_defeat_0+g]==1))
                    agent.reward(220+min(600,4*earned));
            }
        }
        if(learn && !at_home && !ep.defending) {
            int gain=180+min(360,xp)+330*min(3,promotions);
            if(salt_fort_of[g]>=0) gain+=420;
            // Each template can give field shaping only once.
            if(g<WILD_FIRST || ep.m[M_defeat_0+g]==1) agent.reward(summon?96:gain);
        }
    } else if(!summon && ep.defending && (outcome==-1 || outcome==0)) {
        wild_fall(p,ep,ep.fort,g);
    } else if(!summon && outcome==-1) {
        ep.lost=1;
        ++ep.m[M_loss_0+g];
    } else if(!summon && !ep.capped()) {
        if(learn) agent.reward(-150);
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
    ep.clear=wild_goal(ep);
}

D void wild_finish(Party &p,Episode &ep) {
    ep.survivors=__popc(p.live());
    for(int i=0;i<6;i++) ep.hp_left+=p.life(i);
    ep.m[M_won_days]=ep.clear*(ep.nights+1);
    ep.m[M_loss_day]=ep.lost*(ep.nights+1);
    ep.m[M_hero_levels]=p.level();
    ep.m[M_skill_pending]=max(0,min(p.level(),SKILL_LAST)-p.skill_level());
    ep.m[M_alive_leader]=p.alive();
    ep.m[M_guardian_hp]=ep.defenders[N_TOWNS].life(SALT_SLOT);
    ep.m[M_guardian_dead]=!ep.defenders[N_TOWNS].alive();
    ep.m[M_guard_load]=ep.defenders[N_TOWNS].load;
    ep.m[M_held_without_duke]=ep.m[M_capital_wins]>0 && !ep.m[M_capital_losses];
    ep.m[M_decision_limit]=ep.capped() && !ep.clear && !ep.lost;
    ep.m[M_day_limit]=ep.nights>=DAYS && !ep.clear && !ep.lost;
    ep.m[M_city_episodes]=ep.town_claimed!=0;
    ep.m[M_town_count]=__popc(ep.captured);
    ep.m[M_holding]=ep.owned(SHORNHELM);
    ep.m[M_defeated_both]=ep.m[M_allemon_killed] && ep.m[M_gumtik_killed];
    ep.m[M_rod_episodes]=ep.land.rods!=0;
    ep.m[M_thief_episodes]=ep.m[M_thief_uses]!=0;
    ep.m[M_peak_party]=ep.peak_load;
    ep.m[M_peak_strength]=ep.peak_level;
    for(int j=0;j<5;j++) ep.m[M_army_level_8+j]=ep.growth_step[j]!=0;
    for(int j=0;j<6;j++) ep.m[M_hero_level_3+j]=p.level()>=3+j;
    ep.m[M_land_tiles]=ep.land.area;
    ep.m[M_foreign_tiles]=ep.land.foreign;
    ep.m[M_final_gold]=p.gold;
    ep.m[M_magic_active]=ep.m[M_spell_casts]!=0;
    ep.m[M_magic_wins]=ep.clear && ep.m[M_magic_active];
    for(int k=0;k<6;k++) ep.m[M_owned_gold+k]=__popc(ep.land.mines()&salt_mine_group[k]);
    for(int k=0;k<5;k++) ep.m[M_mana_infernal+k]=ep.mana[k];
    for(int i=0;i<ROD_COUNT;i++) ep.m[M_unlocked_mines]+=!ep.remaining.has(wild_guard[i]);
    p.kit.finish(ep.m,p.alive());
    EVENT(17,ep.clear,ep.lost);
}

template<bool learn>
D Episode play(Agent &agent,Random &r
#ifdef RECORD_MARCH
    ,u64 *trace=nullptr
#endif
) {
    Party p;
    Episode ep;
#ifdef RECORD_MARCH
    ep.trace=trace;
#endif
    wild_begin(p,ep);
#ifdef WILD_GUIDE
    agent.world=&ep;
    agent.party=&p;
#endif // WILD_GUIDE
    int mp=p.moves(),contact=-1,rod_menu=0,forecast=-1;
    bool morning=true,plan=false,intercept=false;
    #pragma unroll 1
    while(true) {
        int g=-1,summon=0;
        bool forced=false;
        #pragma unroll 1
        while(!ep.clear && !ep.lost && !ep.capped() &&
              (ep.nights<DAYS || ep.pending || ep.pending_fort)) {
            if(ep.pending || ep.pending_fort) {
                g=wild_next_defense(p,ep);
                if(g>=0) {forced=true;break;}
                if(ep.lost) break;
                ep.clear=wild_goal(ep);
                continue;
            }
            if(contact>=0) {
                g=contact;
                if(ep.learned) {
                    int cast=magic_window<learn>(p,agent,r,ep,CONTACT_MAGIC,g,mp);
                    if(cast<0) {
                        wild_victory(g,p,ep,r,mp,true);
                        if(learn) agent.reward(96);
                        ep.clear=wild_goal(ep);
                        g=contact=-1;
                        continue;
                    }
                    summon=cast;
                }
                if(!summon) contact=-1;
                if(ep.capped() && !summon) g=-1;
                break;
            }
            if(!mp && !morning) {
                if(ep.learned&BOOK_MOVES) magic_window<learn>(p,agent,r,ep,MOVE_MAGIC,-1,mp);
                if(ep.capped()) break;
                if(!mp) {
#ifdef WILD_NEUTRAL_GAP
                    int penalty=wild_neutral_cost(ep);
                    if(learn && penalty) agent.reward(-256*penalty);
#endif // WILD_NEUTRAL_GAP
                    wild_night(p,ep,r,mp);
                    morning=true;
                    continue;
                }
            }
            if(p.skill_level()<min(p.level(),SKILL_LAST)) choose_skills<learn>(p,agent,r,ep,mp);
            if(ep.capped()) break;
            if(morning) {
                int day=ep.nights+1;
                if(day==25) {ep.m[M_survived_25]=1;ep.m[M_level_at_25]=p.level();}
                if(day==50) ep.m[M_survived_50]=1;
                if(day==80) ep.m[M_survived_80]=1;
                if(day==20 || day==50 || day==80) {
                    int index=(day-20)/30;
                    ep.m[M_promotions_20+index]=ep.m[M_party_promotions];
                    ep.m[M_progress_20+index]=ep.m[M_objective_progress];
                }
                construct<learn>(p,agent,r,ep);
                if(ep.capped()) break;
                research<learn>(p,agent,r,ep);
                plan=ep.learned&(BOOK_DAMAGE|BOOK_SUMMON);
                forecast=-1;
                rod_menu=0;
            }
            if(ep.capped()) break;
            if(salt_shop[ep.pos]) wild_trade<learn>(p,agent,r,ep,mp);
            if(ep.capped()) break;
            // Re-open the menu after liberating a mine or obtaining funds,
            // without repeating a declined offer after every single step.
            int rods=wild_rod_mask(p,ep);
            if(rods&~rod_menu) wild_rods<learn>(p,agent,r,ep);
            rod_menu=wild_rod_mask(p,ep);
            if(ep.capped()) break;
            manage<learn>(p,agent,r,ep,mp);
            if(ep.capped()) break;
            int attacker=ep.orders?wild_attacker(ep):-1;
            if(morning || ep.settlement())
                wild_services<learn>(p,agent,r,ep,attacker);
            if(attacker!=forecast) intercept=attacker>=0;
            forecast=attacker;
            morning=false;
            if(ep.capped()) break;
            if(wild_goal(ep)) {ep.clear=1;break;}
            if(intercept) {
                summon=wild_intercept<learn>(p,agent,r,ep,g,mp);
                if(summon) break;
                intercept=false;
                forecast=ep.orders?wild_attacker(ep):-1;
                if(ep.capped() || ep.clear) break;
            }
            if(plan) {
                plan=false;
                int target=salt_nearest_army(ep);
                int enemy=target<0?-1:salt_contact(ep,target);
                if(enemy>=0) {
                    int cast=magic_window<learn>(p,agent,r,ep,PLAN_MAGIC,enemy,mp);
                    if(cast>0) {g=enemy;summon=cast;break;}
                    if(cast<0) {
                        wild_victory(enemy,p,ep,r,mp,true);
                        if(learn) agent.reward(96);
                        ep.clear=wild_goal(ep);
                    }
                    if(ep.capped() || ep.clear) break;
                }
            }
            if(ep.learned&BOOK_HEAL) magic_window<learn>(p,agent,r,ep,HEAL_MAGIC,-1,mp);
            if(ep.capped()) break;
            contact=wild_route<learn>(p,agent,r,ep,mp);
        }
        if(!__any_sync(0xffffffffu,g>=0)) break;
        if(g>=0) {
            wild_battle<learn>(g,summon,forced,p,agent,r,ep,mp);
            if(!ep.remaining.has(contact)) contact=-1;
        }
        __syncwarp();
    }
    wild_finish(p,ep);
    return ep;
}

D void collect(u64 *out,const Episode &ep) {
    collect_common(out,ep);
    #pragma unroll 1
    for(int i=0;i<COUNTER_N;i++) sum(out+12+i,ep.m[i]);
}
