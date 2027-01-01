// Strategic actions. A landmark selects only the observed compass. The
// actor then picks each of the eight directions or ends the day. Collisions,
// battles, chests and return to the exact gate tile are handled after the move.
D int region(int g) {
    return int(g>=region_end[0])+int(g>=region_end[1])+int(g>=region_end[2])+int(g>=region_end[3]);
}
// Regional choices are local bitsets. Chest bits never share the camp
// bits, so even the last chest remains an individually addressable goal.
D int nearest(int pos,int region_id,u32 available) {
    int start=region_id<5?(region_id?region_end[region_id-1]:0):CAMPS+3*(region_id-5);
    #pragma unroll
    for(int i=0;i<5;i++) {
        u32 intersection=available&ranks[RANK_STRIDE*pos+5*region_id+i];
        available=intersection?intersection:available;
    }
    return start+first(available);
}

// The gate can be locked in the guardian mission. Check voluntary targeting
// and direct contact alike. Cities and all field squads remain unchanged.
D bool imperial_open(const Episode &ep) {
    return ep.victories>=MIZRAEL_MIN_WINS;
}
// Direct attacks on city and Imperial gates require a living leader.
// The elite is always attackable, even by a single inexperienced unit.
D int movement_mask(const Party &p,const Episode &ep,int mask,int bearing) {
    int codes=gated_steps[ep.land.tile(ep.pos)];
    if(!codes) return mask;
    #pragma unroll
    for(int i=0;i<8;i++) {
        int d=rotate_action[bearing*8+i];
        if(!(codes&bit(d))) continue;
        int gate=march_zone(ep,ep.pos+delta[d]);
        if(ep.remaining.has(gate)?(!p.alive() || (gate==MIZRAEL && !imperial_open(ep))):(gate>=RUIN_FIRST && gate<MIZRAEL)) mask&=~bit(i);
    }
    return mask;
}

D int travel_profile(const Party &p,const Episode &ep) {
    if(p.alive() && army[7]) return 0;
    int clear=0;
#ifdef MIXED_TERRAIN
#ifdef HERO_EQUIPMENT
    if(p.alive()) clear=int(p.kit.faster(T_FOREST))+2*int(p.kit.faster(T_WATER));
#endif
    clear|=int(p.forestwalk());
#ifdef WORLD_MAGIC
    clear|=int(bool(ep.enchantments&FOREST_SPELLS))+2*int(bool(ep.enchantments&WATER_SPELLS));
#endif
#endif
    return (p.alive()?1:5)+clear;
}

D int enter_tile(Party &p,Episode &ep,int dest,int &mp) {
    int zone=march_zone(ep,dest);
    bool contact=ep.remaining.has(zone);
    if(zone>=RUIN_FIRST && zone<MIZRAEL && !contact) return -1;
    if(contact && zone>=CITY_FIRST && !p.alive()) return -1;
    if(contact && zone==MIZRAEL && !imperial_open(ep)) return -1;
    if(!contact || (march_site(ep,dest)!=zone && march_zone(ep,ep.pos)!=zone)) {
        ep.pos=dest;
        int type=travel_terrain[ep.land.tile(dest)], profile=travel_profile(p,ep);
        int spent=min(mp,tile_cost[profile*4+type]);
        mp-=spent;
        ++ep.m[M_walk_plain+type];
        ep.m[M_walk_mp]+=spent;
        ep.m[M_walk_flying]+=profile==0;
#ifdef WORLD_MAGIC
        if(ep.vacant_city(zone) && p.alive() && dest==city_gate[zone-CITY_FIRST]) {
            int i=zone-CITY_FIRST;
            ep.vacant_cities&=~bit(i);
            ep.land_step(1+i);
            ++ep.m[M_city0+i];
#ifdef HERO_EQUIPMENT
            receive_items(p,ep,GEAR_CITY+i,mp);
#endif
            EVENT(41,i);
        }
#endif
    }
    return contact?zone:-1;
}

// Visible party strength, independent of how many patrols remain.
D int experienced_allies(const Party &p, int first_slot=0) {
    int count=0;
    #pragma unroll
    for(int i=0;i<6;i++) {
        if(i>=first_slot && i!=p.leader && p.life(i) && unit_level[p.id(i)]>=4) ++count;
    }
    return count;
}

D int special_mask(const Party &p,const Episode &ep) {
    int gems=(p.bags>>GEM_FIRST)<<4;
    if(!p.alive()) return gems;
    return gems | int(!trainer_access[ep.pos]) | (int(!merc_access[ep.pos] && !ep.m[M_hire_5] && p.vacant())<<1)
        | (int(ep.remaining.has(RUIN_FIRST) && event_visible(ep,RUIN_FIRST))<<2)
        | (int(ep.remaining.has(RUIN_FIRST+1) && event_visible(ep,RUIN_FIRST+1))<<3);
}
D int landmark_mask(const Party &p,const Episode &ep) {
    int mask=((p.valuables || (p.stock && p.alive())) && !shop_access[ep.pos]);
    #pragma unroll
    for(int i=0;i<2;i++)
        if(ep.pos!=city_gate[i] && (ep.owned(i) || (p.alive() && event_visible(ep,CITY_FIRST+i)))) mask|=bit(1+i);
    if(ep.remaining.has(MASTER) && event_visible(ep,MASTER)) mask|=8;
    if(ep.remaining.has(ELITE) && event_visible(ep,ELITE)) mask|=16;
#ifdef PROVISION_VIEW
    // Both groups of chests now share their own top-level menu.
#else // PROVISION_VIEW
    if(p.bags&24) mask|=32;
#endif // PROVISION_VIEW
    if(p.bags&32) mask|=64;
    if(p.bags&64) mask|=128;
    if(special_mask(p,ep)) mask|=256;
    return mask;
}
template<bool learn>
D int select_goal(Party &p,Agent &agent,Random &r,Episode &ep) {
    int options=0;
    #pragma unroll
    for(int j=0;j<5;j++) if(march_targets(ep,j)) options|=bit(j);
    if(p.bags&3) options|=32;
#ifdef PROVISION_VIEW
    // Both chest types can be chosen at the same time. A second menu
    // preserves access to every goal and does not create a free move.
    if(p.bags&24) options|=32;
#endif // PROVISION_VIEW
    if(p.bags&4) options|=64;
    bool imperial=p.alive() && imperial_open(ep) && ep.remaining.has(MIZRAEL) && event_visible(ep,MIZRAEL);
    if(ep.pos!=HOME || imperial) options|=128;
    int landmarks=landmark_mask(p,ep);
    if(landmarks) options|=256;
    // The party can be at home with no money and only guarded cities left.
    if(!options) return -1;
    int flags=(p.vacant()>0)+2*(p.occupied()!=p.live() && !potion_count(p,4))+
              4*(MIZRAEL_ONLY ? experienced_allies(p)>=2 : p.veterans()>=5)
              +8*(MIZRAEL_MIN_WINS ? imperial_open(ep) : p.level()>=(MIZRAEL_ONLY?6:5));
    if(ECONOMY_VIEW) {
        // Visible budget bands, the leader's XP and the merchant's armour stock.
        // Keep the entire goal mask: these are observations, not orders.
        bool can_study=p.level()<3 && p.exp(p.leader)+1<unit_threshold[p.id(p.leader)];
        bool stocked=stock_left(p,1)>0 && potion_count(p,5)<2;
        bool funded=(!trainer_access[ep.pos] && p.gold>=1300 && can_study)
                 || (!shop_access[ep.pos] && p.level()>=3 && p.gold>=2100 && stocked);
        flags=(p.vacant()>0)+2*(p.occupied()!=p.live() && available(p,4)<=0)
              +4*funded+8*imperial_open(ep);
#ifdef CAMPAIGN_VIEW
        // Alternative observations. Expose progress rather than encoding
        // every state beyond the opening of the gate as the same bit.
        const int n=ep.victories;
        const int progress=(n>=12)+(n>=18)+(n>=24)+(n>=30)+(n>=33)
                          +(n>=38)+(n>=44)+(n>=49)+(n>=54)+(n>=59);
        bool supply=(p.valuables || (stock_left(p,1)>0 && p.gold>=2100)) && !shop_access[ep.pos];
        if(p.occupied()!=p.live() && available(p,4)==0) flags=0;
        else if(p.level()<3) flags=funded?1:2;
        else if(supply) flags=3;
        else if(n<12 && p.vacant()) flags=4;
        else flags=5+progress;
#ifdef QUEST_VIEW
        if(flags>=5) flags=5+(n>=12)+(n>=24);
#ifdef STUDY_VIEW
        // After the gate opens, show whether any party member can still
        // change form and how far reserves extend. No restrictions on travel.
        if(imperial && flags>=4) {
            bool pending=false;
#ifdef SUSTAIN_VIEW
            for(int i=0;i<6;i++) pending|=p.life(i) && growing(p.id(i));
#else // SUSTAIN_VIEW
            for(int i=0;i<6;i++) pending|=p.life(i) && next_build0[p.id(i)];
#endif // SUSTAIN_VIEW
#ifdef TIERS_VIEW
#ifdef ENDURANCE_VIEW
            // Estimate readiness using only visible, unbuffed max HP.
            // One permanent armour potion can supplement a temporary shield.
            int ready=0,partial=0;
            for(int i=0;i<6;i++) if(p.life(i) && group_healer(p.id(i))) {
                int hp=p.maximum(i);
                ready+=hp>mitigated(unit_damage[U_MIZRAEL]+5,50);
                partial+=hp>mitigated(unit_damage[U_MIZRAEL]+5,60);
            }
            int stable=min(partial,ready+1);
#ifdef ATTRITION_VIEW
            // Observe the strongest ongoing attack in place of group healing.
            int power=0;
            for(int i=0;i<6;i++) if(p.life(i) && persistent_damage(p.id(i)))
                power=max(power,int(unit_secondary[p.id(i)]));
            stable=(power>=60)+(power>=90);
#endif // ATTRITION_VIEW
            flags=(!pending || stable>=2 || ep.nights>=285)?7:(p.gold>=1500?6:4+stable);
#else // ENDURANCE_VIEW
            // Progress matters most after the gate opens. One context per
            // stage of development, and another bit for the current treasury.
            int tier=0;
            for(int i=0;i<6;i++) tier+=unit_level[unit_base[p.id(i)]]>=5;
            flags=(!pending || ep.nights>=285)?7:(p.gold>=1500?6:4+min(1,tier));
#endif // ENDURANCE_VIEW
#else // TIERS_VIEW
            flags=4+int(pending)+2*int(potion_count(p,5)>=4);
#endif // TIERS_VIEW
        }
#endif // STUDY_VIEW
#ifdef TEMPO_VIEW
        if(flags==7) flags=6;
        if(ep.goals_since_win>=3) flags=7;
#endif // TEMPO_VIEW
#ifdef FOCUS_VIEW
        // No route preference. Two consecutive empty trips get a separate
        // observation while retaining the complete destination mask.
        int progress_count=ep.victories+ep.m[M_hires]+ep.m[M_purchases]+ep.m[M_lessons]+
            ep.m[M_temple_revive]+ep.m[M_potion_life]+ep.m[M_sale_events]+__popc(START_BAGS^p.bags);
        if(ep.m[M_goals] && progress_count==ep.last_progress) ++ep.stale_goals;
        else ep.stale_goals=0;
        ep.last_progress=progress_count;
#endif // FOCUS_VIEW
        flags+=8*imperial;
#endif // QUEST_VIEW
#endif // CAMPAIGN_VIEW
#ifdef PLANNING_VIEW
        // An optional learned encoder for the same nine goal actions.
        // Its last five inputs describe a spending plan for the first
        // back-row slot and the merchant. No items or moves are granted.
        const int *budget=goal_contexts+BATTLES;
        if(flags>2) {
            int k=p.id(3);
            bool buying=n>=budget[2] && p.gold>=budget[4] && stock_left(p,1)>=2;
            if(buying && !shop_access[ep.pos]) flags=3;
            else if(n>=budget[0] && !trainer_access[ep.pos] && p.gold>=budget[1]
                 && unit_level[k]<=budget[3] && p.exp(3)+1<unit_threshold[k]) flags=4;
            else flags=5+goal_contexts[n];
        }
#endif // PLANNING_VIEW
    }
#ifdef FOCUS_VIEW
    int input=ep.stale_goals>=2?STALLED_ID+options+512*int(imperial):GOAL_ID+options+512*flags;
    int a=choice<learn>(agent,r,ep,input,-1);
    if(learn && ep.stale_goals>=2) agent.reward(-min(192,48*(ep.stale_goals-1)));
#else // FOCUS_VIEW
    int a=choice<learn>(agent,r,ep,GOAL_ID+options+512*flags,-1);
#endif // FOCUS_VIEW
#ifdef TEMPO_VIEW
    // Repeated destination changes are expensive, but never prohibited.
    if(++ep.goals_since_win>3 && learn) agent.reward(-min(96,16*(ep.goals_since_win-3)));
#endif // TEMPO_VIEW
    ++ep.m[M_goals];
    int target;
    if(a<5) {
        target=nearest(ep.land.tile(ep.pos),a,march_targets(ep,a));
#ifdef PROVISION_VIEW
    } else if(a==5) {
        bool protect=bool(p.bags&24);
        if(protect && (p.bags&3)) {
            if(ep.capped()) return -1;
            int stage=8*int(imperial)+4*int(ep.victories>=18)+2*int(p.level()>=3)+int(p.vacant()>0);
            protect=choice<learn>(agent,r,ep,BRANCH_ID+40+stage,-1);
        }
        target=protect?nearest(ep.land.tile(ep.pos),6,(p.bags>>3)&3):nearest(ep.land.tile(ep.pos),5,p.bags&3);
    }
#else // PROVISION_VIEW
    } else if(a==5) target=nearest(ep.land.tile(ep.pos),a,p.bags&3);
#endif // PROVISION_VIEW
    else if(a==6) target=CAMPS+2;
    else if(a==7) {
        bool hostile=imperial;
        if(imperial && ep.pos!=HOME) {
            if(ep.capped()) return -1;
            int bits=(p.vacant()>0)+2*(p.occupied()!=p.live())+4*(p.veterans()>=5)
                     +8*(p.level()>=6)+16*(potion_count(p,5)>=2)+32*p.claw()
                     +64*(MIZRAEL_ONLY ? experienced_allies(p)>=3 : ep.victories*5>=4*(BATTLES-1))
                     +128*(MIZRAEL_ONLY ? experienced_allies(p,3)>=2 : ep.victories==BATTLES-1);
            hostile=choice<learn>(agent,r,ep,CAPITAL_ID+bits,-1)==1;
        }
        target=hostile?MIZRAEL:GATE_GOAL;
        ep.m[M_empire_goals]+=hostile;
    }
    else {
        if(ep.capped()) return -1;
        bool occupied_gate=(ep.m[M_guard0] && !ep.owned(0)) || (ep.m[M_guard1] && !ep.owned(1));
        int progress=ep.owned(0)+2*ep.owned(1)+4*occupied_gate;
        if(ECONOMY_VIEW) {
            progress=(p.level()>=3 && p.gold>=2100)
                +2*(stock_left(p,1)>0 && potion_count(p,5)<2)
                +4*(p.level()<3 && p.exp(p.leader)+1<unit_threshold[p.id(p.leader)]);
#ifdef CAMPAIGN_VIEW
            progress=(p.level()>=3 && p.gold>=2100)+2*(stock_left(p,1)>0)
                +4*(p.level()<3 && p.exp(p.leader)+1<unit_threshold[p.id(p.leader)]);
#ifdef PROVISION_VIEW
            if(p.level()>=3 && pending_students(p) && p.gold>=1500) progress|=4;
#endif // PROVISION_VIEW
#endif // CAMPAIGN_VIEW
#ifdef PLANNING_VIEW
            const int *budget=goal_contexts+BATTLES;
            bool mature=p.level()>=3;
            bool supply=stock_left(p,1)>=2 && ep.victories>=budget[2] && p.gold>=budget[4];
            bool study=mature?ep.victories>=budget[0]:p.exp(p.leader)+1<unit_threshold[p.id(p.leader)];
            progress=(mature && supply)+2*(!mature && stock_left(p,1)>0)+4*study;
#endif // PLANNING_VIEW
        }
        // Distinguish a trip with goods to sell from an ordinary shopping trip.
        progress+=8*int(p.valuables!=0);
        int j=choice<learn>(agent,r,ep,LANDMARK_ID+landmarks+512*progress,-1);
        if(j==0) target=SHOP_GOAL;
        else if(j<=2) target=CITY_FIRST+j-1;
        else if(j<=4) target=MASTER+j-3;
        else if(j==5) target=nearest(ep.land.tile(ep.pos),6,(p.bags>>3)&3);
        else if(j==6) target=CAMPS+5;
        else if(j==7) target=CAMPS+6;
        else {
            if(ep.capped()) return -1;
            int extra=special_mask(p,ep), flags=(p.vacant()>0)+2*(p.level()>=3)+4*(p.gold>=500);
            int k=(extra&(extra-1))?choice<learn>(agent,r,ep,SPECIAL_ID+extra+64*flags,-1):first(extra);
            target=k==0?TRAINER_GOAL:k==1?MERC_GOAL:k<4?RUIN_FIRST+k-2:CAMPS+GEM_FIRST+k-4;
        }
    }
    EVENT(2,a,target);
    return target;
}

// Two independent formations per city. The first victory leaves the gate
// occupied and the attacker in place. The second captures it on this action.
D int defenders(int site,const Episode &ep) {
    if(site<CITY_FIRST || site>=RUIN_FIRST) return site;
    int i=site-CITY_FIRST;
    return ep.m[M_guard0+i]?CAMPS+i:site;
}
D void victory(int site,int g,Episode &ep,Party &p,int &mp,bool by_magic=false) {
#ifdef WORLD_MAGIC
    ep.set_health(g,0);
    ep.cursed[g>>6]&=~flag64(g&63);
    if(by_magic) {
        ep.m[M_magic_master]+=g==MASTER;
        ep.m[M_magic_elite]+=g==ELITE;
        if(g==MIZRAEL) {
            ++ep.m[M_magic_guardian];
            if(++ep.m[M_mizrael_fights]==1) {
                ep.m[M_mizrael_episodes]=1;
                ep.m[M_mizrael_first_wins]=ep.victories;
                ep.m[M_mizrael_first_damage]=unit_hp[U_MIZRAEL];
                ep.m[M_mizrael_last]=ep.victories==BATTLES-1;
            }
            ep.m[M_mizrael_peak_damage]=unit_hp[U_MIZRAEL];
            ep.m[M_mizrael_half]=1;
        }
    }
#endif
#ifdef MARCH_EVENTS
#ifdef EVENT_STACKS
    if(g<CAMPS && ev_index[g]>=0) {
        ep.story.pos[ev_index[g]]=-1;
        if(g>=EV_BASE) ++ep.m[M_event_defeated];
        if(ep.story.killed(g)) {
            // A respawn is a real fight, but the capital gate counts distinct armies.
            ep.remaining.toggle(site);
            ++ep.m[M_event_rekills];
            ep.clear=!MIZRAEL_ONLY && ep.remaining.size()==0;
            return;
        }
    }
#endif
    ep.story.slain[g>>6]|=flag64(g&63);
#endif
    ++ep.victories;
#ifdef ATTRITION_XP_VIEW
    // Measure the time still available after up to 50 distinct field wins.
    if(!ep.m[M_mizrael_episodes] && ep.victories<=50)
        ep.m[M_field_time]+=max(0,int(DAYS)-ep.nights);
#endif // ATTRITION_XP_VIEW
#ifdef HEALER_PACE_VIEW
    // Each field army can be defeated only once. The gatekeeper cannot
    // complete a field milestone, even if the gate is open from the start.
    if(g!=MIZRAEL) {
        if(ep.victories<=MIZRAEL_MIN_WINS)
            ep.m[M_field_headroom]+=min(60,max(0,int(DAYS)-ep.nights));
        if(ep.victories==1) {ep.m[M_nights_1]=ep.nights;ep.m[M_field_wins_1]=1;}
        if(ep.victories==40) ep.m[M_nights_40]=ep.nights;
        if(ep.victories==50) ep.m[M_nights_50]=ep.nights;
        if(ep.victories==55) ep.m[M_nights_55]=ep.nights;
    }
#endif // HEALER_PACE_VIEW
#ifdef GATE_STATS
    if(g!=MIZRAEL && ep.victories==MIZRAEL_MIN_WINS) ep.m[M_gate_nights]=ep.nights;
#endif // GATE_STATS
    ep.m[M_armored_victories]+=enemy_armored[g];
    ep.m[M_large_victories]+=enemy_large[g];
    if(g>=CITY_FIRST && g<RUIN_FIRST) {
        ++ep.m[M_guard0+g-CITY_FIRST];
        return;
    }
    ep.remaining.toggle(site);
    if(g>=CAMPS) {
#ifdef WORLD_MAGIC
        if(by_magic) {
            // A summon can eliminate a garrison. Only the leader's arrival
            // transfers the city, its land, services and income.
            ep.vacant_cities|=bit(g-CAMPS);
            ep.clear=!MIZRAEL_ONLY && ep.remaining.size()==0;
            return;
        }
#endif
        ++ep.m[M_city0+g-CAMPS];
        ep.pos=city_gate[g-CAMPS];
#ifdef HERO_EQUIPMENT
        receive_items(p,ep,GEAR_CITY+g-CAMPS,mp);
#endif
        // Last defender only. Capture grows just this city, without a payday.
        ep.land_step(1+(g-CAMPS));
    } else if(g==MIZRAEL) {
        ++ep.m[M_mizrael_wins];
        if(!by_magic) ep.pos=EMPIRE_GATE;
    } else if(g>=RUIN_FIRST) {
        int idx=g-RUIN_FIRST;
        ++ep.m[M_ruin0+idx];
        ep.m[M_ruin_income]+=ruin_gold[idx];
        ep.credit(p,ruin_gold[idx]);
#ifdef EVENT_POTIONS
        int bottle=ruin_loot[idx];
        if(p.count(bottle)==15 && ev_bottle[bottle]>=0) ++ep.m[EV_SPENT+ev_bottle[bottle]];
#endif
        p.receive(ruin_loot[idx]);
#ifdef HERO_EQUIPMENT
        receive_items(p,ep,GEAR_RUIN+idx,mp);
#endif
        EVENT(31,idx,ruin_gold[idx]);
#ifdef HERO_EQUIPMENT
        // A summon can loot a ruin while the hero is still at the counter.
        // No movement or extra decision should be required to sell this drop.
        if(by_magic && (SALE_SOURCES&(3<<GEAR_RUIN)) && shop_access[ep.pos]) autosell(p,ep);
#endif
    } else if(g==MASTER) ++ep.m[M_master_wins];
    else if(g==ELITE) ++ep.m[M_elite_wins];
    else {
        ++ep.m[M_early+region(g)];
        if(g>=DRAGONS) ++ep.m[M_dragon_wins+g-DRAGONS];
    }
    ep.clear=MIZRAEL_ONLY ? g==MIZRAEL : ep.remaining.size()==0;
}

template<bool learn>
D void night(Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    ++ep.nights;
    ep.town_offers=0;
#ifdef WORLD_MAGIC
    magic_night(ep);
#else
    #pragma unroll
    for(int j=0;j<2;j++) {
        if(!ep.remaining.has(RUIN_FIRST+j)) continue;
        u64 &h=j?ep.ruin_hp1:ep.ruin_hp0, cap=enemy_health[RUIN_FIRST+j];
        if(h!=cap) {
            #pragma unroll
            for(int i=0;i<6;i++) if(lane(h,i)) h=put(h,i,min(lane(cap,i),lane(h,i)+lane(cap,i)/5),10);
        }
    }
#endif
    mp=p.moves();
    // Recover before growth. Pay mines after both sides have expanded.
    int side=ep.land.owner(ep.pos), bonus=ep.rest_bonus(side);
#ifdef GEAR_REGEN
    ep.m[M_gear_bonus_rests]+=p.alive() && p.kit.regeneration();
#endif
    ep.m[M_own_land_rests]+=bonus && !ep.settlement();
    ep.m[M_foreign_land_rests]+=!ep.settlement() && side==2;
    ep.m[M_skill_healing]+=p.recover(bonus);
    ep.advance_land(p);
#ifdef SUPPLY_VIEW
    if(learn && ep.unused_doses) {
        agent.reward(-96*ep.unused_doses);
        ep.unused_doses=0;
    }
#endif // SUPPLY_VIEW
#ifdef PROGRESS_VIEW
    if(learn) agent.reward(-1-(ep.nights==DAYS?768:0));
#else // PROGRESS_VIEW
    if(learn) agent.reward(-4-(ep.nights==DAYS?512:0));
#endif // PROGRESS_VIEW
    EVENT(7,mp);
    if(ep.nights<DAYS && p.alive() && p.level()>p.skill_level() && p.skill_level()<SKILL_LAST)
        choose_skills<learn>(p,agent,r,ep,mp);
    event_day(p,ep,r,mp);
}

#ifdef SUSTAIN_VIEW
#ifdef HEALER_PAIR_VIEW
// Score the weaker of the two best living healers. Only group healing can
// earn full credit. Cap progress at the HP needed to survive a protected hit.
D void record_pair(const Party &p,Episode &ep) {
    int best=0,second=0;
#ifdef HEALER_GROWTH_VIEW
    int ready=0;
#endif // HEALER_GROWTH_VIEW
    for(int i=0;i<6;i++) if(p.life(i)) {
        int k=p.id(i);
        if(unit_primary[k]!=6 && unit_primary[k]!=24) continue;
        int score=min(20,2*unit_damage[k]/5);
        if(group_healer(k)) {
            int hp=p.maximum(i),next=next_rank[k];
            int goal=mitigated(unit_damage[U_MIZRAEL]+5,50)+1;
#ifdef HEALER_GROWTH_VIEW
            // Track actual and partial levels for the most advanced healer.
            // The late XP signal is independent of which slot or branch won it.
            int level=unit_level[k];
            int fraction=next?100*p.exp(i)/max(1,int(unit_threshold[k])):0;
            int growth=min(200,max(0,100*(level-4)+fraction));
            ep.m[M_field_healer_growth]=max(ep.m[M_field_healer_growth],growth);
            ep.m[M_field_healer_6]|=level>=6;
            ready+=hp>mitigated(unit_damage[U_MIZRAEL]+5,unit_armor[k]+potion_armor(p.buffs(i)|P_INVULNERABILITY));
#endif // HEALER_GROWTH_VIEW
            if(hp<goal && next)
                hp+=max(0,p.maximum_for(next,p.buffs(i))-hp)*p.exp(i)/unit_threshold[k];
            score=100-min(75,2*max(0,goal-hp));
        }
        second=max(second,min(best,score));
        best=max(best,score);
    }
    ep.m[M_pair_development]=max(ep.m[M_pair_development],second);
    ep.m[M_field_healer_pair]|=second>20;
#ifdef HEALER_GROWTH_VIEW
    ep.m[M_field_pair_ready]|=ready>=2;
#endif // HEALER_GROWTH_VIEW
}
#endif // HEALER_PAIR_VIEW
#ifdef FIELD_XP_VIEW
#ifdef FORMATION_VIEW
// The strongest remaining heal is capped. Adding more weak supports
// cannot outscore developing a second capable one.
D int reserve_healing(const Party &p) {
    int best=0,second=0;
    for(int i=0;i<6;i++) if(p.life(i)) {
        int k=p.id(i);
        if(unit_primary[k]!=6 && unit_primary[k]!=24) continue;
        int amount=unit_damage[k];
        second=max(second,min(best,amount));
        best=max(best,amount);
    }
    return min(50,second);
}
#else // FORMATION_VIEW
// Maximum remaining healing per round if the strongest healer goes down.
// Count live units only. Repeating an encounter cannot multiply this credit.
D int reserve_healing(const Party &p) {
    int total=0,strongest=0;
    for(int i=0;i<6;i++) if(p.life(i)) {
        int k=p.id(i);
        if(unit_primary[k]!=6 && unit_primary[k]!=24) continue;
        int amount=unit_damage[k];
        total+=amount;
        strongest=max(strongest,amount);
    }
    return min(50,total-strongest);
}
#endif // FORMATION_VIEW
#endif // FIELD_XP_VIEW
// A single high-water mark over won battles. No repeat credit for healing,
// swapping slots or resurrecting the same party. Use attributes, not IDs.
D int development(const Party &p) {
    int armor=0,healing=0,hp=0,periodic=0,levels=0;
    for(int i=0;i<6;i++) if(p.life(i)) {
        int k=p.id(i);
        hp+=p.maximum(i);
        levels+=min(7,int(unit_level[k]));
        armor+=unit_armor[k];
        if(group_healer(k)) healing+=unit_damage[k];
#ifdef RECOVERY_VIEW
        else if(unit_primary[k]==6 || unit_primary[k]==24) healing+=3*unit_damage[k]/4;
#endif // RECOVERY_VIEW
        if(persistent_damage(k)) periodic=max(periodic,int(unit_secondary[k]));
    }
#ifdef BALANCED_VIEW
    // Measure both sides of a sustained attack. A second non-attacking
    // back line cannot keep outscoring progress towards the gate.
    int attack=0;
    for(int i=0;i<6;i++) if(p.life(i)) {
        int k=p.id(i);
        if(unit_role[k]!=3 && (unit_role[k] || i<3))
            attack+=unit_damage[k]*(1+int(unit_twice[k]));
    }
#ifdef MIXED_VIEW
    // Incentive for sustained damage saturates once healing replenishes
    // one incoming area attack. No additional reward for redundant healers.
#ifdef RECOVERY_VIEW
#ifdef ENDURANCE_VIEW
    int coverage=5*min(100,healing)*min(160,attack)/160;
#else // ENDURANCE_VIEW
    int coverage=2*min(100,healing)*min(185,attack)/185;
#endif // ENDURANCE_VIEW
#else // RECOVERY_VIEW
    int coverage=min(128,healing)*min(235,attack)/235;
#endif // RECOVERY_VIEW
    return levels+coverage/2+min(80,armor)/2+hp/80+min(300,attack)/10+
#else // MIXED_VIEW
    return levels+min(140,healing)/5+min(80,armor)/2+hp/80+min(370,attack)/7+
#endif // MIXED_VIEW
#else // BALANCED_VIEW
    return levels+min(160,healing)/3+min(80,armor)/3+hp/70+
#endif // BALANCED_VIEW
           (faction()==F_CLANS?min(120,periodic):0);
}
D void arrival(const Combat &b,const Party &p,Episode &ep,int i) {
    int k=p.id(i),bn=p.buffs(i);
    int armor=b.armor(i,p), incoming=b.strength(0)+5;
    int hit=mitigated(incoming,armor);
    bool safe=p.life(i)>hit;
    int strength=b.hero_attack(i,p);
    ++ep.m[M_first_roster_0+roster_slot[k]];
    ep.m[M_first_safe_units]+=safe;
    ep.m[M_first_iron_skin]+=bool(bn&64);
    ep.m[M_first_strength]+=bool(bn&4);
    ep.m[M_first_accuracy]+=bool(bn&2);
    ep.m[M_first_armor_base]+=unit_armor[k];
    ep.m[M_first_rank_four]+=unit_level[k]>=4;
    ep.m[M_first_rank_five]+=unit_level[k]>=5;
    ep.m[M_first_large]+=unit_size[k]==2;
    if(group_healer(k)) {
#ifdef HEALER_SUPPLY_VIEW
        ep.m[M_first_healer_rank]+=unit_level[k];
#ifdef HEALER_GROWTH_VIEW
        int level=unit_level[k];
        if(level>=4) ++ep.m[M_first_level_4+min(3,level-4)];
        ep.m[M_max_first_healer_level]=max(ep.m[M_max_first_healer_level],level);
        if(level==5) ep.m[M_first_healer_xp_to_6]+=max(0,int(unit_threshold[k])-p.exp(i));
#endif // HEALER_GROWTH_VIEW
        ep.m[M_first_healer_hp]+=p.life(i);
        ep.m[M_first_healer_iron]+=bool(bn&64);
        ep.m[M_first_healer_damage_buff]+=bool(bn&(P_STRENGTH|P_VIGOR|P_MIGHT|P_TITAN));
        ep.m[M_first_healer_ready]+=p.life(i)>mitigated(incoming,armor+50*int(!(bn&P_INVULNERABILITY)));
#endif // HEALER_SUPPLY_VIEW
#ifdef RECOVERY_VIEW
        // Partial survival credit up to the HP needed to outlive a protected
        // hit. Progress between numeric ranks matters even after evolution.
        int hp=p.maximum(i), goal=mitigated(unit_damage[U_MIZRAEL]+5,50)+1;
        int next=next_rank[k];
        if(hp<goal && next) hp+=max(0,p.maximum_for(next,p.buffs(i))-hp)*p.exp(i)/unit_threshold[k];
        ep.healer_progress+=min(55,max(0,hp-goal+55));
#endif // RECOVERY_VIEW
        ++ep.m[M_first_group_healers];
        ep.m[M_first_warded_healers]+=bn&1;
        ep.m[M_first_safe_healers]+=safe;
        ep.m[M_first_heal_power]+=strength;
        if(safe) ep.m[M_first_safe_heal_power]+=strength;
    } else if(safe && unit_role[k]!=3) {
        ep.m[M_first_damage_power]+=strength*(1+int(unit_twice[k]));
    }
    if(persistent_damage(k)) {
        ++ep.m[M_first_damage_over_time];
        if(safe) ep.m[M_first_dot_power]=max(ep.m[M_first_dot_power],int(unit_secondary[k]));
#ifdef ATTRITION_VIEW
        ep.m[M_first_dot_level]+=unit_level[k];
        ++ep.m[M_first_dot_4+min(5,max(0,int(unit_level[k])-4))];
        ep.m[M_first_dot_armor]+=bn&1;
        ep.m[M_first_dot_iron]+=bool(bn&64);
        ep.m[M_first_dot_strength]+=bool(bn&4);
        ep.m[M_first_dot_hp]+=p.life(i);
        ep.m[M_first_dot_turns]=max(ep.m[M_first_dot_turns],(p.life(i)-1)/max(1,hit));
#ifdef ATTRITION_XP_VIEW
        ep.m[M_first_dot_both]+=(bn&65)==65;
        ep.m[M_first_dot_best]=max(ep.m[M_first_dot_best],int(unit_level[k]));
#endif // ATTRITION_XP_VIEW
#endif // ATTRITION_VIEW
    }
}
#ifdef ATTRITION_VIEW
// Peak growth across field victories, in hundredths of one level. A second
// recruit, a visit to camp or a retreat cannot collect the same credit twice.
D void record_growth(const Party &p,Episode &ep) {
    for(int i=0;i<6;i++) if(p.life(i) && large_student(p.id(i))) {
        int k=p.id(i);
        int score=100*unit_level[k]+100*p.exp(i)/max(1,int(unit_threshold[k]));
        ep.m[M_field_growth]=max(ep.m[M_field_growth],min(1000,score));
    }
}
#endif // ATTRITION_VIEW
#endif // SUSTAIN_VIEW
D void finish(Episode &ep,const Party &p) {
#ifdef HERO_EQUIPMENT
    p.kit.finish(ep.m,p.alive());
#endif
#ifdef WORLD_MAGIC
    ep.m[M_magic_active]=ep.m[M_spell_casts]!=0;
    ep.m[M_magic_wins]=ep.clear && ep.m[M_magic_active];
    ep.m[M_vacant0]=ep.vacant_cities&1;
    ep.m[M_vacant1]=(ep.vacant_cities>>1)&1;
#endif
    ep.m[M_land_tiles]=ep.land.area;
    ep.m[M_foreign_tiles]=ep.land.foreign_area;
    ep.m[M_town0_maxed]=ep.town_level(0)==5;
    ep.m[M_town1_maxed]=ep.town_level(1)==5;
    ep.m[M_territory_errors]=bool(ep.land.mines()&ep.land.foreign_mines) ||
        ep.levels!=START_LEVELS+ep.m[M_town0_upgrades]+8*ep.m[M_town1_upgrades] ||
        ep.land.cities!=int(ep.owned(0))+2*int(ep.owned(1)) ||
        ep.land.area<START_LAND || ep.land.foreign_area<START_FOREIGN_LAND ||
        ep.land.area+ep.land.foreign_area>NCELLS;
    ep.m[M_illegal_service]=!ep.temple && (ep.m[M_temple_heal] || ep.m[M_temple_revive]);
    #pragma unroll
    for(int i=0;i<24;i++) ep.m[M_left_healing+i]=p.count(i);
    ep.m[M_final_gold]=p.gold;
    #pragma unroll
    for(int i=0;i<6;i++) {
        ep.m[M_owned_gold+i]=(ep.land.mines()>>i)&1;
        ep.m[M_foreign_gold+i]=(ep.land.foreign_mines>>i)&1;
    }
    #pragma unroll
    for(int i=0;i<5;i++) ep.m[M_mana_infernal+i]=ep.mana[i];
#ifdef ATTRITION_VIEW
    ep.m[M_wins_dot]=ep.clear && ep.m[M_first_damage_over_time];
    ep.m[M_wins_dot_armor]=ep.clear && ep.m[M_first_dot_armor];
#ifdef ATTRITION_XP_VIEW
    ep.m[M_wins_dot_both]=ep.clear && ep.m[M_first_dot_both];
#ifdef FOCUSED_XP_VIEW
    // Keep winner-only aggregates distinct from the first-contact sample.
    if(ep.clear) {
        ep.m[M_successful_entry_wins]=ep.m[M_mizrael_first_wins];
        ep.m[M_successful_entry_units]=ep.m[M_mizrael_first_units];
        ep.m[M_successful_entry_level]=ep.m[M_mizrael_first_level];
        ep.m[M_successful_dot_damage]=ep.m[M_guardian_dot];
        ep.m[M_successful_rounds]=ep.m[M_mizrael_rounds];
        ep.m[M_successful_dot_strength]=ep.m[M_first_dot_strength];
        ep.m[M_successful_fight_count]=ep.m[M_mizrael_fights];
        ep.m[M_successful_entry_nights]=ep.m[M_entry_nights];
        ep.m[M_successful_entry_focus_xp]=ep.m[M_personal_xp];
        ep.m[M_successful_entry_camp_xp]=ep.m[M_student_lessons];
#ifdef ENLISTMENT_VIEW
        ep.m[M_wins_with_second]=ep.m[M_second_hire];
        ep.m[M_wins_before_second_success]=ep.m[M_wins_before_second];
        ep.m[M_wins_single_recruit]=ep.m[M_hires]==1;
#endif // ENLISTMENT_VIEW
        for(int i=0;i<32;i++) ep.m[M_successful_roster_0+i]=ep.m[M_first_roster_0+i];
    }
#endif // FOCUSED_XP_VIEW
    for(int j=0;j<3;j++) {
        bool reached=ep.m[M_first_dot_best]>=6+j;
        ep.m[M_first_dot_6plus+j]=reached;
        ep.m[M_wins_dot_6plus+j]=ep.clear && reached;
    }
#endif // ATTRITION_XP_VIEW
#endif // ATTRITION_VIEW
#ifdef HEALER_PAIR_VIEW
    ep.m[M_first_healer_pair]=ep.m[M_first_group_healers]>=2;
#ifdef HEALER_SUPPLY_VIEW
    ep.m[M_first_healer_ready_pair]=ep.m[M_first_healer_ready]>=2;
#ifdef HEALER_GROWTH_VIEW
    ep.m[M_field_wins_50]=ep.victories-ep.m[M_mizrael_wins]>=50;
    ep.m[M_field_wins_55]=ep.victories-ep.m[M_mizrael_wins]>=55;
    int four=ep.m[M_first_level_4],five=ep.m[M_first_level_5],six=ep.m[M_first_level_6];
    bool two=ep.m[M_first_group_healers]==2;
    ep.m[M_first_4_5]=two && four && five;
    ep.m[M_first_5_5]=two && five==2;
    ep.m[M_first_4_6]=two && four && six;
    ep.m[M_first_5_6]=two && five && six;
    ep.m[M_first_both_6plus]=two && six+ep.m[M_first_level_7plus]==2;
    ep.m[M_wins_level_6]=ep.clear && ep.m[M_max_first_healer_level]>=6;
#ifdef HEALER_PACE_VIEW
    ep.m[M_wins_two_healers]=ep.clear && two;
    ep.m[M_wins_5_6]=ep.clear && ep.m[M_first_5_6];
    ep.m[M_wins_both_6plus]=ep.clear && ep.m[M_first_both_6plus];
#endif // HEALER_PACE_VIEW
    for(int i=0;i<6;i++) if(p.id(i) && group_healer(p.id(i)))
        ep.m[M_max_healer_level]=max(ep.m[M_max_healer_level],int(unit_level[p.id(i)]));
#endif // HEALER_GROWTH_VIEW
#endif // HEALER_SUPPLY_VIEW
    ep.m[M_first_safe_pair]=ep.m[M_first_safe_healers]>=2;
    ep.m[M_wins_healer_pair]=ep.clear && ep.m[M_first_healer_pair];
    ep.m[M_wins_safe_pair]=ep.clear && ep.m[M_first_safe_pair];
#endif // HEALER_PAIR_VIEW
#ifdef GATE_STATS
    // Distinguish reaching the victory threshold from actually fighting the
    // guardian. The guardian himself cannot count towards unlocking his gate.
    int field_wins=ep.victories-ep.m[M_mizrael_wins];
    ep.m[M_field_wins_33]=field_wins>=33;
    ep.m[M_field_wins_40]=field_wins>=40;
    ep.m[M_field_wins_45]=field_wins>=45;
    ep.m[M_gate_unlocked]=field_wins>=MIZRAEL_MIN_WINS;
    ep.m[M_gate_early_contacts]=ep.m[M_mizrael_episodes] && ep.m[M_mizrael_first_wins]<MIZRAEL_MIN_WINS;
#endif // GATE_STATS
    ep.survivors=__popc(p.live());
    ep.m[M_alive_leader]=p.alive();
    ep.m[M_leadership_4]=p.capacity()>=4;
    ep.m[M_leadership_5]=p.capacity()>=5;
    ep.m[M_skill_pending]=max(0,min(SKILL_LAST,p.level())-p.skill_level());
    ep.m[M_hero_levels]=p.level();
    ep.m[M_full_formation]=p.load==5;
    ep.m[M_other_clear]=ep.victories-ep.m[M_mizrael_wins]==BATTLES-1;
    ep.m[M_decision_limit]=!ep.clear && !ep.lost && ep.capped();
    ep.m[M_merc_wins]=ep.clear && ep.m[M_hire_5];
    ep.m[M_item_wins]=ep.clear && ep.m[M_combat_user];
    ep.m[M_first_recruit_win]=ep.clear && ep.m[M_hires];
    bool revived=ep.m[M_potion_life] || ep.m[M_temple_revive] || ep.m[M_patriarch_revives];
#ifdef BATTLE_TOOLS
    revived|=ep.m[M_gear_raised]!=0;
#endif
    ep.m[M_revival_win]=ep.clear && revived;
    ep.m[M_chest_win]=ep.clear && ep.m[M_bag0] && ep.m[M_bag1];
    ep.m[M_artifact_win]=ep.clear && ep.m[M_artifact];
    ep.m[M_swapped_win]=ep.clear && ep.m[M_swaps];
    ep.m[M_waited_win]=ep.clear && ep.m[M_waits];
    ep.m[M_retreated_win]=ep.clear && ep.m[M_retreats];
    ep.m[M_paid_win]=ep.clear && ep.m[M_temple_cost];
    ep.m[M_level_six_win]=ep.clear && p.level()>=6;
    ep.m[M_first_promotion]=(ep.m[M_upgrades]>0);
    #pragma unroll
    for(int i=0;i<6;i++) {
        int k=unit_base[p.id(i)];
        ep.hp_left+=p.life(i);
        ep.m[M_paladins]+=(k==10 || k==11);
        ep.m[M_fire_casters]+=unit_source[k]==S_FIRE;
        ep.m[M_end_incubi]+=k==19;
        ep.m[M_end_knights]+=k==11;
    }
    ep.m[M_end_two_incubi]=ep.m[M_end_incubi]==2;
    ep.m[M_wins_two_incubi]=ep.clear && ep.m[M_end_two_incubi];
#ifdef LINEAGE_VIEW
#ifdef SUSTAIN_VIEW
    ep.m[M_wins_regenerating]=ep.clear && ep.m[M_first_regenerating];
#else // SUSTAIN_VIEW
    ep.m[M_wins_pair_controllers]=ep.clear && ep.m[M_first_pair_controllers];
    ep.m[M_wins_pair_spectral]=ep.clear && ep.m[M_first_pair_spectral];
    ep.m[M_wins_both_pairs]=ep.m[M_wins_pair_controllers] && ep.m[M_first_pair_spectral];
#endif // SUSTAIN_VIEW
#endif // LINEAGE_VIEW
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
    int mp=p.moves();
#ifdef HERO_EQUIPMENT
    receive_items(p,ep,GEAR_START,mp);
    ep.m[M_gear_initial]=ep.m[M_gear_found];
#endif
    bool new_day=true;
    int target=-1,hurt=0,depleted=0;
#ifdef WORLD_MAGIC
    // Keep the intended destination across a summoned battle. A physical
    // interception replaces it with the actual contact before engaging.
    int pending=-1;
    bool contact_magic=false;
#endif
    Sites fought;
    // The policy may hire at the gate immediately. Sample the reset before
    // construction, any recruits or formation changes, including in training.
    ep.m[M_start_solo]=(ep.pos==HOME && !p.load && p.leader==army[6] &&
        p.id(p.leader)==army[0] && p.life(p.leader)==army[1] && p.occupied()==bit(p.leader));
#ifdef MARCH_EVENTS
    event_init(ep);
#endif
    EVENT(0);
    event_day(p,ep,r,mp);
    // Reconverge before tactical combat. Let each lane run through its own
    // intervening overland turns, so battles with different lengths do not
    // interrupt the movement loop of the other lanes.
    #pragma unroll 1
    for(;;) {
        int g=-1,summoned_unit=0;
        bool forced_battle=false;
        #pragma unroll 1
        while(!ep.lost && !ep.clear && ep.nights<DAYS && !ep.capped()) {
#ifdef EVENT_BATTLES
            if(event_pending(ep)) {
                g=ep.story.forced;
                ep.story.forced=-1;
                if(!ep.remaining.has(g)) {g=-1;continue;}
                forced_battle=true;
                target=-1;
#ifdef WORLD_MAGIC
                pending=-1;
#endif
                hurt=p.wounded();
                ++ep.m[M_event_forced];
                EVENT(54,g,mp);
                break;
            }
#endif
#ifdef MARCH_EVENTS
            if(target>=0 && target<CITY_FIRST && !ep.remaining.has(target)) target=-1;
#endif
#ifdef WORLD_MAGIC
            if(pending>=0) {
                int site=pending,foe=defenders(site,ep);
                int which=magic_window<learn>(p,agent,r,ep,contact_magic?CONTACT_MAGIC:PLAN_MAGIC,foe,mp);
                if(which>0) {
                    summoned_unit=which;
                    g=site;
                    break;
                }
                pending=-1;
                if(which<0) {
                    victory(site,foe,ep,p,mp,true);
                    EVENT(42,foe,0);
                    event_changed(p,ep,r,mp);
                    target=-1;
                    if(mp==0 && !ep.capped() && !ep.clear && !ep.lost && !event_pending(ep)) {
                        if(ep.learned&BOOK_MOVES) magic_window<learn>(p,agent,r,ep,MOVE_MAGIC,-1,mp);
                        if(!mp && !ep.capped()) {night<learn>(p,agent,r,ep,mp);new_day=true;}
                    }
                    continue;
                }
                if(ep.capped()) break;
                if(contact_magic) {
                    g=site;
                    target=-1;
                    hurt=p.wounded();
                    break;
                }
            }
#endif
            if(new_day || target<0) {
                if(new_day) {
                    construct<learn>(p,agent,r,ep);
                    if(ep.capped()) break;
#ifdef WORLD_MAGIC
                    research<learn>(p,agent,r,ep);
                    if(ep.capped()) break;
#endif
                }
                new_day=false;
                manage<learn>(p,agent,r,ep,mp);
                event_changed(p,ep,r,mp);
                if(ep.capped() || ep.clear || ep.lost) break;
                if(event_pending(ep)) continue;
#ifdef MARCH_EVENTS
                if(target>=0 && target<CITY_FIRST && !ep.remaining.has(target)) target=-1;
#endif
                bool selecting=target<0;
                if(selecting) target=select_goal<learn>(p,agent,r,ep);
                if(ep.capped()) break;
                if(target<0) {
                    choice<learn>(agent,r,ep,0,-1);
                    ++ep.rests;
                    night<learn>(p,agent,r,ep,mp);
                    new_day=true;
                    continue;
                }
                hurt=(MIZRAEL_ONLY || ep.nights+ep.remaining.size()<DAYS)?p.wounded():0;
                int live=p.live();
                depleted=(live!=p.occupied()) ? 1+int(!p.alive() || __popc(live)<=2) : 0;
#ifdef WORLD_MAGIC
                if(selecting && ep.remaining.has(target) && (ep.learned&(BOOK_DAMAGE|BOOK_SUMMON))) {
                    pending=target;
                    contact_magic=false;
                    continue;
                }
#endif
            }
            // Complete a travel stretch before handling the next stop.
            bool voluntary=false;
            #pragma unroll 1
            do {
                int at=ep.pos;
                int offset=target*NCELLS+at;
#ifdef MIXED_TERRAIN
                offset+=(9*ep.land.stage+travel_profile(p,ep))*FIELD_STRIDE;
#else
                offset+=ep.land.stage*FIELD_STRIDE;
#endif
                u32 view=field[offset];
#ifdef EVENT_MOVEMENT
                view=event_compass(ep,target,view);
#endif
                int bearing=(view>>13)&7;
                int nearby=march_zone(ep,at+delta[bearing]);
                bool imminent=nearby<CAMPS && (ep.remaining.has(nearby));
                int mask=movement_mask(p,ep,1|((view&127)<<1),bearing);
                // The second bearing is a suggestion, not a forced move.
                // Keep action 0 and all legal directions. Only exchange the
                // two relative slots when a safer path is available.
                int alt=(view>>7)&7;
                if((!ECONOMY_VIEW && !depleted) || (imminent && nearby==target) || !(mask&bit(alt))) alt=0;
                if(alt && (mask&bit(alt)) && !(mask&2)) mask^=bit(alt)|2;
                int s=mask+256*hurt+1024*imminent+(alt?2048*depleted:0);
                if(ECONOMY_VIEW) {
                    // Show the alternative bearing to full parties, too.
                    // At home encode gold in place of the wound severity.
                    // Bit zero is redundant only when the straight move is legal.
                    s=mask+256*hurt+1024*imminent+(alt?2048:0);
                    if(at==HOME && p.level()<3 && (mask&1))
                        s=4096+(mask>>1)+128*min(15,p.gold/1000);
#ifdef CAMPAIGN_VIEW
#ifdef PROGRESS_VIEW
                    if(at==HOME && p.level()<3 && (mask&1)) {
#ifdef CALENDAR_VIEW
                        // Cover the whole time limit. After day 140 a late
                        // start and an expiring campaign used to look alike.
                        int band=min(7,8*ep.nights/int(DAYS))+8*(p.gold>=1500);
#else // CALENDAR_VIEW
                        int band=min(7,ep.nights/20)+8*(p.gold>=1500);
#endif // CALENDAR_VIEW
                        s=4096+(mask>>1)+128*band;
                    }
#else // PROGRESS_VIEW
                    if(at==HOME && p.level()<3 && (mask&1))
                        s=4096+(mask>>1)+128*min(15,p.gold/1250);
#endif // PROGRESS_VIEW
#endif // CAMPAIGN_VIEW
                }
                int a=choice<learn>(agent,r,ep,s,-1);
                if(a==8) {
                    voluntary=true;
#ifdef HORIZON_VIEW
                    // A player can commit to passing several days in town.
                    // There are no intervening moves, builds, purchases or battles.
                    // The last night is processed by the ordinary end-of-day code.
                    if(ep.settlement() && !ep.capped() && ep.nights+1<DAYS) {
                        int band=min(15,ep.nights/20)+16*min(15,p.gold/1000);
#ifdef BINARY_VIEW
                        band=min(15,ep.nights/20)+16*min(11,p.gold/1000);
#endif // BINARY_VIEW
                        int span=choice<learn>(agent,r,ep,DURATION_ID+band,-1);
                        int days=min(rest_days[span],DAYS-ep.nights);
                        for(int day=1;day<days && !ep.capped();day++) {
                            night<learn>(p,agent,r,ep,mp);
                            if(ep.clear || ep.lost || event_pending(ep)) break;
                        }
                        if(ep.clear || ep.lost || event_pending(ep)) {
                            ++ep.rests;
                            new_day=true;
                            break;
                        }
                    }
#endif // HORIZON_VIEW
                    ++ep.rests;
                    mp=0;
                } else {
                    if(alt) a=(a==1?alt:(a==alt?1:a));
                    a=rotate_action[bearing*8+a];
                    int dest=at+delta[a];
#if defined(MIXED_TERRAIN) && defined(WORLD_MAGIC)
                    int terrain=ground_spell(ep.land.tile(dest),p);
                    if(terrain&ep.learned&~(ep.enchantments|ep.declined_terrain))
                        magic_window<learn>(p,agent,r,ep,TERRAIN_MAGIC,-1,mp,terrain);
                    if(ep.capped()) break;
#endif
                    int contact=enter_tile(p,ep,dest,mp);
                    ep.m[M_walks]+=at!=ep.pos;
                    int change=at==ep.pos?0:1-int((view>>(16+2*a))&3);
                    if(change>0) ++ep.m[M_move_toward];
#ifdef PROGRESS_VIEW
#ifdef QUEST_VIEW
                    if(learn) agent.reward(-3*(1-change));
#else // QUEST_VIEW
                    if(learn) agent.reward(1-4*(1-change));
#endif // QUEST_VIEW
#else // PROGRESS_VIEW
                    if(learn) agent.reward(-5*(1-change));
#endif // PROGRESS_VIEW
                    EVENT(15,a,mp,1-change);
#ifdef MARCH_EVENTS
                    event_changed(p,ep,r,mp,at);
                    if(ep.clear || ep.lost || event_pending(ep)) break;
                    if((ep.pos!=at && ep.pos!=dest) ||
                       (contact>=0 && (!ep.remaining.has(contact) || march_zone(ep,dest)!=contact))) {
                        target=-1;
                        break;
                    }
                    if(target<CITY_FIRST && !ep.remaining.has(target)) target=-1;
#endif
                    if(contact>=0) {
#ifdef WORLD_MAGIC
                        if(ep.learned) {pending=contact;contact_magic=true;break;}
#endif
                        g=contact;target=-1;break;
                    }
                    int got=collect_bags(p,ep,mp);
                    if(got) {
                        event_changed(p,ep,r,mp);
                        target=-1;
                        if(ep.clear || ep.lost || event_pending(ep)) break;
#ifdef MASTERY_VIEW
                        // Only actual chest contents count. A chest empties once.
                        if(learn) for(int j=0;j<N_BAGS;j++) if(got&bit(j))
#ifdef TIERS_VIEW
                            agent.reward(1792*int((bag_items[j]>>16)&15));
#else // TIERS_VIEW
                            agent.reward(1024*int((bag_items[j]>>16)&15));
#endif // TIERS_VIEW
#endif // MASTERY_VIEW
#ifdef PROGRESS_VIEW
                        if(learn) agent.reward(64*__popc(got&~4)+288*int((got&4)!=0));
#else // PROGRESS_VIEW
                        if(learn) agent.reward(96*__popc(got&~4)+512*int((got&4)!=0));
#endif // PROGRESS_VIEW
                    }
                    if(shop_access[ep.pos] && !shop_access[at]) {
                        ++ep.m[M_merchant_visits];
                        autosell(p,ep);
                        target=-1;
                    }
                    if(trainer_access[ep.pos] && !trainer_access[at]) {
                        ++ep.m[M_trainer_visits];
                        target=-1;
                    }
                    if(merc_access[ep.pos] && !merc_access[at]) {
                        ++ep.m[M_merc_visits];
                        target=-1;
                    }
                    if(ep.city()>=0 && ep.pos!=at) target=-1;
                    if(target>=0 && mp>0 && ep.near_boss() && danger_at[ep.land.tile(at)]!=danger_at[ep.land.tile(ep.pos)]) {
                        manage<learn>(p,agent,r,ep,mp);
                        event_changed(p,ep,r,mp);
                        if(ep.clear || ep.lost || event_pending(ep)) break;
#ifdef MARCH_EVENTS
                        if(target<CITY_FIRST && !ep.remaining.has(target)) target=-1;
#endif
                        hurt=p.wounded();
                        int live=p.live();
                        depleted=(live!=p.occupied()) ? 1+int(!p.alive() || __popc(live)<=2) : 0;
                    }
                    if(ep.pos==HOME) {
                        ++ep.m[M_returns];
                        target=-1;
                    }
                }
            } while(target>=0 && mp>0 && !ep.capped());
            if(g>=0 || ep.clear || ep.lost) break;
            if(event_pending(ep)) continue;
#ifdef WORLD_MAGIC
            if(pending>=0) continue;
            if(!voluntary && !mp && (ep.learned&BOOK_MOVES))
                magic_window<learn>(p,agent,r,ep,MOVE_MAGIC,-1,mp);
#endif
            if(mp==0 && !ep.capped()) {
                // Both services are available on arrival with the last point
                // of movement, before rest clears the day's temporary effects.
                if(target<0 && (shop_access[ep.pos] || trainer_access[ep.pos] || merc_access[ep.pos])) {
                    manage<learn>(p,agent,r,ep,mp);
                    event_changed(p,ep,r,mp);
                    if(ep.clear || ep.lost) break;
                    if(event_pending(ep)) continue;
                }
                if(ep.capped()) break;
                night<learn>(p,agent,r,ep,mp);
                new_day=true;
            }
        }
        if(!__any_sync(0xffffffffu,g>=0)) break;
        if(g>=0) {
            int site=g, origin=ep.pos;
            g=defenders(site,ep);
            int loss=g==MIZRAEL?M_loss_mizrael:g>=CITY_FIRST?M_loss_city:(g==MASTER?M_loss_master:
                     (g==ELITE?M_loss_elite:M_loss_start+region(g)));
            // The last policy row may be a spell menu, not a navigation row.
#ifdef RECORD_MARCH
            ep.entry_hurt=summoned_unit?0:hurt;
#endif
            // Count only living fighters here. Death already has its own cost.
            if(!summoned_unit) {
                if(learn && !forced_battle && hurt>=2) agent.reward(hurt==3?-128:-64);
                if(!forced_battle) mp=max(0,mp-(p.moves()+1)/2);
                if(fought.has(site)) ++ep.m[M_repeat_battles];
                else fought.toggle(site);
            }
            int before=ep.m[M_upgrades];
#ifdef MASTERY_VIEW
            int xp_before=ep.m[M_xp];
#endif // MASTERY_VIEW
#ifdef LINEAGE_VIEW
            int ranks_before=ep.m[M_rankups];
#endif // LINEAGE_VIEW
#ifdef SUPPLY_VIEW
            int previous_tier=0;
            if(learn && !summoned_unit) {
                ep.unused_doses=0;
                for(int i=0;i<6;i++) if(unit_level[p.id(i)]>=4) previous_tier|=bit(i);
            }
#endif // SUPPLY_VIEW
            bool ready=false;
            if(!summoned_unit && g==ELITE) {
                int veterans=p.veterans();
                ready=veterans>=5;
                ++ep.m[M_elite_fights];
                ep.m[M_elite_entry_count]+=veterans;
                ep.m[M_elite_ready]+=ready;
            }
            ep.m[M_master_fights]+=!summoned_unit && g==MASTER;
            if(!summoned_unit && g==MIZRAEL && ++ep.m[M_mizrael_fights]==1) {
                ep.m[M_mizrael_episodes]=1;
                ep.m[M_mizrael_first_wins]=ep.victories;
                ep.m[M_mizrael_last]=ep.victories==BATTLES-1;
                ep.m[M_mizrael_first_level]=p.level();
                ep.m[M_mizrael_first_units]=__popc(p.live());
#ifdef FOCUSED_XP_VIEW
                ep.m[M_entry_nights]=ep.nights;
#endif // FOCUSED_XP_VIEW
#ifdef ATTRITION_VIEW
                ep.m[M_first_stock_armor]=potion_count(p,5);
#endif // ATTRITION_VIEW
#ifdef HEALER_SUPPLY_VIEW
                ep.m[M_first_stock_armor]=potion_count(p,5);
#endif // HEALER_SUPPLY_VIEW
                #pragma unroll
                for(int j=0;j<6;j++) if(p.life(j)) {
#ifdef LINEAGE_VIEW
#ifndef SUSTAIN_VIEW
                    // Telemetry only. Numeric rank-ups retain the game ID.
                    int number=unit_number[p.id(j)];
                    ep.m[M_first_ghosts]+=number==79;
                    ep.m[M_first_shades]+=number==174;
                    ep.m[M_first_spectral_warriors]+=number==179;
                    ep.m[M_first_dark_lords]+=number==91;
                    ep.m[M_first_armored_controllers]+=(number==79 || number==174) && (p.buffs(j)&1);
#ifdef READY_VIEW
                    int base_level=unit_level[unit_base[p.id(j)]];
#ifdef DEPTH_VIEW
                    int k=p.id(j);
                    if(learn && next_build0[k] && (base_level==3 || base_level==4)) {
                        int amount=256*p.exp(j)/unit_threshold[k];
                        if(base_level==3) ep.progress_four+=amount;
                        else ep.progress_five+=amount;
                    }
#endif // DEPTH_VIEW
                    ep.m[M_first_base_four]+=base_level>=4;
                    ep.m[M_first_base_five]+=base_level>=5;
                    ep.m[M_first_accuracy]+=bool(p.buffs(j)&2);
                    ep.m[M_first_armored_spectral]+=number==179 && (p.buffs(j)&1);
                    ep.m[M_first_accurate_controllers]+=(number==79 || number==174) && (p.buffs(j)&2);
#endif // READY_VIEW
#endif // SUSTAIN_VIEW
#endif // LINEAGE_VIEW
                    bool incubus=unit_base[p.id(j)]==19;
                    ep.m[M_mizrael_first_incubi]+=incubus;
                    ep.m[M_mizrael_first_armor]+=p.buffs(j)&1;
                    ep.m[M_guardian_party_hp]+=p.life(j);
                    ep.m[M_guardian_party_levels]+=unit_level[p.id(j)];
                    ep.m[M_mizrael_first_armored_incubi]+=incubus && (p.buffs(j)&1);
                    ep.m[M_mizrael_first_accuracy_incubi]+=incubus && (p.buffs(j)&2);
                }
                ep.m[M_mizrael_first_protected_pair]=ep.m[M_mizrael_first_armored_incubi]>=2;
#ifdef LINEAGE_VIEW
#ifndef SUSTAIN_VIEW
                ep.m[M_first_pair_controllers]=ep.m[M_first_ghosts]+ep.m[M_first_shades]>=2;
                ep.m[M_first_pair_spectral]=ep.m[M_first_spectral_warriors]>=2;
#endif // SUSTAIN_VIEW
#endif // LINEAGE_VIEW
#ifdef PROGRESS_VIEW
                // First contact only. Repeated entries earn no preparation bonus.
#ifdef STRATEGY_VIEW
                if(learn) agent.reward(256+240*ep.m[M_mizrael_first_armor]);
#else // STRATEGY_VIEW
                if(learn) agent.reward(256+64*ep.m[M_mizrael_first_armor]);
#endif // STRATEGY_VIEW
#else // PROGRESS_VIEW
#endif // PROGRESS_VIEW
            }
            bool buffed=!summoned_unit && p.doses.any();
            ep.m[M_buffed_fights]+=buffed;
            int previous_peak=ep.m[M_mizrael_peak_damage];
            int rank_before=p.rank_moves();
#ifdef HERO_EQUIPMENT
            int boots_before=p.alive()?p.kit.increased_move(army[2]):0;
#endif
            int result=battle<learn>(g,p,agent,r,ep,summoned_unit);
            if(!summoned_unit) {
                int gain=max(0,p.rank_moves()-rank_before);
                ep.m[M_rank_mp]+=gain;
#ifdef HERO_EQUIPMENT
                int extra=p.alive()?max(0,p.kit.increased_move(army[2])-boots_before):0;
                ep.m[M_gear_boot_mp]+=extra;
                gain+=extra;
#endif
                mp=min(p.moves(),mp+gain);
            }
#ifdef WORLD_MAGIC
            if(summoned_unit) {
                ep.m[M_magic_guardian_contacts]+=g==MIZRAEL;
                if(result>0) {
                    victory(site,g,ep,p,mp,true);
                    EVENT(42,g,1);
                    event_changed(p,ep,r,mp);
                    target=pending=-1;
                    if(!ep.clear && !ep.lost && !event_pending(ep) && !mp && !ep.capped()) {
                        if(ep.learned&BOOK_MOVES) magic_window<learn>(p,agent,r,ep,MOVE_MAGIC,-1,mp);
                        if(!mp && !ep.capped()) {night<learn>(p,agent,r,ep,mp);new_day=true;}
                    }
                }
            } else {
#endif
            if(learn && MIZRAEL_ONLY && g==MIZRAEL && result<=0) {
                // Credit only new damage records. Retreating and repeating an
                // identical fight cannot keep generating this shaping reward.
                int gain=ep.m[M_mizrael_peak_damage]-previous_peak;
#ifdef PROGRESS_VIEW
                agent.reward(1344*gain/unit_hp[U_MIZRAEL]);
#else // PROGRESS_VIEW
                agent.reward(256*gain/unit_hp[U_MIZRAEL]);
#endif // PROGRESS_VIEW
            }
            if(result>0) {
                int prior=ep.victories;
                victory(site,g,ep,p,mp);
#ifdef ATTRITION_VIEW
                if(!ep.m[M_mizrael_episodes]) record_growth(p,ep);
#endif // ATTRITION_VIEW
#ifdef SUSTAIN_VIEW
#ifdef HEALER_PAIR_VIEW
                if(!ep.m[M_mizrael_episodes]) record_pair(p,ep);
#endif // HEALER_PAIR_VIEW
#ifdef FIELD_XP_VIEW
                if(learn && !ep.m[M_mizrael_episodes]) {
                    if(ep.victories==1) ep.departure=ep.nights;
                    ep.backup=max(ep.backup,reserve_healing(p));
                }
#endif // FIELD_XP_VIEW
                if(learn && !ep.m[M_mizrael_episodes])
                    ep.best_development=max(ep.best_development,development(p));
#endif // SUSTAIN_VIEW
#ifdef TEMPO_VIEW
                ep.goals_since_win=0;
#endif // TEMPO_VIEW
                fought.toggle(site);
                ep.m[M_elite_ready_wins]+=ready;
                ep.m[M_buffed_wins]+=buffed;
                if(learn && prior!=ep.victories) {
                    int promoted=ep.m[M_upgrades]-before;
                    if(!MIZRAEL_ONLY) agent.reward(256+1024*ep.clear+56*promoted);
#ifdef PROGRESS_VIEW
                    else if(ep.clear) agent.reward(1984);
                    else {
#ifdef QUEST_VIEW
                        int progress=ep.victories<=MIZRAEL_MIN_WINS ? 192 : 0;
#ifdef MASTERY_VIEW
                        // Prefer battles that teach the party. No credit for a
                        // retreat or another patrol once the gate is open.
#ifdef READY_VIEW
                        // Keep the incentive for experience through the first
                        // six optional victories after the gate opens.
                        if(ep.victories<=MIZRAEL_MIN_WINS+6)
                            progress+=min(1024,ep.m[M_xp]-xp_before);
#else // READY_VIEW
                        if(progress) progress+=min(1536,ep.m[M_xp]-xp_before)/2;
#endif // READY_VIEW
#endif // MASTERY_VIEW
#ifdef RESERVE_VIEW
                        // Only actual victories before opening the gate count.
                        // Waiting and visiting the same merchant pay nothing.
#ifdef READY_VIEW
                        if(ep.victories<=MIZRAEL_MIN_WINS) progress+=24*potion_count(p,5);
#else // READY_VIEW
                        if(progress) progress+=24*potion_count(p,5);
#endif // READY_VIEW
#ifdef SIEGE_VIEW
                        // One-time reward for bringing a reserve to the gate.
                        if(ep.victories==MIZRAEL_MIN_WINS)
                            progress+=256*min(3,potion_count(p,5));
#endif // SIEGE_VIEW
#ifdef SUPPLY_VIEW
                        // Compare actual unit levels, so reviving an existing
                        // veteran cannot pay for reaching the same level twice.
                        for(int i=0;i<6;i++)
                            if(!(previous_tier&bit(i)) && unit_level[p.id(i)]>=4)
                                progress+=192;
#endif // SUPPLY_VIEW
#endif // RESERVE_VIEW
#ifdef LINEAGE_VIEW
                        // Reward changes of form, independently of the chosen unit.
                        // Numeric rank-ups keep the usual, smaller bonus.
                        int changed=promoted-(ep.m[M_rankups]-ranks_before);
#ifdef MASTERY_VIEW
                        // A single, unrepeatable incentive for a late promotion.
                        // Check the actual transformation, not a numeric level.
                        progress+=256*ep.advanced;
                        ep.advanced=0;
#endif // MASTERY_VIEW
                        progress+=192*changed;
#endif // LINEAGE_VIEW
                        agent.reward(progress+64*promoted+512*int(ep.victories==MIZRAEL_MIN_WINS));
#else // QUEST_VIEW
                        int progress=ep.victories<=MIZRAEL_MIN_WINS ? 96 : 0;
                        agent.reward(progress+80*promoted+128*int(ep.victories==MIZRAEL_MIN_WINS));
#endif // QUEST_VIEW
                    }
#else // PROGRESS_VIEW
                    else if(ep.clear) agent.reward(1536);
                    else {
                        // Bounded early preparation. No reward for sweeping
                        // late patrols. Rewards are stored in signed Q8 on 12 bits.
                        int bonus=ep.victories<=16 ? 96 : (ep.victories<=24 ? 32 : 0);
                        agent.reward(bonus+56*max(0,min(promoted,24-before)));
                    }
#endif // PROGRESS_VIEW
                }
            } else if(result==-1) {
                ep.lost=1;
                ep.m[M_last_loss]=g+1;
                ++ep.m[loss];
                if(learn) agent.reward(-256);
            } else if(result==0) {
                if(learn) agent.reward(-128);
            }
            EVENT(16,g,result);
            event_changed(p,ep,r,mp,origin);
#ifdef WORLD_MAGIC
            if(!ep.clear && !ep.lost && !event_pending(ep) && !ep.capped()) {
                if(ep.learned&BOOK_HEAL) magic_window<learn>(p,agent,r,ep,HEAL_MAGIC,-1,mp);
                if(!mp && (ep.learned&BOOK_MOVES)) magic_window<learn>(p,agent,r,ep,MOVE_MAGIC,-1,mp);
            }
#endif
            if(!ep.clear && !ep.lost && !event_pending(ep) && mp==0 && !ep.capped()) {
                night<learn>(p,agent,r,ep,mp);
                new_day=true;
            }
#ifdef WORLD_MAGIC
            }
#endif
        }
        __syncwarp();
    }
#ifdef MARCH_EVENTS
    if(learn && ep.m[M_event_wins]) agent.reward(1024);
    if(learn && ep.m[M_event_losses]) agent.reward(-256);
#endif
    if(learn && ep.capped() && !ep.clear && !ep.lost) agent.reward(-512);
    finish(ep,p);
    return ep;
}

D void collect(u64 *out,const Episode &ep) {
    collect_common(out,ep);
#ifdef HEALER_GROWTH_VIEW
    // The last four counters are maxima. Preserve the number of rounds of
    // the highest-damage fight even when the party retreated and tried again.
    #pragma unroll 1
    for(int i=0;i<M_max_healer_level;i++) sum(out+12+i,ep.m[i]);
    for(int i=M_max_healer_level;i<COUNTER_N;i++) {
        int peak=ep.m[i];
        for(int d=16;d;d>>=1) peak=max(peak,__shfl_down_sync(0xffffffffu,peak,d));
        if(!(threadIdx.x&31)) atomicMax(out+12+i,u64(peak));
    }
#else // HEALER_GROWTH_VIEW
#ifdef ATTRITION_XP_VIEW
    #pragma unroll 1
    for(int i=0;i<M_max_guardian_hit_rounds;i++) sum(out+12+i,ep.m[i]);
    for(int i=M_max_guardian_hit_rounds;i<COUNTER_N;i++) {
        int peak=ep.m[i];
        for(int d=16;d;d>>=1) peak=max(peak,__shfl_down_sync(0xffffffffu,peak,d));
        if(!(threadIdx.x&31)) atomicMax(out+12+i,u64(peak));
    }
#else // ATTRITION_XP_VIEW
    #pragma unroll 1
    for(int i=0;i<COUNTER_N;i++) sum(out+12+i,ep.m[i]);
#endif // ATTRITION_XP_VIEW
#endif // HEALER_GROWTH_VIEW
}
