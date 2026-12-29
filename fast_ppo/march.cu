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
    int codes=gated_steps[ep.pos];
    if(!codes) return mask;
    #pragma unroll
    for(int i=0;i<8;i++) {
        int d=rotate_action[bearing*8+i];
        if(!(codes&bit(d))) continue;
        int gate=zone_at[ep.pos+delta[d]];
        if(ep.remaining.has(gate)?(!p.alive() || (gate==MIZRAEL && !imperial_open(ep))):(gate>=RUIN_FIRST && gate<MIZRAEL)) mask&=~bit(i);
    }
    return mask;
}

D int enter_tile(const Party &p,Episode &ep,int dest,int &mp) {
    int zone=zone_at[dest];
    bool contact=ep.remaining.has(zone);
    if(zone>=RUIN_FIRST && zone<MIZRAEL && !contact) return -1;
    if(contact && zone>=CITY_FIRST && !p.alive()) return -1;
    if(contact && zone==MIZRAEL && !imperial_open(ep)) return -1;
    if(!contact || (site_at[dest]!=zone && zone_at[ep.pos]!=zone)) {
        ep.pos=dest;
        mp=max(0,mp-p.price_mp());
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
    if(!p.alive()) return 0;
    return int(!trainer_access[ep.pos]) | (int(!merc_access[ep.pos] && !ep.m[M_hire_5] && p.vacant())<<1)
        | (int(ep.remaining.has(RUIN_FIRST))<<2) | (int(ep.remaining.has(RUIN_FIRST+1))<<3);
}
D int landmark_mask(const Party &p,const Episode &ep) {
    int mask=(p.stock && p.alive() && !shop_access[ep.pos]);
    #pragma unroll
    for(int i=0;i<2;i++)
        if(ep.pos!=city_gate[i] && (ep.owned(i) || p.alive())) mask|=bit(1+i);
    if(ep.remaining.has(MASTER)) mask|=8;
    if(ep.remaining.has(ELITE)) mask|=16;
    if(p.bags&24) mask|=32;
    if(p.bags&32) mask|=64;
    if(p.bags&192) mask|=128;
    if(special_mask(p,ep)) mask|=256;
    return mask;
}
template<bool learn>
D int select_goal(Party &p,Agent &agent,Random &r,Episode &ep) {
    int options=0;
    #pragma unroll
    for(int j=0;j<5;j++) if(ep.remaining.section(j)) options|=bit(j);
    if(p.bags&3) options|=32;
    if(p.bags&4) options|=64;
    bool imperial=p.alive() && imperial_open(ep) && (ep.remaining.has(MIZRAEL));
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
        bool supply=stock_left(p,1)>0 && p.gold>=2100 && !shop_access[ep.pos];
        if(p.occupied()!=p.live() && available(p,4)==0) flags=0;
        else if(p.level()<3) flags=funded?1:2;
        else if(supply) flags=3;
        else if(n<12 && p.vacant()) flags=4;
        else flags=5+progress;
#ifdef QUEST_VIEW
        if(flags>=5) flags=5+(n>=12)+(n>=24);
#ifdef TEMPO_VIEW
        if(flags==7) flags=6;
        if(ep.goals_since_win>=3) flags=7;
#endif // TEMPO_VIEW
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
    int a=choice<learn>(agent,r,ep,GOAL_ID+options+512*flags,-1);
#ifdef TEMPO_VIEW
    // Repeated destination changes are expensive, but never prohibited.
    if(++ep.goals_since_win>3 && learn) agent.reward(-min(96,16*(ep.goals_since_win-3)));
#endif // TEMPO_VIEW
    ++ep.m[M_goals];
    int target;
    if(a<5) {
        target=nearest(ep.pos,a,ep.remaining.section(a));
    } else if(a==5) target=nearest(ep.pos,a,p.bags&3);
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
        int progress=ep.owned(0)+2*ep.owned(1)+4*occupied_gate+8*(p.veterans()>=5);
        if(ECONOMY_VIEW) {
            progress=(p.level()>=3 && p.gold>=2100)
                +2*(stock_left(p,1)>0 && potion_count(p,5)<2)
                +4*(p.level()<3 && p.exp(p.leader)+1<unit_threshold[p.id(p.leader)])
                +8*imperial_open(ep);
#ifdef CAMPAIGN_VIEW
            progress=(p.level()>=3 && p.gold>=2100)+2*(stock_left(p,1)>0)
                +4*(p.level()<3 && p.exp(p.leader)+1<unit_threshold[p.id(p.leader)])
                +8*imperial_open(ep);
#endif // CAMPAIGN_VIEW
#ifdef PLANNING_VIEW
            const int *budget=goal_contexts+BATTLES;
            bool mature=p.level()>=3;
            bool supply=stock_left(p,1)>=2 && ep.victories>=budget[2] && p.gold>=budget[4];
            bool study=mature?ep.victories>=budget[0]:p.exp(p.leader)+1<unit_threshold[p.id(p.leader)];
            progress=(mature && supply)+2*(!mature && stock_left(p,1)>0)+4*study+8*mature;
#endif // PLANNING_VIEW
        }
        int j=choice<learn>(agent,r,ep,LANDMARK_ID+landmarks+512*progress,-1);
        if(j==0) target=SHOP_GOAL;
        else if(j<=2) target=CITY_FIRST+j-1;
        else if(j<=4) target=MASTER+j-3;
        else if(j==5) target=nearest(ep.pos,6,(p.bags>>3)&3);
        else if(j==6) target=CAMPS+5;
        else if(j==7) target=nearest(ep.pos,7,(p.bags>>6)&3);
        else {
            if(ep.capped()) return -1;
            int extra=special_mask(p,ep), flags=(p.vacant()>0)+2*(p.level()>=3)+4*(p.gold>=500);
            int k=(extra&(extra-1))?choice<learn>(agent,r,ep,SPECIAL_ID+extra+16*flags,-1):first(extra);
            target=k==0?TRAINER_GOAL:k==1?MERC_GOAL:RUIN_FIRST+k-2;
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
D void victory(int site,int g,Episode &ep,Party &p) {
    ++ep.victories;
    ep.m[M_armored_victories]+=enemy_armored[g];
    ep.m[M_large_victories]+=enemy_large[g];
    if(g>=CITY_FIRST && g<RUIN_FIRST) {
        ++ep.m[M_guard0+g-CITY_FIRST];
        return;
    }
    ep.remaining.toggle(site);
    if(g>=CAMPS) {
        ++ep.m[M_city0+g-CAMPS];
        ep.pos=city_gate[g-CAMPS];
    } else if(g==MIZRAEL) {
        ++ep.m[M_mizrael_wins];
        ep.pos=EMPIRE_GATE;
    } else if(g>=RUIN_FIRST) {
        int idx=g-RUIN_FIRST;
        ++ep.m[M_ruin0+idx];
        ep.m[M_ruin_income]+=ruin_gold[idx];
        p.gold+=ruin_gold[idx];
        p.inv+=flag64(4*ruin_loot[idx]);
        EVENT(31,idx,ruin_gold[idx]);
    } else if(g==MASTER) ++ep.m[M_master_wins];
    else if(g==ELITE) ++ep.m[M_elite_wins];
    else {
        ++ep.m[M_early+region(g)];
        if(g>=DRAGONS) ++ep.m[M_dragon_wins+g-DRAGONS];
    }
    ep.clear=MIZRAEL_ONLY ? g==MIZRAEL : ep.remaining.size()==0;
}

template<bool learn>
D void night(Party &p,Agent &agent,Episode &ep,int &mp) {
    ++ep.nights;
    p.gold+=100;
    #pragma unroll
    for(int j=0;j<2;j++) {
        if(!ep.remaining.has(RUIN_FIRST+j)) continue;
        u64 &h=j?ep.ruin_hp1:ep.ruin_hp0, cap=enemy_health[RUIN_FIRST+j];
        if(h!=cap) {
            #pragma unroll
            for(int i=0;i<6;i++) if(lane(h,i)) h=put(h,i,min(lane(cap,i),lane(h,i)+lane(cap,i)/5),10);
        }
    }
    mp=p.moves();
    p.recover(ep.rest_bonus());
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
}

D void finish(Episode &ep,const Party &p) {
    ep.survivors=__popc(p.live());
    ep.m[M_alive_leader]=p.alive();
    ep.m[M_leadership_4]=p.level()>=3;
    ep.m[M_leadership_5]=p.level()>=6;
    ep.m[M_duke_levels]=p.level();
    ep.m[M_full_formation]=p.load==5;
    ep.m[M_other_clear]=ep.victories-ep.m[M_mizrael_wins]==BATTLES-1;
    ep.m[M_decision_limit]=!ep.clear && !ep.lost && ep.capped();
    ep.m[M_merc_wins]=ep.clear && ep.m[M_hire_5];
    ep.m[M_item_wins]=ep.clear && ep.m[M_combat_user];
    ep.m[M_first_recruit_win]=ep.clear && ep.m[M_hires];
    ep.m[M_revival_win]=ep.clear && (ep.m[M_potion_life] || ep.m[M_temple_revive]);
    ep.m[M_chest_win]=ep.clear && ep.m[M_bag0] && ep.m[M_bag1];
    ep.m[M_artifact_win]=ep.clear && ep.m[M_artifact];
    ep.m[M_swapped_win]=ep.clear && ep.m[M_swaps];
    ep.m[M_waited_win]=ep.clear && ep.m[M_waits];
    ep.m[M_retreated_win]=ep.clear && ep.m[M_retreats];
    ep.m[M_paid_win]=ep.clear && ep.m[M_temple_cost];
    ep.m[M_level_six_win]=ep.clear && ep.m[M_leadership_5];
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
    bool new_day=true;
    Sites fought;
    EVENT(0);
    // Reconverge before tactical combat. Let each lane run through its own
    // intervening overland turns, so battles with different lengths do not
    // interrupt the movement loop of the other lanes.
    #pragma unroll 1
    for(;;) {
        int g=-1,target=-1;
        int hurt=0, depleted=0;
        #pragma unroll 1
        while(!ep.lost && !ep.clear && ep.nights<DAYS && !ep.capped()) {
            if(new_day || target<0) {
                if(new_day) construct<learn>(p,agent,r,ep);
                new_day=false;
                manage<learn>(p,agent,r,ep);
                if(ep.capped()) break;
                if(target<0) target=select_goal<learn>(p,agent,r,ep);
                if(ep.capped()) break;
                if(target<0) {
                    choice<learn>(agent,r,ep,0,-1);
                    ++ep.rests;
                    night<learn>(p,agent,ep,mp);
                    new_day=true;
                    continue;
                }
                hurt=(MIZRAEL_ONLY || ep.nights+ep.remaining.size()<DAYS)?p.wounded():0;
                int live=p.live();
                depleted=(live!=p.occupied()) ? 1+int(!p.alive() || __popc(live)<=2) : 0;
            }
            // Complete a travel stretch before handling the next stop.
            #pragma unroll 1
            do {
                int at=ep.pos;
                u32 view=field[target*NCELLS+at];
                int bearing=(view>>13)&7;
                int nearby=zone_at[at+delta[bearing]];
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
                        int band=min(7,ep.nights/20)+8*(p.gold>=1500);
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
                        for(int day=1;day<days && !ep.capped();day++)
                            night<learn>(p,agent,ep,mp);
                    }
#endif // HORIZON_VIEW
                    ++ep.rests;
                    mp=0;
                } else {
                    if(alt) a=(a==1?alt:(a==alt?1:a));
                    a=rotate_action[bearing*8+a];
                    int dest=at+delta[a];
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
                    EVENT(15,a,mp);
                    if(contact>=0) {g=contact;break;}
                    int got=collect_bags(p,ep);
                    if(got) {
                        target=-1;
#ifdef PROGRESS_VIEW
                        if(learn) agent.reward(64*__popc(got&~4)+288*int((got&4)!=0));
#else // PROGRESS_VIEW
                        if(learn) agent.reward(96*__popc(got&~4)+512*int((got&4)!=0));
#endif // PROGRESS_VIEW
                    }
                    if(shop_access[ep.pos] && !shop_access[at]) {
                        ++ep.m[M_merchant_visits];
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
                    if(target>=0 && mp>0 && ep.near_boss() && danger_at[at]!=danger_at[ep.pos]) {
                        manage<learn>(p,agent,r,ep);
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
            if(g>=0) break;
            if(mp==0 && !ep.capped()) {
                // Both services are available on arrival with the last point
                // of movement, before rest clears the day's temporary effects.
                if(target<0 && (shop_access[ep.pos] || trainer_access[ep.pos] || merc_access[ep.pos]))
                    manage<learn>(p,agent,r,ep);
                if(ep.capped()) break;
                night<learn>(p,agent,ep,mp);
                new_day=true;
            }
        }
        if(!__any_sync(0xffffffffu,g>=0)) break;
        if(g>=0) {
            int site=g;
            g=defenders(site,ep);
            int loss=g==MIZRAEL?M_loss_mizrael:g>=CITY_FIRST?M_loss_city:(g==MASTER?M_loss_master:
                     (g==ELITE?M_loss_elite:M_loss_start+region(g)));
            // Count only living fighters here. Death already has its own cost.
            if(learn && hurt>=2) agent.reward(hurt==3?-128:-64);
            mp=max(0,mp-(p.moves()+1)/2);
            if(fought.has(site)) ++ep.m[M_repeat_battles];
            else fought.toggle(site);
            int before=ep.m[M_upgrades];
#ifdef SUPPLY_VIEW
            int previous_tier=0;
            if(learn) {
                ep.unused_doses=0;
                for(int i=0;i<6;i++) if(unit_level[p.id(i)]>=4) previous_tier|=bit(i);
            }
#endif // SUPPLY_VIEW
            bool ready=false;
            if(g==ELITE) {
                int veterans=p.veterans();
                ready=veterans>=5;
                ++ep.m[M_elite_fights];
                ep.m[M_elite_entry_count]+=veterans;
                ep.m[M_elite_ready]+=ready;
            }
            ep.m[M_master_fights]+=g==MASTER;
            if(g==MIZRAEL && ++ep.m[M_mizrael_fights]==1) {
                ep.m[M_mizrael_episodes]=1;
                ep.m[M_mizrael_first_wins]=ep.victories;
                ep.m[M_mizrael_last]=ep.victories==BATTLES-1;
                ep.m[M_mizrael_first_level]=p.level();
                ep.m[M_mizrael_first_units]=__popc(p.live());
                #pragma unroll
                for(int j=0;j<6;j++) if(p.life(j)) {
                    bool incubus=unit_base[p.id(j)]==19;
                    ep.m[M_mizrael_first_incubi]+=incubus;
                    ep.m[M_mizrael_first_armor]+=p.buffs(j)&1;
                    ep.m[M_guardian_party_hp]+=p.life(j);
                    ep.m[M_guardian_party_levels]+=unit_level[p.id(j)];
                    ep.m[M_mizrael_first_armored_incubi]+=incubus && (p.buffs(j)&1);
                    ep.m[M_mizrael_first_accuracy_incubi]+=incubus && (p.buffs(j)&2);
                }
                ep.m[M_mizrael_first_protected_pair]=ep.m[M_mizrael_first_armored_incubi]>=2;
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
            bool buffed=p.elixirs!=0;
            ep.m[M_buffed_fights]+=buffed;
            int previous_peak=ep.m[M_mizrael_peak_damage];
            int result=battle<learn>(g,p,agent,r,ep);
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
                victory(site,g,ep,p);
#ifdef TEMPO_VIEW
                ep.goals_since_win=0;
#endif // TEMPO_VIEW
                fought.toggle(site);
                ep.m[M_elite_ready_wins]+=ready;
                ep.m[M_buffed_wins]+=buffed;
                if(learn) {
                    int promoted=ep.m[M_upgrades]-before;
                    if(!MIZRAEL_ONLY) agent.reward(256+1024*ep.clear+56*promoted);
#ifdef PROGRESS_VIEW
                    else if(ep.clear) agent.reward(1984);
                    else {
#ifdef QUEST_VIEW
                        int progress=ep.victories<=MIZRAEL_MIN_WINS ? 192 : 0;
#ifdef RESERVE_VIEW
                        // Only actual victories before opening the gate count.
                        // Waiting and visiting the same merchant pay nothing.
                        if(progress) progress+=24*potion_count(p,5);
#ifdef SUPPLY_VIEW
                        // Compare actual unit levels, so reviving an existing
                        // veteran cannot pay for reaching the same level twice.
                        for(int i=0;i<6;i++)
                            if(!(previous_tier&bit(i)) && unit_level[p.id(i)]>=4)
                                progress+=192;
#endif // SUPPLY_VIEW
#endif // RESERVE_VIEW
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
            if(!ep.clear && !ep.lost && mp==0 && !ep.capped()) {
                night<learn>(p,agent,ep,mp);
                new_day=true;
            }
        }
        __syncwarp();
    }
    if(learn && ep.capped() && !ep.clear && !ep.lost) agent.reward(-512);
    finish(ep,p);
    return ep;
}

D void collect(u64 *out,const Episode &ep) {
    collect_common(out,ep);
    #pragma unroll 1
    for(int i=0;i<COUNTER_N;i++) sum(out+12+i,ep.m[i]);
}
