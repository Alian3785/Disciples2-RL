// Strategic actions. A landmark selects only the observed compass. The
// actor then picks each of the eight directions or ends the day. Collisions,
// battles, chests and return to the exact gate tile are handled after the move.
D int region(int g) {
    return int(g>=region_end[0])+int(g>=region_end[1])+int(g>=region_end[2])+int(g>=region_end[3]);
}
D u64 band(int j) {
    int a=j?region_end[j-1]:0;
    return flag64(region_end[j])-flag64(a);
}
// Regional choices are local bitsets. Chest bits never share the 64 camp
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

// Direct attacks on city and Imperial gates require a living Duke.
// The elite is always attackable, even by a single inexperienced unit.
D int movement_mask(const Party &p,const Episode &ep,int mask,int bearing) {
    if(p.alive()) return mask;
    int codes=gated_steps[ep.pos];
    #pragma unroll
    for(int i=0;i<8;i++) {
        int d=rotate_action[bearing*8+i];
        int gate=(codes>>(2*d))&3;
        if(gate && (ep.remaining&flag64(CITY_FIRST+gate-1))) mask&=~bit(i);
    }
    return mask;
}

D int enter_tile(const Party &p,Episode &ep,int dest,int &mp) {
    int zone=zone_at[dest];
    bool contact=zone<CAMPS && (ep.remaining&flag64(zone));
    if(contact && zone>=CITY_FIRST && !p.alive()) return -1;
    if(!contact || (site_at[dest]!=zone && zone_at[ep.pos]!=zone)) {
        ep.pos=dest;
        mp=max(0,mp-p.price_mp());
    }
    return contact?zone:-1;
}

D int landmark_mask(const Party &p,const Episode &ep) {
    int mask=(p.stock && p.alive() && !shop_access[ep.pos]);
    #pragma unroll
    for(int i=0;i<2;i++)
        if(ep.pos!=city_gate[i] && (ep.owned(i) || p.alive())) mask|=bit(1+i);
    if(ep.remaining&flag64(MASTER)) mask|=8;
    if(ep.remaining&flag64(ELITE)) mask|=16;
    if(p.bags&24) mask|=32;
    if(p.bags&32) mask|=64;
    if(p.bags&192) mask|=128;
    if(p.alive() && !trainer_access[ep.pos]) mask|=256;
    return mask;
}
template<bool learn>
D int select_goal(Party &p,Agent &agent,Random &r,Episode &ep) {
    int options=0;
    #pragma unroll
    for(int j=0;j<5;j++) if(ep.remaining&band(j)) options|=bit(j);
    if(p.bags&3) options|=32;
    if(p.bags&4) options|=64;
    bool imperial=p.alive() && (ep.remaining&flag64(MIZRAEL));
    if(ep.pos!=HOME || imperial) options|=128;
    int landmarks=landmark_mask(p,ep);
    if(landmarks) options|=256;
    // The party can be at home with no money and only guarded cities left.
    if(!options) return -1;
    int flags=(p.vacant()>0)+2*(p.occupied()!=p.live() && !potion_count(p,4))+
              4*(p.veterans()>=5)+8*(p.level()>=5);
    int a=choice<learn>(agent,r,ep,GOAL_ID+options+512*flags,-1);
    ++ep.m[M_goals];
    int target;
    if(a<5) {
        int start=a?region_end[a-1]:0;
        target=nearest(ep.pos,a,u32((ep.remaining&band(a))>>start));
    } else if(a==5) target=nearest(ep.pos,a,p.bags&3);
    else if(a==6) target=CAMPS+2;
    else if(a==7) {
        bool hostile=imperial;
        if(imperial && ep.pos!=HOME) {
            if(ep.capped()) return -1;
            int bits=(p.vacant()>0)+2*(p.occupied()!=p.live())+4*(p.veterans()>=5)
                     +8*(p.level()>=6)+16*(potion_count(p,5)>=2)+32*p.claw()
                     +64*(ep.victories*5>=4*(BATTLES-1))+128*(ep.victories==BATTLES-1);
            hostile=choice<learn>(agent,r,ep,CAPITAL_ID+bits,-1)==1;
        }
        target=hostile?MIZRAEL:GATE_GOAL;
        ep.m[M_empire_goals]+=hostile;
    }
    else {
        if(ep.capped()) return -1;
        bool occupied_gate=(ep.m[M_guard0] && !ep.owned(0)) || (ep.m[M_guard1] && !ep.owned(1));
        int progress=ep.owned(0)+2*ep.owned(1)+4*occupied_gate+8*(p.veterans()>=5);
        int j=choice<learn>(agent,r,ep,LANDMARK_ID+landmarks+512*progress,-1);
        if(j==0) target=SHOP_GOAL;
        else if(j<=2) target=CITY_FIRST+j-1;
        else if(j<=4) target=MASTER+j-3;
        else if(j==5) target=nearest(ep.pos,6,(p.bags>>3)&3);
        else if(j==6) target=CAMPS+5;
        else if(j==7) target=nearest(ep.pos,7,(p.bags>>6)&3);
        else target=TRAINER_GOAL;
    }
    EVENT(2,a,target);
    return target;
}

// Two independent formations per city. The first victory leaves the gate
// occupied and the attacker in place. The second captures it on this action.
D int defenders(int site,const Episode &ep) {
    if(site<CITY_FIRST || site==MIZRAEL) return site;
    int i=site-CITY_FIRST;
    return ep.m[M_guard0+i]?CAMPS+i:site;
}
D void victory(int site,int g,Episode &ep) {
    ++ep.victories;
    ep.m[M_armored_victories]+=enemy_armored[g];
    ep.m[M_large_victories]+=enemy_large[g];
    if(g>=CITY_FIRST && g<MIZRAEL) {
        ++ep.m[M_guard0+g-CITY_FIRST];
        return;
    }
    ep.remaining&=~flag64(site);
    if(g>=CAMPS) {
        ++ep.m[M_city0+g-CAMPS];
        ep.pos=city_gate[g-CAMPS];
    } else if(g==MIZRAEL) {
        ++ep.m[M_mizrael_wins];
        ep.pos=EMPIRE_GATE;
    } else if(g==MASTER) ++ep.m[M_master_wins];
    else if(g==ELITE) ++ep.m[M_elite_wins];
    else {
        ++ep.m[M_early+region(g)];
        if(g>=DRAGONS) ++ep.m[M_dragon_wins+g-DRAGONS];
    }
    ep.clear=!ep.remaining;
}

template<bool learn>
D void night(Party &p,Agent &agent,Episode &ep,int &mp) {
    ++ep.nights;
    p.gold=min(9999,p.gold+100);
    mp=p.moves();
    p.recover(ep.rest_bonus());
    if(learn) agent.reward(-4-(ep.nights==DAYS?512:0));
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
        int k=p.id(i);
        ep.hp_left+=p.life(i);
        ep.m[M_paladins]+=(k==10 || k==11);
        ep.m[M_fire_casters]+=unit_fire[k];
        ep.m[M_end_incubi]+=k==19;
        ep.m[M_end_knights]+=k==11;
    }
    ep.m[M_end_two_incubi]=ep.m[M_end_incubi]==2;
    ep.m[M_wins_two_incubi]=ep.clear && ep.m[M_end_two_incubi];
    EVENT(17,ep.clear,ep.lost);
}

template<bool learn>
D Episode play(Agent &agent,Random &r
#ifdef RECORD_FRONTIER
    ,u64 *trace=nullptr
#endif
) {
    Party p;
    Episode ep;
#ifdef RECORD_FRONTIER
    ep.trace=trace;
#endif
    int mp=p.moves();
    bool new_day=true;
    u64 fought=0;
    EVENT(0);
    // Reconverge before tactical combat. Let each lane run through its own
    // intervening overland turns, so battles with different lengths do not
    // interrupt the movement loop of the other lanes.
    #pragma unroll 1
    for(;;) {
        int g=-1,target=-1;
        int hurt=0;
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
                hurt=ep.nights+__popcll(ep.remaining)<DAYS?p.wounded():0;
            }
            // Complete a travel stretch before handling the next stop.
            #pragma unroll 1
            do {
                int at=ep.pos;
                u32 view=field[target*NCELLS+at];
                int bearing=(view>>13)&7;
                int nearby=zone_at[at+delta[bearing]];
                bool imminent=nearby<CAMPS && (ep.remaining&flag64(nearby));
                int mask=movement_mask(p,ep,1|((view&127)<<1),bearing);
                int s=mask+256*hurt+1024*imminent;
                int a=choice<learn>(agent,r,ep,s,-1);
                if(a==8) {
                    ++ep.rests;
                    mp=0;
                } else {
                    a=rotate_action[bearing*8+a];
                    int dest=at+delta[a];
                    int contact=enter_tile(p,ep,dest,mp);
                    ep.m[M_walks]+=at!=ep.pos;
                    int change=at==ep.pos?0:1-int((view>>(16+2*a))&3);
                    if(change>0) ++ep.m[M_move_toward];
                    if(learn) agent.reward(-5*(1-change));
                    EVENT(15,a,mp);
                    if(contact>=0) {g=contact;break;}
                    int got=collect_bags(p,ep);
                    if(got) {
                        target=-1;
                        if(learn) agent.reward(96*__popc(got&~4)+512*int((got&4)!=0));
                    }
                    if(shop_access[ep.pos] && !shop_access[at]) {
                        ++ep.m[M_merchant_visits];
                        target=-1;
                    }
                    if(trainer_access[ep.pos] && !trainer_access[at]) {
                        ++ep.m[M_trainer_visits];
                        target=-1;
                    }
                    if(ep.city()>=0 && ep.pos!=at) target=-1;
                    if(target>=0 && mp>0 && ep.near_boss() && danger_at[at]!=danger_at[ep.pos]) {
                        manage<learn>(p,agent,r,ep);
                        hurt=p.wounded();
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
                if(target<0 && (shop_access[ep.pos] || trainer_access[ep.pos]))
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
            if(fought&flag64(site)) ++ep.m[M_repeat_battles];
            fought|=flag64(site);
            int before=ep.m[M_upgrades];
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
                    bool incubus=p.id(j)==19;
                    ep.m[M_mizrael_first_incubi]+=incubus;
                    ep.m[M_mizrael_first_armor]+=p.buffs(j)&1;
                    ep.m[M_mizrael_first_armored_incubi]+=incubus && (p.buffs(j)&1);
                    ep.m[M_mizrael_first_accuracy_incubi]+=incubus && (p.buffs(j)&2);
                }
                ep.m[M_mizrael_first_protected_pair]=ep.m[M_mizrael_first_armored_incubi]>=2;
            }
            bool buffed=p.elixirs!=0;
            ep.m[M_buffed_fights]+=buffed;
            int result=battle<learn>(g,p,agent,r,ep);
            if(result>0) {
                victory(site,g,ep);
                fought&=~flag64(site);
                ep.m[M_elite_ready_wins]+=ready;
                ep.m[M_buffed_wins]+=buffed;
                if(learn) agent.reward(256+1152*ep.clear+64*(ep.m[M_upgrades]-before));
            } else if(result==-1) {
                ep.lost=1;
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
