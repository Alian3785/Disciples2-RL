// Strategic opponent orders from SStack/SEvEffec. An order naming a
// particular stack or area is different from autonomous sight-based play.
// None of these functions chooses an action for a controllable field party.
D int sg_strength(const Episode &ep,int g) {
    int value=0;
    if(ep.control(g)) {
        const Party &p=ep.heroes[sg_slot(g)];
        for(int i=0;i<6;i++) if(p.life(i)) value+=p.life(i)+2*unit_damage[p.id(i)];
    } else {
        for(int j=0;j<6;j++) if(lane(ep.health(g),j))
            value+=lane(ep.health(g),j)+2*unit_damage[lane(ep.roster(g),j)];
    }
    return value;
}
D int sg_room(const Episode &ep,int g,int k,int cap) {
    int load=0,occ=0;
    for(int j=0;j<6;j++) {
        int u=lane(ep.roster(g),j);
        if(!u) continue;
        int s=sg_lane(ep,g,j);
        load+=unit_size[u];
        occ|=bit(s);
        if(unit_size[u]==2) occ|=bit(col(s)+3);
    }
    if(load+unit_size[k]>cap) return -1;
    int mask=(unit_size[k]==2?7&~(occ|(occ>>3)):63&~occ);
    if(!mask) return -1;
    int best=mask&(unit_role[k]==0?7:56);
    return first(best?best:mask);
}
D int sg_guard_capacity(const Episode &ep,int f) {
    return f<SG_CAPS?6:min(6,1+ep.town_level(f-SG_CAPS));
}
D void sg_empty_guard(Episode &ep,int g) {
    // On capture, a defeated garrison no longer belongs to the new owner.
    // In particular, it cannot be raised with another faction's gold.
    if(!ep.exists(g)) ep.troops[g]=ep.life[g]=ep.formation_bits[g]=0;
}
SG_FN bool sg_grow_army(Episode &ep,int g,int k,int s) {
    for(int j=0;j<6;j++) if(!lane(ep.roster(g),j)) {
        ep.troops[g]=put(ep.troops[g],j,k,10);
        ep.life[g]=put(ep.life[g],j,unit_hp[k],10);
        ep.formation_bits[g]=int(put(ep.formation_bits[g],j,s,4));
        ep.army_xp[6*g+j]=0;
        if(!ep.exists(g) && g>=SG_FIELDS && g<RUIN_FIRST) ep.place(g,sg_fgate[g-SG_FIELDS]);
        ep.note(65,g,k);
        return true;
    }
    return false;
}
SG_FN void sg_supply(Episode &ep,int g,int f) {
    int side=ep.side[g];
    if(side<2 || f<0 || ep.owner(f)!=side) return;
    bool post=g>=SG_FIELDS && g<RUIN_FIRST;
    int cap=post?sg_guard_capacity(ep,f):sg_data(g,6);
    if(!cap) return;
    if(post) sg_empty_guard(ep,g);
    u64 hp=ep.health(g);
    for(int j=0;j<6;j++) if(lane(ep.roster(g),j)) {
        int k=lane(ep.roster(g),j);
        if(!lane(hp,j) && ep.ai_gold[side]>=unit_revive[k]) {
            ep.ai_gold[side]-=unit_revive[k]; hp=put(hp,j,1,10);
        }
        if(lane(hp,j) && unit_heal[k]>0) {
            int heal=min(unit_hp[k]-lane(hp,j),ep.ai_gold[side]/unit_heal[k]);
            hp=put(hp,j,lane(hp,j)+heal,10);ep.ai_gold[side]-=heal*unit_heal[k];
        }
    }
    if(hp!=ep.health(g)) {ep.set_health(g,hp);ep.note(68,g);}
    for(int i=0;i<3;i++) {
        int hand=sg_room(ep,g,sg_ai_fighter[side],cap);
        if(hand<0) break;
        bool range=hand>=3;
        int k=range?sg_ai_mage[side]:sg_ai_fighter[side];
        int cost=range?sg_ai_archer[side]:sg_ai_hire[side];
        if(cost>ep.ai_gold[side] || !sg_grow_army(ep,g,k,hand)) break;
        ep.ai_gold[side]-=cost;
        ++ep.m[M_ai_recruits];
    }
}
SG_FN int sg_way(Episode &ep,int g,Random &r) {
    int order=ep.order[g],from=ep.at[g],side=ep.side[g],target=ep.target[g];
    if(order==2 || !order || ep.still(g)) return -1;
    int r1=sg_data(g,5),radius=max(1,r1);
    bool stack=target>=0 && target<256 && ep.exists(target);
    if(order==4 && stack && !ep.still(target)) return ep.at[target];
    if(order==8 || order==9) {
        if(target>=256 && target<512 && !sg_inside(from,target-256)) return SG_ZONE+target-256;
        if(order==8) return -1;
    }
    if(order==5 && stack && sg_gap(from,ep.at[target])>1) return ep.at[target];
    if(order==6 && target>=512 && target<512+SG_FORTS && ep.owner(target-512)!=side)
        return sg_fgate[target-512];
    int objective=-1,best=10000;
    bool guard=(order==3 || order==9 || order==5);
    bool anger=order==10 || order==4;
    int strength=sg_strength(ep,g);
    // Standing patrols engage approaching parties but stay near their post.
    int origin=sg_data(g,0);
    int own=ep.fort(g);
    int bulk=0;
    for(int j=0;j<6;j++) if(lane(ep.health(g),j)) bulk+=unit_hp[lane(ep.roster(g),j)];
    if(!anger && !guard && side>=2 && 2*strength<bulk && own<0) {
        for(int f=0;f<SG_FORTS;f++) if(ep.owner(f)==side) {
            int d=ep.dist(sg_fgate[f],from);
            if(d<best && d<255) {best=d;objective=sg_fgate[f];}
        }
        if(objective>=0) return objective;
    }
    #pragma unroll 1
    for(int w=0;w<SG_WORDS;w++) {
        u64 choices=ep.shifted[w]|ep.near_start(from,guard?2:(anger?max(radius,10):radius),w);
        #pragma unroll 1
        for(;choices;choices&=choices-1) {
            int h=64*w+__ffsll(choices)-1;
            if(!ep.hostile(h,side) || (h>=SG_FIELDS && h<SG_FIRST) || sg_data(h,10)==4) continue;
            int tile=ep.at[h],d=sg_gap(from,tile);
            if(!d || d>(anger?max(radius,10):radius) || (guard && d>2)) continue;
            if(guard && origin>=0 && sg_gap(origin,tile)>radius) continue;
            int travel=ep.dist(tile,from);
            if(travel>2*d+2) continue;
            int cost=16*travel;
            if(!anger && sg_strength(ep,h)*4>5*strength && d>1) continue;
            if(ep.side[h] && !guard) cost-=18;
            if(cost<best) {best=cost;objective=tile;}
        }
    }
    if(ep.bar_hp && sg_gap(from,ep.bar_at)<=min(radius,guard?2:10) &&
       !sg_fort[ep.bar_at] && ep.field(ep.bar_at)<0 && 16*sg_gap(from,ep.bar_at)<best)
        return ep.bar_at;
    if(guard) {
        if(objective>=0) return objective;
        if(order==3 && origin>=0 && sg_gap(from,origin)>1 && ep.field(origin)<0) return origin;
        return -1;
    }
    for(int f=SG_CAPS;f<SG_FORTS;f++) {
        int tile=sg_fgate[f];
        if(ep.owner(f)==side || sg_gap(tile,from)>radius) continue;
        int d=ep.dist(tile,from),cost=16*d-28;
        if(cost<best && (anger || !ep.exists(SG_FIELDS+f) || sg_strength(ep,SG_FIELDS+f)<=strength)) {
            best=cost;objective=tile;
        }
    }
    if(objective>=0) return objective;
    if(order==4 && !stack) ep.order[g]=1;
    // Unassigned free actors head for an exploration waypoint, not the
    // unseen player. Reconsider sightings and objectives on the next turn.
    if(ep.roam[g]<0 || ep.dist(ep.roam[g],from)<=1) {
        ep.roam[g]=-1;
        for(int j=0;j<10;j++) {
            int tile=r.range(NCELLS);
            if(ep.walk(tile) && ep.dist(tile,from)<255) {ep.roam[g]=tile;break;}
        }
    }
    return ep.roam[g];
}
D int sg_ai_profile(const Episode &ep,int g) {
    // Use full movement units with doubled ground costs, like sg_stride.
    // The dead-leader profile also removes road discounts and flight.
    return sg_leader_alive(ep,g)?(sg_data(g,8)?0:4):20;
}
SG_FN int sg_path_ai(const Episode &ep,int g,int goal,int mp,int previous) {
    int from=ep.at[g];
    if(goal<0 || from<0) return -1;
    int profile=sg_ai_profile(ep,g);
    bool fly=profile==0,water=sg_data(g,9);
    int dir=sg_next_step(ep,goal,from,!fly);
    if(dir>=8) return -1;
    // The difference between terrain fees is less than one unit of
    // distance (12). A free, affordable static optimum cannot be beaten.
    int fastest=from+delta[dir],ground=travel_terrain[fastest];
    if(fastest!=previous && ep.field(fastest)<0 && (!water || ground==T_WATER)
        && tile_cost[profile+ground]<=mp) return fastest;
    int d=ep.dist(goal,from),best=100000,pick=-1;
    for(int mask=ep.walk(from);mask;mask&=mask-1) {
        int tile=from+delta[first(mask)],h=ep.field(tile);
        if(tile==previous || (h>=0 && !ep.hostile(h,ep.side[g]))) continue;
        if(water && travel_terrain[tile]!=T_WATER) continue;
        int price=tile_cost[profile+travel_terrain[tile]];
        int remain=ep.dist(goal,tile);
        if(remain>d) continue;
        if(price>mp && ep.ahead(tile,ep.side[g])<0 && sg_zone(ep,from,tile,ep.side[g])<0 &&
           !(ep.bar_hp && ep.bar_at==tile)) continue;
        int value=remain*12+price+(h>=0 && tile!=goal?18:0);
        if(value<best) {best=value;pick=tile;}
    }
    return pick;
}
// Both scripted controllers use the same rules. The PPO agent only decides
// whether to hire the Baroness. Knowing the mine does not reveal a hidden rod.
SG_FN int sg_rod_target(const Episode &ep,int side,int from,int sight,int &mine) {
    int goal=-1,best=255;
    int gold=side==1?ep.heroes[0].gold:ep.ai_gold[side];
    mine=-1;
    #pragma unroll 1
    for(int j=0;j<SALT_MINES;j++) {
        int owner=ep.land.rod_side[j];
        if(owner==side) continue;
        bool known=side==1?ep.scouted(sg_mines[j]):(ep.ai_mines[side]&bit(j))!=0;
        if(!known) continue;
        int tile=ep.land.rod_at[j];
        bool seen=owner && (side==1?ep.sees(tile):sg_sees(from,tile,sight));
        if(!seen && ep.land.mine(j)==side) continue;
        int target=seen?tile:SG_MINE+j;
        int d=ep.dist(target,from);
        if(d==255) continue;
        // A visible hostile rod can be broken even when the treasury is
        // empty. Otherwise travel while saving up for the installation.
        if(seen && gold<ROD_COST) d-=256;
        if(d<best) {goal=target;best=d;mine=j;}
    }
    return goal;
}
SG_FN bool sg_rod_action(Episode &ep,int side,int tile,int j) {
    if(unsigned(j)>=SALT_MINES || unsigned(tile)>=NCELLS ||
       ep.dist(SG_MINE+j,tile)!=0 || ep.land.rod_side[j]==side) return false;
    int prior=ep.land.rod_side[j];
    if(prior) {
        if(ep.land.rod_at[j]!=tile) return false;
        ep.land.remove(j);
        ++ep.m[side==1?M_removed_rods:M_ai_removed_rods];
        ep.m[M_rod_lost]+=prior==1;
        ep.note(90,j,tile,side);
    }
    int &gold=side==1?ep.heroes[0].gold:ep.ai_gold[side];
    if(gold<ROD_COST || ep.land.mine(j)==side) return prior!=0;
    gold-=ROD_COST;
    u32 before=ep.land.our_mines();
    ep.land.plant(j,tile,ep.stage,side);
    u32 after=ep.land.our_mines();
    ep.m[M_mines_gained]+=__popc(after&~before);
    ep.m[M_mines_lost]+=__popc(before&~after);
    if(side==1) {
        ++ep.m[M_rods];
        ep.m[M_spent]+=ROD_COST;
        ep.m[M_rod_replaced]+=prior!=0;
    } else ++ep.m[M_ai_rods];
    ep.note(82,j,tile,side);
    return true;
}
D bool sg_planter_alive(const Episode &ep,int g) {
#ifdef NO_AI_PLANTERS
    return false;
#else // NO_AI_PLANTERS
    if(!ep.exists(g) || !sg_planter[g]) return false;
    for(int j=0;j<6;j++)
        if(sg_lane(ep,g,j)==sg_data(g,7) && lane(ep.health(g),j)) return true;
    return false;
#endif // NO_AI_PLANTERS
}
// Do not camp on an installed rod when a safe exit exists. Pay the actual
// movement cost and avoid stacks, hostile zones, gates and the other planter.
SG_FN void sg_leave_rod(Episode &ep,int g,int &mp) {
    bool bar=g<0;
    int from=bar?ep.bar_at:ep.at[g],side=bar?1:ep.side[g];
    if(!mp || from<0) return;
    int j=__ffs(sg_touch[from])-1;
    if(j<0 || ep.land.rod_side[j]!=side || ep.land.rod_at[j]!=from) return;
    int profile=!bar && sg_data(g,8)?0:4;
    for(int q=ep.walk(from);q;q&=q-1) {
        int tile=from+delta[first(q)],fee=tile_cost[profile+travel_terrain[tile]];
        if(fee>mp || ep.field(tile)>=0 || sg_fort[tile] ||
           (!bar && ep.bar_hp && ep.bar_at==tile) || sg_zone(ep,from,tile,side)>=0 ||
           sg_entry_enemy(ep,g,tile,side)>=0) continue;
        mp-=fee;
        if(bar) {
            ep.bar_at=tile;ep.m[M_baroness_mp]+=fee;
            ep.discover(tile,5);ep.note(81,j,from,ep.bar_mp);
        } else {
            ep.place(g,tile);ep.note(60,g,from,mp);
            sg_enter(ep,g);
        }
        break;
    }
}
SG_FN bool sg_hire_planter(Episode &ep,int side) {
#ifdef NO_AI_PLANTERS
    return false;
#else // NO_AI_PLANTERS
    int g=sg_rod_hire[side],f=sg_rod_home[side];
    if(g<0 || f<0 || ep.owner(f)!=side || ep.exists(g) || ep.ai_gold[side]<sg_rod_price[side]) return false;
    for(int id:sg_planter_ids)
        if(ep.side[id]==side && ep.order[id]==1 && sg_planter_alive(ep,id)) return false;
    // S104's Imperial capital has no passable exit. Recruit at an owned
    // town in that case, never across a wall or on an occupied stack.
    int tile=-1;
    for(int post=0;post<=SG_FORTS-SG_CAPS && tile<0;post++) {
        int site=post?SG_CAPS+post-1:f,gate=sg_fgate[site];
        if(ep.owner(site)!=side || !ep.walk(gate)) continue;
#ifdef SIMPLER_TIMES
        // Edwin starts at a gate with just one exit. Leave it open until
        // the field party can depart, then hire on the vacated gate.
        if(ep.field(gate)>=0 && __popc(ep.walk(gate))==1) continue;
#endif // SIMPLER_TIMES
        if(ep.field(gate)<0 && (!ep.bar_hp || ep.bar_at!=gate)) tile=gate;
        for(int q=ep.walk(gate);tile<0 && q;q&=q-1) {
            int to=gate+delta[first(q)];
            if(ep.field(to)<0 && !sg_fort[to] && (!ep.bar_hp || ep.bar_at!=to)) tile=to;
        }
    }
    if(tile<0) return false;
    ep.ai_gold[side]-=sg_rod_price[side];
    ep.troops[g]=enemy_id[g];ep.formation_bits[g]=enemy_slot[g];ep.life[g]=sg_hp[g];
    ep.side[g]=side;ep.order[g]=sg_data(g,2);ep.target[g]=-1;
    ep.roam[g]=-1;ep.passed[g]=0;
    for(int j=0;j<6;j++) ep.army_xp[6*g+j]=0;
    u64 mask=~flag64(g&63);
    ep.defeated[g>>6]&=mask;ep.cursed[g>>6]&=mask;ep.hurt[g>>6]&=mask;
    ep.place(g,tile);ep.moveable(g);
    ++ep.m[M_ai_rod_hires];
    ep.note(61,g,tile);
    return true;
#endif // NO_AI_PLANTERS
}
D void sg_ai_cast(Episode &ep,int g,int against) {
    int side=ep.side[g];
    if(side<2 || !ep.studied[side] || (ep.ai_cast_today&bit(side)) || !ep.control(against)) return;
    int cost=100;
    if(ep.ai_mana[side]<cost) return;
    ep.ai_cast_today|=bit(side);
    ep.ai_spell=side==2?2:side==3?3:1;
    ep.ai_mana[side]-=cost;
    ++ep.m[M_ai_spells];ep.note(79,g,ep.ai_spell);
}

template<bool learn>
SG_FN bool sg_attack_at(Episode &ep,Agent &agent,Random &r,int g,int h,bool intercept=false) {
    if(h<0) return false;
    int prior=ep.selected;
    if(ep.control(h)) {
        sg_select(ep,sg_slot(h));
        if(!intercept) sg_ai_cast(ep,g,h);
        sg_engage<learn>(ep,agent,r,g,true);
        sg_select(ep,prior);
    } else if(ep.side[h]==1) {
        if(h>=SG_FIELDS && h<RUIN_FIRST) sg_defend<learn>(ep,agent,r,g,h);
    } else sg_crossfire(ep,r,g,h);
    return true;
}
template<bool learn>
SG_FN void sg_march_ai(Episode &ep,Agent &agent,Random &r,int g) {
    if(!ep.exists(g) || ep.still(g) || ep.side[g]==1 || ep.order[g]==2) return;
    if(ep.frozen(g)) {
        ++ep.m[M_frozen_turns];
        ep.note(77,g,ep.at[g]);
        return;
    }
    ++ep.m[M_ai_turns];
    int f=ep.fort(g),side=ep.side[g];
    if(f>=0) sg_supply(ep,g,f);
    int mine=-1,goal=-1;
    bool planter=side>=2 && sg_planter_alive(ep,g);
    if(planter && (ep.order[g]==1 || ep.order[g]==3)) {
        goal=sg_rod_target(ep,side,ep.at[g],sg_data(g,5),mine);
        // A scenario guard can contest local resources, but retains its post.
        if(goal>=0 && ep.order[g]==3 && sg_gap(sg_data(g,0),sg_mines[mine])>sg_data(g,5))
            goal=mine=-1;
    }
    if(goal<0) goal=sg_way(ep,g,r);
    int mp=sg_data(g,4),previous=-1;
    for(int j=0;goal>=0 && j<mp+40 && mp>0 && !ep.done() && ep.exists(g);j++) {
        int from=ep.at[g];
        if(mine>=0) {
            // Re-evaluate the exact tile as the planter sees the enemy rod.
            if(ep.land.rod_side[mine] && sg_sees(from,ep.land.rod_at[mine],sg_data(g,5)))
                goal=ep.land.rod_at[mine];
            if(!ep.dist(goal,from)) {
                sg_rod_action(ep,side,from,mine);
                break;
            }
        }
        int dest=sg_path_ai(ep,g,goal,mp,previous);
        if(dest<0) {ep.roam[g]=-1;break;}
        int cost=tile_cost[sg_ai_profile(ep,g)+travel_terrain[dest]];
        int h=ep.ahead(dest,side);
        if(h<0) h=sg_zone(ep,from,dest,side);
        if(h>=0) {
            mp=max(0,mp-(sg_data(g,4)+1)/2);
            sg_attack_at<learn>(ep,agent,r,g,h);
            if(ep.done() || !ep.exists(g) || ep.exists(h) || ep.field(dest)>=0 || ep.ahead(dest,side)>=0) break;
        } else if(ep.bar_hp && ep.bar_at==dest) {
            mp=max(0,mp-(sg_data(g,4)+1)/2);
            sg_defend<learn>(ep,agent,r,g,-1);
            if(ep.done() || !ep.exists(g) || ep.bar_hp) break;
        }
        // A pre-move fight can kill the leader or uncover another guard.
        if(h>=0) continue;
        if(cost>mp) break;
        int post=sg_fort[dest]-1;
        if(post>=0 && ep.owner(post)!=side && !sg_leader_alive(ep,g)) break;
        mp-=cost;
        if(post>=0 && ep.owner(post)!=side) sg_capture(ep,post,side,g);
        if(ep.done()) break;
        previous=from;
        ep.place(g,dest);ep.note(60,g,from,mp);
        if(ep.frozen(g)) ++ep.m[M_frozen_moves];
        int intercept=sg_entry_enemy(ep,g,dest,side);
        if(intercept>=0) {
            mp=max(0,mp-(sg_data(g,4)+1)/2);
            sg_attack_at<learn>(ep,agent,r,g,intercept,true);
            if(ep.done() || !ep.exists(g) || ep.at[g]!=dest) break;
            if(ep.exists(intercept)) mp=0;
        }
        sg_enter(ep,g);
        if(ep.at[g]!=dest || (mine<0 && !ep.dist(goal,dest))) break;
    }
    if(planter && !ep.done() && ep.exists(g)) sg_leave_rod(ep,g,mp);
}
template<bool learn>
SG_FN void sg_opponents(Episode &ep,Agent &agent,Random &r) {
    ep.ai_cast_today=0;
    for(int side=2;side<5;side++) if(SG_RACES&bit(side)) {
#ifdef NO_AI_PLANTERS
#else // NO_AI_PLANTERS
        sg_hire_planter(ep,side);
#endif // NO_AI_PLANTERS
        if(ep.craft[side]<SG_TIER-1 && ep.ai_gold[side]>=500) {
            ++ep.craft[side];ep.ai_gold[side]-=250;
        }
        if(!ep.studied[side] && ep.ai_mana[side]>=250) {
            ep.studied[side]=1;ep.ai_mana[side]-=250;
        }
    }
    // Snapshot IDs at the start of the turn, so joins and new spawns do not
    // grant a second turn. Recheck ownership before each individual move.
    u64 live[SG_WORDS];
    for(int j=0;j<SG_WORDS;j++) live[j]=ep.movers[j];
    for(int j=0;j<SG_WORDS && !ep.done();j++) {
        #pragma unroll 1
        for(u64 bits=live[j];bits && !ep.done();bits&=bits-1) {
            int g=64*j+__ffsll(bits)-1;
            sg_march_ai<learn>(ep,agent,r,g);
        }
    }
    for(int f=SG_CAPS;f<SG_FORTS;f++)
        if(ep.owner(f)>1 && ep.ai_gold[ep.owner(f)]>250)
            sg_supply(ep,SG_FIELDS+f,f);
}
D bool sg_bar_available(const Episode &ep) {
#ifdef NO_AGENT_PLANTERS
    return false;
#else // NO_AGENT_PLANTERS
    return !ep.bar_hp && ep.bar_hired_day!=ep.nights && ep.owner(SG_HOME)==1 &&
           ep.heroes[0].gold>=BARONESS_COST && !ep.done();
#endif // NO_AGENT_PLANTERS
}
SG_FN void sg_hire_bar(Episode &ep) {
    if(!sg_bar_available(ep)) return;
    ep.heroes[0].gold-=BARONESS_COST;
    ep.m[M_spent]+=BARONESS_COST;
    ep.bar_hp=unit_hp[U_BARONESS];ep.bar_mp=BARONESS_MP;
    ep.bar_at=HOME;ep.bar_hired_day=ep.nights;
    ++ep.m[M_baroness];
    ep.discover(HOME,5);
    ep.note(80,HOME,BARONESS_COST);
}
SG_FN bool sg_bar_plant(Episode &ep,int j) {
    return ep.bar_hp && ep.bar_mp>0 && sg_rod_action(ep,1,ep.bar_at,j);
}
SG_FN void sg_bar_march(Episode &ep) {
    if(!ep.bar_hp || ep.done()) return;
    for(int visit=0;visit<SALT_MINES && ep.bar_mp>0;visit++) {
        int j=-1,goal=sg_rod_target(ep,1,ep.bar_at,5,j);
        if(j<0) break;
        while(ep.dist(goal,ep.bar_at)>0) {
            int from=ep.bar_at,to=-1,d=ep.dist(goal,from),cost=999;
            int dir=sg_next_step(ep,goal,from,true);
            if(dir<8) {
                to=from+delta[dir];
                cost=tile_cost[4+travel_terrain[to]];
            } else {
                for(int q=ep.walk(from);q;q&=q-1) {
                    int tile=from+delta[first(q)];
                    if(ep.dist(goal,tile)>=d) continue;
                    int fee=tile_cost[4+travel_terrain[tile]];
                    if(fee<cost) {to=tile;cost=fee;}
                }
            }
            if(to<0 || cost>ep.bar_mp) break;
            if(ep.ahead(to,1)>=0 || sg_zone(ep,from,to,1)>=0 || sg_entry_enemy(ep,-1,to,1)>=0 ||
               ep.field(to)>=0 ||
               (sg_fort[to] && ep.owner(sg_fort[to]-1)!=1)) {
                ep.note(83,j,from);break;
            }
            ep.bar_mp-=cost;ep.bar_at=to;
            ep.m[M_baroness_mp]+=cost;
            ep.discover(to,5);ep.note(81,j,to,ep.bar_mp);
            if(ep.land.rod_side[j] && ep.sees(ep.land.rod_at[j])) goal=ep.land.rod_at[j];
        }
        if(ep.dist(goal,ep.bar_at) || !sg_bar_plant(ep,j)) break;
    }
    sg_leave_rod(ep,-1,ep.bar_mp);
}
