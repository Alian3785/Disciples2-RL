// S143. The only automatic enemy orders are those in campaign_events.
// The simulator checks predicates against one snapshot, then applies enabled
// effects in toggle/spawn/order/spell order, as in CampaignEventRules.
D int wild_first(u64 set) {return __ffsll(set)-1;}
D bool wild_near(int a,int b,int radius) {
    return max(abs(a/SALT_SIZE-b/SALT_SIZE),abs(a%SALT_SIZE-b%SALT_SIZE))<=radius;
}
D bool wild_matches(const Episode &ep,int e,int origin) {
    const int *index=wild_event+3*e;
    #pragma unroll 1
    for(int k=index[0];k<index[3];k++) {
        const int *cond=wild_cond+4*k;
        int a=cond[1],b=cond[2],g=cond[3];
        switch(cond[0]) {
            case 0: if((ep.nights+1)%a) return false; break;
            case 1: if(!ep.owned(a)) return false; break;
            case 2: if(!ep.spawned.has(a) || ep.remaining.has(a)) return false; break;
            case 3: if(ep.remaining.has(a)!=bool(b)) return false; break;
            case 4: if(ep.remaining.has(a)) return false; break;
            case 5: if(ep.land.area<a) return false; break;
            case 6: if(!wild_near(ep.pos,a,b) || wild_near(origin,a,b)) return false; break;
            case 7: if(!ep.remaining.has(g) || !wild_near(ep.location(g),a,b)) return false; break;
        }
    }
    return true;
}
D bool wild_goal(const Episode &ep) {
    return !ep.lost && !ep.pending && !ep.pending_fort && !ep.defending &&
           ep.owned(SHORNHELM) && (ep.enabled&flag64(WILD_WIN)) && wild_matches(ep,WILD_WIN,ep.pos);
}
D void wild_order(Episode &ep,int i,int target) {
    int g=salt_mover[i];
    if(!ep.remaining.has(g)) return;
    if(ep.stationary.has(g)) ep.stationary.toggle(g);
    ep.moving|=flag64(i);
    ep.destination[i]=target;
    if(target>=0) ep.orders|=flag64(i);
    else ep.orders&=~flag64(i);
}
D bool wild_create(Party &p,Episode &ep,int i,int target,int start,int count) {
    int g=salt_mover[i];
    if(ep.remaining.has(g)) return false;
    #pragma unroll 1
    for(int j=start;j<start+count;j++) {
        int pos=wild_spawn[j];
        if(pos==ep.pos || salt_contact(ep,pos)>=0) continue;
        ep.remaining.toggle(g);
        if(!ep.spawned.has(g)) ep.spawned.toggle(g);
        ep.mobile[i]=pos;
        ep.set_health(g,enemy_health[g]);
        ep.cursed[g>>6]&=~flag64(g&63);
        ep.pending&=~flag64(i);
        ep.pending_fort&=~flag64(i);
        wild_order(ep,i,target);
        ++ep.m[M_spawned];
        ep.m[M_allemon_seen]|=g==ALLEMON;
        ep.m[M_gumtik_seen]|=g==GUMTIK;
        EVENT(62,g,pos);
        return true;
    }
    return false;
}
D void wild_spell_hit(Party &p,Episode &ep,int amount,int element) {
    int loss=0;
    int book=p.alive()?gear_ward[p.kit.book()]:0;
    for(int j=0;j<6;j++) if(p.life(j)) {
        int id=p.id(j);
        int blocks=unit_ward[id]|unit_immune[id]|p.wards(j)|potion_ward(p.buffs(j))|book;
        if(blocks&element) continue;
        int hit=min(amount,p.life(j));
        loss+=hit;
        p.hp.set(j,p.life(j)-hit);
        ep.m[M_deaths]+=!p.life(j);
    }
    ++ep.m[M_map_spell_hits];
    ep.m[M_map_spell_damage]+=loss;
    if(!p.alive()) p.hands=0;
    if(!p.live()) ep.lost=ep.m[M_map_spell_losses]=1;
    EVENT(63,element,loss);
}
D void wild_events(Party &p,Episode &ep,Random &r,u64 check,int origin) {
    if(ep.lost || ep.clear) return;
    u64 possible=check&ep.enabled&~(ep.fired&WILD_ONCE),due=0;
    #pragma unroll 1
    for(;possible;possible&=possible-1) {
        int e=wild_first(possible);
        if(!wild_matches(ep,e,origin)) continue;
        int chance=wild_event[3*e+2];
        if(chance<100 && r.range(100)>=chance) continue;
        due|=flag64(e);
        ++ep.m[M_trigger_0+e];
        EVENT(51,e);
    }
    if(!due) return;
    ep.fired|=due;
    #pragma unroll 1
    for(int op=0;op<4;op++) {
        #pragma unroll 1
        for(u64 bits=due;bits;bits&=bits-1) {
            const int *row=wild_event+3*wild_first(bits);
            #pragma unroll 1
            for(int j=row[1];j<row[4];j++) {
                const int *act=wild_effect+5*j;
                if(*act!=op) continue;
                int a=act[1],b=act[2];
                if(op==0) {
                    if(b) ep.enabled|=flag64(a);
                    else ep.enabled&=~flag64(a);
                } else if(op==1) wild_create(p,ep,a,b,act[3],act[4]);
                else if(op==2) wild_order(ep,a,b);
                else wild_spell_hit(p,ep,a,b);
            }
        }
    }
}

D void wild_begin(Party &p,Episode &ep) {
    p.units=p.hp=Six{};
    p.gold=SALT_GOLD;
    p.load=0;
    for(int i=0;i<6;i++) {
        p.place(i,salt_start[i],salt_hp[i]);
        if(salt_start[i] && !leader_unit(salt_start[i])) p.load+=unit_size[salt_start[i]];
    }
    ep.peak_load=p.load;
    ep.stationary=ep.spawned=ep.remaining;
    ep.best_distance=ep.distance();
    #pragma unroll 1
    for(int i=0;i<=N_TOWNS;i++) {
        Party &def=ep.defenders[i];
        def.units=def.hp=Six{};
        def.skills=def.hands=def.gold=0;
        def.inv=def.more=0;
        def.leader=SALT_SLOT;
    }
    Party &guard=ep.defenders[N_TOWNS];
    guard.place(SALT_SLOT,SALT_GUARD,unit_hp[SALT_GUARD]);
    guard.load=1;
    ep.guarded=bit(N_TOWNS);
    for(int i=0;i<5;i++) ep.m[M_credited_mana_infernal+i]=ep.mana[i]=salt_mana[i];
    #pragma unroll 1
    for(int i=0;i<SALT_MOVERS;i++) ep.mobile[i]=salt_origin[salt_mover[i]];
    ep.m[M_gold_start]=p.gold;
    ep.m[M_wild_start]=p.level()==1 && p.occupied()==19 && p.load==2 &&
        p.life(0)==120 && p.life(1)==150 && p.life(4)==45 && guard.life(SALT_SLOT)==190;
    EVENT(0,p.moves(),ep.best_distance);
}

// Forecasting and movement share the exact same resolver. A party can
// intercept the march. Fractional final AP still pay for one last cell.
D int wild_destination(const Episode &ep,int i,int &steps) {
    int at=ep.mobile[i],target=ep.destination[i],mp=salt_points[i],profile=salt_profile[i];
    #pragma unroll 1
    while(mp>0 && at!=ep.pos && at!=target) {
        int dir=salt_next[target*NCELLS+at];
        if(dir>=8) break;
        at+=delta[dir];
        mp-=tile_cost[4*profile+travel_terrain[at]];
        ++steps;
    }
    return at;
}
D int wild_attacker(const Episode &ep) {
    #pragma unroll 1
    for(u64 bits=ep.moving&~(ep.pending|ep.pending_fort);bits;bits&=bits-1) {
        int i=wild_first(bits),steps=0;
        if(ep.mobile[i]!=HOME && (!(ep.orders&flag64(i)) ||
           salt_dist(HOME,ep.mobile[i])>salt_points[i])) continue;
        int at=(ep.orders&flag64(i))?wild_destination(ep,i,steps):ep.mobile[i];
        if(at==HOME) return salt_mover[i]; // MOBILE is in original stack order
    }
    return -1;
}
D void wild_fall(Party &p,Episode &ep,int site,int g) {
    if(site==N_TOWNS) {
        ep.lost=ep.m[M_capital_losses]=1;
        ++ep.m[M_loss_0+g];
    } else if(ep.owned(site)) {
        ep.captured&=~bit(site);
        ep.guarded&=~bit(site);
        Party &def=ep.defenders[site];
        def.units=def.hp=Six{};
        def.doses=Doses{};
        def.front_xp=def.back_xp=0;
        def.load=def.swaps=def.used=0;
        ++ep.m[M_town_falls];
        ep.m[M_shornhelm_falls]+=site==SHORNHELM;
    }
    EVENT(59,site,g);
}
D void wild_advance(Party &p,Episode &ep) {
    #pragma unroll 1
    for(u64 bits=ep.moving&~(ep.pending|ep.pending_fort);bits;bits&=bits-1) {
        int i=wild_first(bits),g=salt_mover[i],steps=0;
        bool ordered=ep.orders&flag64(i);
        int at=ordered?wild_destination(ep,i,steps):ep.mobile[i];
        if(steps) {
            ep.mobile[i]=at;
            ep.m[M_army_steps]+=steps;
            EVENT(52,g,at);
        }
        if(at==HOME) {
            ++ep.m[M_siege_arrivals];
            if(!ep.m[M_capital_wave]) ep.m[M_first_siege_day]=ep.nights+1;
            ep.m[M_capital_wave]=1;
        }
        if(at==ep.pos) {
            if(ordered) ep.pending|=flag64(i);
            continue;
        }
        int f=ep.settlement_at(at);
        if(!ep.controlled(f)) continue;
        if(ep.defenders[f].live()) ep.pending_fort|=flag64(i);
        else wild_fall(p,ep,f,g);
        if(ep.lost) break;
    }
}
D void wild_night(Party &p,Episode &ep,Random &r,int &mp) {
    ++ep.nights;
    ep.town_offers=0;
    ep.attempts=0;
    int side=ep.land.owner(ep.pos);
    ep.m[M_own_land_rests]+=side==1 && !ep.settlement();
    ep.m[M_foreign_land_rests]+=side==2 && !ep.settlement();
    ep.m[M_skill_healing]+=p.recover(ep.rest_bonus(side));
    #pragma unroll 1
    for(int sites=ep.guarded;sites;sites&=sites-1) {
        int i=first(sites);
        ep.defenders[i].recover(i==N_TOWNS?35:city_rest[ep.town_level(i)]);
    }
    ep.restore_enemies();
    ep.advance_land(p);
    mp=p.moves();
    wild_advance(p,ep);
    magic_night(ep);
    wild_events(p,ep,r,WILD_CALENDAR|WILD_LAND|WILD_ARMY,ep.pos);
    EVENT(7,mp,int(ep.pending_fort));
}

D int wild_pickup(Party &p,Episode &ep,int &mp) {
    int count=0;
    #pragma unroll 1
    for(int w=0;w<3;w++) {
        u32 available=salt_bag[3*ep.pos+w]&~(w==2?ep.opened_more:u32(ep.opened>>(32*(w&1))));
        #pragma unroll 1
        for(;available;available&=available-1) {
            int i=32*w+first(available);
            if(ep.remaining.has(salt_chest_guard0[i]) || ep.remaining.has(salt_chest_guard1[i])) continue;
            if(i<64) ep.opened|=flag64(i);
            else ep.opened_more|=1u<<(i-64);
            ++count;
            ++ep.m[M_bags_opened];
            salt_take(p,ep,i,mp);
            EVENT(6,i);
        }
    }
    return count;
}
D void wild_capture(Party &p,Episode &ep,Random &r,int city,int &mp) {
    if(!p.alive() || !leader_unit(p.id(p.leader)) || ep.owned(city) || salt_contact(ep,city_gate[city])>=0) return;
    ep.pos=city_gate[city];
    ep.captured|=bit(city);
    if(!(ep.town_claimed&bit(city))) {
        ep.town_claimed|=bit(city);
        ++ep.m[M_town_captures];
        if(!ep.first_city_step) ep.first_city_step=ep.moves+ep.tactics;
        ++ep.m[M_taken_0+city];
        salt_take(p,ep,N_BAGS+SALT_RUINS+city,mp);
        if(city==SHORNHELM) {
            ep.m[M_shornhelm]=1;
            ep.m[M_shornhelm_day]=ep.nights+1;
            ep.shorn_step=ep.moves+ep.tactics;
        }
    } else ++ep.m[M_city_recaptures];
    ep.land_step(city+1);
    EVENT(41,city);
    wild_events(p,ep,r,WILD_CITY|WILD_LAND,ep.pos);
}
#ifdef WILD_NEUTRAL_GAP
// Only a direct win with the living Duke against an original neutral counts.
// Check stationary before wild_victory deletes the stack. A scripted order
// permanently removes even an original map stack from that set.
D void wild_count_neutral(const Party &p,Episode &ep,int g,bool remote) {
    if(remote) return;
    ep.m[M_duke_wins_20]+=ep.nights<20;
    if(!p.alive() || !ep.stationary.has(g) || !(wild_neutrals[g>>6]&flag64(g&63))) return;
    ep.last_neutral_day=ep.nights+1;
    ++ep.m[M_neutral_wins];
    ep.m[M_neutral_wins_20]+=ep.nights<20;
}
// Charge the decision that actually ends the player's day, before processing
// hostile orders. No idle tax after the capture or when no targets remain.
D int wild_neutral_cost(Episode &ep) {
    if(ep.m[M_shornhelm] || !((ep.stationary.lo&wild_neutrals[0]) |
       (ep.stationary.mid&wild_neutrals[1]) | (ep.stationary.hi&wild_neutrals[2]))) return 0;
    int gap=ep.nights+1-ep.last_neutral_day;
    ep.m[M_longest_neutral_gap]=max(ep.m[M_longest_neutral_gap],gap);
    if(gap<=WILD_GRACE) return 0;
    int penalty=min(gap-WILD_GRACE,WILD_DAILY_CAP);
    ep.m[M_neutral_gaps]+=gap==WILD_GRACE+1;
    ep.m[M_neutral_gap_episodes]=1;
    ++ep.m[M_neutral_penalty_days];
    ep.m[M_neutral_penalty]+=penalty;
    return penalty;
}
#endif // WILD_NEUTRAL_GAP
D void wild_victory(int g,Party &p,Episode &ep,Random &r,int &mp,bool remote) {
    if(!ep.remaining.has(g)) return;
#ifdef WILD_NEUTRAL_GAP
    wild_count_neutral(p,ep,g,remote);
#endif // WILD_NEUTRAL_GAP
    ep.remaining.toggle(g);
    ep.last_progress=ep.nights;
    ep.set_health(g,0);
    ++ep.victories;
    ++ep.m[M_defeat_0+g];
    if(ep.stationary.has(g)) ep.stationary.toggle(g);
    int i=salt_mobile_index[g];
    if(i>=0) {
        ep.m[M_siege_kills]+=ep.mobile[i]==HOME;
        ep.moving&=~flag64(i);
        ep.orders&=~flag64(i);
        ep.pending&=~flag64(i);
        ep.pending_fort&=~flag64(i);
    }
    if(g==ALLEMON) {
        ep.allemon_step=ep.moves+ep.tactics;
        ep.m[M_allemon_killed]=1;
    }
    if(g==GUMTIK) {
        ep.gumtik_step=ep.moves+ep.tactics;
        ep.m[M_gumtik_killed]=1;
    }
    if(g>=RUIN_FIRST && g<WILD_FIRST) {
        int ruin=g-RUIN_FIRST;
        ++ep.m[M_ruins_cleared];
        ep.credit(p,ruin_gold[ruin]);
        ep.m[M_gold_ruins]+=ruin_gold[ruin];
        salt_take(p,ep,N_BAGS+ruin,mp);
        EVENT(31,ruin,ruin_gold[ruin]);
    }
    int town=salt_fort[ep.location(g)]-1;
    if(town==N_TOWNS && salt_contact(ep,ep.location(g))<0) ep.m[M_enemy_capital]=1;
    if(!remote && town>=0 && town<N_TOWNS) wild_capture(p,ep,r,town,mp);
    wild_events(p,ep,r,WILD_KILL,ep.pos);
    EVENT(16,g,mp);
}
