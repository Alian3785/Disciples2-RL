// S103 events and movement. Enemy indices are always JSON stack indices.
// Queue masks, unlike the army health planes, are indexed by the 11 movers.
D void salt_events(Party &p,Episode &ep,bool location=false,int killed=-1) {
    int triggers=location?salt_trigger[ep.pos]:0;
    // Day orders have already been applied at the start of this day.
    if(location && !(triggers&~ep.fired)) return;
    #pragma unroll 1
    for(int i=0;i<SALT_EVENTS;i++) {
        if(ep.fired&bit(i)) continue;
        const int *e=salt_effect+4*i;
        if(!(triggers&bit(i)) && e[0]!=ep.nights+1 && !(killed>=0 && e[1]==killed)) continue;
        ep.fired|=bit(i);
        for(int mask=e[2]&~ep.orders;mask;mask&=mask-1) {
            int k=first(mask),g=salt_mover[k];
            if(ep.remaining.has(g)) {
                ep.stationary.toggle(g);
                ep.moving|=bit(k);
            }
        }
        ep.orders|=e[2];
        ep.m[M_order6_starts]+=__popc(e[2]&SALT_SIEGE);
        ++ep.m[M_trigger_0+i];
        for(int mask=e[3];mask;mask&=mask-1) {
            int k=first(mask);
            if(ep.remaining.has(salt_mover[k])) ep.pending|=bit(k);
        }
        EVENT(51,i,e[2]);
    }
}

D void salt_begin(Party &p,Episode &ep) {
    p.units=p.hp=Six{};
    p.gold=SALT_GOLD;
    p.load=0;
    for(int i=0;i<6;i++) {
        p.place(i,salt_start[i],salt_hp[i]);
        if(salt_start[i] && !leader_unit(salt_start[i])) p.load+=unit_size[salt_start[i]];
    }
    ep.peak_load=p.load;
    Party &def=ep.reserve;
    def.units=def.hp=Six{};
    def.skills=def.hands=def.gold=0;
    def.inv=def.more=0;
    def.place(SALT_SLOT,SALT_GUARD,unit_hp[SALT_GUARD]);
    def.leader=SALT_SLOT;
    for(int i=0;i<5;i++) ep.m[M_credited_mana_infernal+i]=ep.mana[i]=salt_mana[i];
    for(int i=0;i<SALT_MOVERS;i++) ep.mobile[i]=salt_origin[salt_mover[i]];
    ep.stationary=ep.remaining;
    ep.best_distance=ep.distance();
    ep.m[M_gold_start]=p.gold;
    ep.m[M_salt_start]=p.level()==SALT_START_LEVEL && p.occupied()==11 && p.load==2 &&
        p.life(0)==64 && p.life(1)==195 && p.life(3)==45 && def.life(SALT_SLOT)==900;
    EVENT(0,p.moves(),ep.best_distance);
    salt_events(p,ep);
}

D bool salt_goal(const Party &p,const Episode &ep) {
    return ep.key && !ep.lost && !ep.pending && !ep.pending_fort && !ep.defending &&
           p.alive() && leader_unit(p.id(p.leader)) && salt_routes[SALT_GATE*NCELLS+ep.pos]==0;
}

// Pick a shortest step in the same tie order as script_events.advance.
// Terrain consumes AP after choosing the cell. Even the final fractional
// budget allows moving one cell. Terrain never changes static reachability.
D int salt_step_to(int target,int at) {
    int dir=salt_next[target*NCELLS+at];
    return dir<8?dir:-1;
}

D void salt_advance(Party &p,Episode &ep) {
    int active=ep.moving&~(ep.pending|ep.pending_fort);
    #pragma unroll 1
    for(;active;active&=active-1) {
        int i=first(active),g=salt_mover[i];
        int pos=ep.mobile[i],mp=salt_points[i];
        bool siege=SALT_SIEGE&bit(i);
        int target=siege?HOME:ep.pos;
        int leader=salt_hero_index[i],profile=salt_profile[i];
        if(leader>=0 && !lane(ep.health(g),leader)) profile=5;
        int start=pos;
        #pragma unroll 1
        while(mp>0 && pos!=ep.pos && pos!=target) {
            int dir=salt_step_to(target,pos);
            if(dir<0) break;
            pos+=delta[dir];
            mp-=tile_cost[4*profile+travel_terrain[pos]];
            ++ep.m[M_army_steps];
            ep.m[M_siege_steps]+=siege;
        }
        ep.mobile[i]=pos;
        if(pos==ep.pos) ep.pending|=bit(i);
        else if(pos==HOME) ep.pending_fort|=bit(i);
        else {
            // There are no scheduled city sieges in S103. A passing army
            // can still occupy a cleared city left without the party.
            int c=salt_fort[pos]-1;
            if(ep.owned(c)) ep.captured&=~bit(c);
        }
        if(pos==HOME) {
            ++ep.m[M_siege_arrivals];
            if(!ep.m[M_capital_wave]) ep.m[M_first_siege_day]=ep.nights+1;
            ep.m[M_capital_wave]=1;
        }
        if(pos!=start) EVENT(52,g,pos);
    }
    if(ep.pending_fort && !ep.reserve.live()) {
        ep.lost=ep.m[M_capital_losses]=1;
        EVENT(59,0,0);
    }
}

D void salt_night(Party &p,Episode &ep,int &mp) {
    ++ep.nights;
    ep.town_offers=0;
    int side=ep.land.owner(ep.pos);
    ep.m[M_own_land_rests]+=side==1 && !ep.settlement();
    ep.m[M_foreign_land_rests]+=side==2 && !ep.settlement();
    ep.m[M_skill_healing]+=p.recover(ep.rest_bonus(side));
    ep.reserve.recover(35);
    ep.restore_enemies();
    ep.advance_land(p);
    mp=p.moves();
    salt_advance(p,ep);
    magic_night(ep);
    salt_events(p,ep);
    EVENT(7,mp,ep.pending_fort);
}

D int salt_pickup(Party &p,Episode &ep,int &mp) {
    u64 close=(salt_bag[2*ep.pos]|(u64(salt_bag[2*ep.pos+1])<<32))&~ep.opened;
    int count=0;
    #pragma unroll 1
    for(;close;close&=close-1) {
        int i=__ffsll(close)-1;
        if(ep.remaining.has(salt_chest_guard0[i]) || ep.remaining.has(salt_chest_guard1[i])) continue;
        ep.opened|=flag64(i);
        ++count;
        ++ep.m[M_bags_opened];
        salt_take(p,ep,i,mp);
        EVENT(6,i);
    }
    return count;
}
D void salt_capture(Party &p,Episode &ep,int city) {
    ep.pos=city_gate[city];
    ep.captured|=bit(city);
    if(!(ep.town_claimed&bit(city))) {
        ep.town_claimed|=bit(city);
        ++ep.m[M_town_captures];
    }
    ep.land_step(city+1);
    EVENT(41,city);
}

D void salt_victory(int g,Party &p,Episode &ep,int &mp,bool remote) {
    if(!ep.remaining.has(g)) return;
    ep.remaining.toggle(g);
    ep.last_progress=ep.nights;
    ep.set_health(g,0);
    ++ep.victories;
    ++ep.m[M_defeat_0+g];
    int i=salt_mobile_index[g];
    if(ep.stationary.has(g)) ep.stationary.toggle(g);
    if(i>=0) {
        ep.moving&=~bit(i);
        ep.pending&=~bit(i);
        ep.pending_fort&=~bit(i);
        ep.m[M_siege_kills]+=bool(SALT_SIEGE&bit(i));
    }
    if(g==DRAGONS) {
        ep.dragon_step=ep.moves+ep.tactics;
        ep.m[M_dragon_beaten]=1;
        ep.m[M_dragon_days]=ep.nights+1;
    }
    if(g>=RUIN_FIRST) {
        int ruin=g-RUIN_FIRST;
        ++ep.m[M_ruins_cleared];
        ep.credit(p,ruin_gold[ruin]);
        ep.m[M_gold_ruins]+=ruin_gold[ruin];
        salt_take(p,ep,N_BAGS+ruin,mp);
        if(g==SALT_KEY) {
            ep.key=true;
            ep.key_step=ep.moves+ep.tactics;
            ep.m[M_key_acquired]=1;
            ep.m[M_key_days]=ep.nights+1;
            ep.best_distance=ep.distance();
        }
        EVENT(31,ruin,ruin_gold[ruin]);
    }
    int town=salt_fort[ep.location(g)]-1;
    if(town>=0 && town<=N_TOWNS && salt_contact(ep,ep.location(g))<0) {
        if(town==N_TOWNS) ep.m[M_enemy_capital]=1;
        else if(!remote && !ep.owned(town)) salt_capture(p,ep,town);
    }
    salt_events(p,ep,false,g);
    EVENT(16,g,mp);
}
