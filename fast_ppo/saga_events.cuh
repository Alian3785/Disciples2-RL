// Scenario condition/effect interpreter. Conditions in one event are ANDed.
// Victory is issued by the source scenario's outcome command only.
SG_FN int sg_landing(const Episode &ep,int y,int x,int g,bool beside) {
    for(int r=int(beside);r<SALT_SIZE;r++) {
        for(int a=max(1,y-r);a<=min(SALT_SIZE-2,y+r);a++)
        for(int b=max(1,x-r);b<=min(SALT_SIZE-2,x+r);b++) {
            if(max(abs(y-a),abs(x-b))!=r) continue;
            int tile=a*SALT_SIZE+b,occupant=ep.field(tile);
            if(!ep.walk(tile) || (occupant>=0 && occupant!=g)) continue;
            int f=sg_fort[tile]-1;
            if(f>=0 && (beside || ep.owner(f)!=ep.side[g])) continue;
            if(sg_data(g,9) && travel_terrain[tile]!=T_WATER) continue;
            return tile;
        }
    }
    return -1;
}
SG_FN void sg_change_owner(Episode &ep,int g,int side) {
    if(!ep.exists(g) || ep.side[g]==side) return;
    int i=sg_slot(g),previous=ep.side[g];
    if(previous==1 && i>=0) {
        sg_compact(ep,g,ep.heroes[i]);
        ep.mp[i]=0;
        ep.rest_mask|=bit(i);
    }
    ep.side[g]=side;
    if(side==1 && i>=0) {
        Party &p=ep.heroes[i];
        // Returning commanders recover their own retained army, not the
        // original day-one army. No items pass to or from another leader.
        for(int j=0;j<6;j++) if(lane(ep.roster(g),j)) {
            int s=sg_lane(ep,g,j);
            p.hp.set(s,min(p.maximum(s),lane(ep.health(g),j)));
        }
        ep.mp[i]=p.moves();
        ep.rest_mask&=~bit(i);
        ep.order[g]=1;ep.target[g]=-1;
        sg_look(ep,i);
        ++ep.m[M_first_join];
    }
    ep.moveable(g);
    ++ep.m[M_party_changes];
    ep.note(63,g,previous);
}
SG_FN void sg_retire(Episode &ep,int g,bool killed) {
    if(!ep.exists(g)) return;
    int tile=ep.at[g],i=sg_slot(g);
    if(killed) {
        ep.defeated[g>>6]|=flag64(g&63);
        ep.life[g]=0;
        if(g>=SG_FIELDS && g<RUIN_FIRST) {
            // A defeated guard leaves an empty, recruitable slot even
            // when the attacker is a summon and the owner stays the same.
            ep.troops[g]=0;
            ep.formation_bits[g]=0;
            for(int j=0;j<6;j++) ep.army_xp[6*g+j]=0;
        }
        if(i>=0 && ep.side[g]==1) {
            ep.rest_mask|=bit(i);
            ep.mp[i]=0;
            ++ep.m[M_slot_loss_0+i];
            if(g==SG_DUKE) {ep.m[M_duke_lost]=1;ep.fail(1);}
            else if(SG_MISSION<=3 && g==SG_OBJECTIVE) {ep.m[M_beth_lost]=1;ep.fail(2);}
            else ++ep.m[M_side_losses];
        }
    }
    ep.place(g,-1);
    ep.moveable(g);
    ep.cursed[g>>6]&=~flag64(g&63);
    ep.hurt[g>>6]&=~flag64(g&63);
    ep.note(killed?62:67,g,tile);
}
SG_FN void sg_script_damage(Episode &ep,int g,int spell) {
    if(!ep.exists(g) || ep.still(g) || ep.protected_site(g)) return;
    int amount=spell==72?50:60,element=spell==72?S_DEATH:S_FIRE;
    bool alive=false;
    if(ep.control(g)) {
        Party &p=ep.heroes[sg_slot(g)];
        for(int j=0;j<6;j++) {
            int k=p.id(j);
            if((unit_immune[k]|unit_ward[k]|p.wards(j))&element) continue;
            if(p.life(j)) p.hp.set(j,max(0,p.life(j)-amount));
        }
        alive=p.hp.any();
        ep.record(p,73,g,spell);
    } else {
        u64 hp=ep.health(g);
        for(int j=0;j<6;j++) if(lane(hp,j)) {
            int k=lane(ep.roster(g),j);
            if(!((unit_immune[k]|unit_ward[k])&element)) hp=put(hp,j,max(0,lane(hp,j)-amount),10);
        }
        ep.set_health(g,hp);
        ep.note(69,g,-spell);alive=hp!=0;
    }
    if(!alive) sg_retire(ep,g,true);
}
SG_FN int sg_spawn(Episode &ep,int base,int loc,int side) {
#ifdef NO_AI_PLANTERS
    // S101 EV000F also spawns a regular party. Skip only its planter.
    if(sg_planter[base] && (side>=0?side:sg_data(base,1))>=2) return -1;
#endif // NO_AI_PLANTERS
    int g=base,end=base+sg_data(base,11);
    while(g<end && (ep.exists(g) || (ep.defeated[g>>6]&flag64(g&63)))) ++g;
    if(g==end) {++ep.m[M_inert_overflow];return -1;}
    if(side>=0) ep.side[g]=side;
    int dest=sg_landing(ep,sg_y[loc],sg_x[loc],g,false);
    if(dest<0) {++ep.m[M_inert_overflow];return -1;}
    ep.place(g,dest);
    ep.moveable(g);
    if(ep.still(g)) ++ep.m[M_inert_spawn];
    else ++ep.m[M_wave_stacks];
    ep.note(61,g,dest);
    return g;
}
SG_FN void sg_effect(Episode &ep,int j,int actor) {
    int kind=sg_act[j],g=sg_act[j+1],loc=sg_act[j+2],side=sg_act[j+3];
    int value=sg_act[j+4],spell=sg_act[j+7];
    if(kind==0) {
        if(value && side==1 && !ep.lost) {
            ep.clear=1;
            ep.m[M_saga_wins]=1;
            ep.terminal=7;
        } else if(!ep.clear) {
            if(SG_MISSION==7) ep.m[M_gate_fell]=1;
            ep.fail(SG_MISSION==7?4:2);
        }
        ep.note(57,ep.terminal,actor);
    } else if(kind==1) sg_spawn(ep,g,loc,side);
    else if(kind==2) sg_script_damage(ep,actor,spell);
    else if(kind==3) {
        if(g>=0) {
            int summoned=sg_spawn(ep,g,loc,side);
            if(summoned>=0 && ep.control(actor)) ep.enqueue(summoned,actor);
        } else {
            // Ground-centred Force of Fire in the opening of S101.
            for(int y=max(1,sg_y[loc]-2);y<=min(SALT_SIZE-2,sg_y[loc]+2);y++)
            for(int x=max(1,sg_x[loc]-2);x<=min(SALT_SIZE-2,sg_x[loc]+2);x++) {
                int h=ep.field(y*SALT_SIZE+x);
                if(h>=0) sg_script_damage(ep,h,spell);
            }
        }
    } else if(kind==4) sg_change_owner(ep,g,side);
    else if((kind==5 || kind==10) && ep.exists(g)) {
        if(kind==5 && !ep.exists(actor)) return;
        int tile=kind==5?ep.at[actor]:-1;
        int y=kind==5?tile/SALT_SIZE:sg_y[loc],x=kind==5?tile%SALT_SIZE:sg_x[loc];
        int dest=sg_landing(ep,y,x,g,kind==5);
        if(dest>=0) {
            int old=ep.at[g];
            ep.place(g,dest);
            if(ep.control(g)) sg_look(ep,sg_slot(g));
            ep.note(60,g,old);
        }
    } else if(kind==6 && ep.exists(g) && ep.control(actor)) ep.enqueue(g,actor);
    else if(kind==7 && g>=0) {
        if(value) ep.enabled|=bit(g);else ep.enabled&=~bit(g);
    } else if((kind==9 || kind==19) && ep.control(actor)) {
        int i=sg_slot(actor);
        if(kind==9) sg_treasure(ep.heroes[i],ep,g,ep.mp[i]);
        else {
            ep.heroes[i].quest&=~value;
            if(value==1) ep.m[M_key_delivered]=1;
            ep.record(ep.heroes[i],74,value,actor);
        }
    } else if(kind==13) {
        ep.discover(sg_waypoint[loc],sg_radius[loc],true);
        ep.note(71,loc,sg_radius[loc]);
    } else if(kind==14) {
        ep.stage=SG_PHASES-1;ep.m[M_opened_pass]=1;
        ep.land.progress.reset();
        if(SG_MISSION==4) ep.mark(3,180);
        ep.note(72,loc,ep.stage);
    } else if(kind==15) {
        ep.note(75,g,actor);
    } else if(kind==18 && ep.exists(g)) {
        ep.order[g]=sg_act[j+5];ep.target[g]=sg_act[j+6];ep.moveable(g);
        ++ep.m[M_script_orders];
        ep.note(66,g,ep.target[g]);
    } else if(kind==20) sg_retire(ep,g,false);
}
SG_FN void sg_fire(Episode &ep,int trigger,int actor,int faction,int allowed=-1) {
    // All players share one day tick. An event enabled for several sides
    // must not spawn extra copies for each seat.
    if(!(allowed&ep.enabled)) return;
    #pragma unroll 1
    for(int e=0;e<SG_EVENTS && !ep.done();e++) {
        if(!(allowed&ep.enabled&bit(e))) continue;
        int base=e*7;
        if(!(sg_event[base+6]&trigger)) continue;
        int players=sg_event[base+4];
        bool once=sg_event[base+5]!=0;
        if((once && (ep.fired&bit(e))) || (faction>=0 && !(players&bit(faction)))) continue;
        bool ok=true;
        #pragma unroll 1
        for(int j=sg_event[base];j<sg_event[base+1] && ok;j+=4) {
            int k=sg_cond[j],g=sg_cond[j+1],l=sg_cond[j+2],v=sg_cond[j+3];
            if(k==0) ok=once?ep.day()==v:ep.day()%v==0;
            if(k==2) ok=ep.exists(actor) && sg_inside(ep.at[actor],l);
            if(k==4) ok=ep.owner(g)==1;
            if(k==5) ok=(ep.defeated[g>>6]&flag64(g&63))!=0;
            if(k==14) ok=(trigger==1 || actor==g) && ep.exists(g) && (players&bit(ep.side[g])) && sg_inside(ep.at[g],l);
            if(k==16) ok=ep.control(actor) && (ep.heroes[sg_slot(actor)].quest&v) && sg_inside(ep.at[actor],l);
            if(k==17) ok=ep.exists(g);
        }
        if(!ok) continue;
        ep.fired|=bit(e);++ep.scenarios;
        ++ep.m[M_route_8+1+e];
        ep.note(70,e,actor);
        for(int j=sg_event[base+2];j<sg_event[base+3] && !ep.done();j+=8) sg_effect(ep,j,actor);
    }
}
D void sg_enter(Episode &ep,int g) {
    int tile=ep.at[g];
    if(tile<0 || ep.still(g)) return;
    // Entry events in these six scenarios are all one-shot.
    int test=sg_entry[tile]&ep.enabled&~ep.fired;
    if(test) sg_fire(ep,2,g,ep.side[g],test);
}
D void sg_killed(Episode &ep,int g,int actor) {
    sg_retire(ep,g,true);
    if(!ep.done()) sg_fire(ep,8,actor,actor<0?-1:ep.side[actor]);
}
#ifdef TOWN_FOCUS
// All counts use the same three actual fort owners as EV000B.
// Exactly one first pair per episode, even across a loss and a retake.
D void sg_town_change(Episode &ep,int f,int faction,int prior) {
    if(!(bit(f)&SG_GOALS)) return;
    int j=f==sg_opening[0]?0:f==sg_opening[1]?1:2;
    if(prior==1) {
        ep.held_since[j]=0;
        ++ep.m[M_target_lost_0+j];
    }
    if(faction!=1) return;
    ++ep.m[M_target_taken_0+j];
    ep.held_since[j]=ep.day();
    if(!ep.m[M_target_unique_0+j]) {
        ep.m[M_target_unique_0+j]=1;
        ep.mark(9+j,(DAYS-ep.day())+(j==2?320:j==1?120:0));
#ifdef TOWN_FINISH
        if(!j) ep.bonus[9]+=2000;
#endif // TOWN_FINISH
    }
    int n=__popc(SG_GOALS&ep.posts);
    if(n==2 && ep.m[M_quest_city_peak]<2) {
        int pair=ep.owner(sg_opening[2])!=1?0:ep.owner(sg_opening[1])!=1?1:2;
        ep.m[M_target_pair_0+pair]=1;
    }
}
D void sg_town_hold(Episode &ep) {
    for(int j=0;j<3;j++)
        if(ep.held_since[j] && ep.day()-ep.held_since[j]>=5 && !ep.achieved[12+j]) {
            ep.mark(12+j,120);
            ep.m[M_target_defended_0+j]=1;
        }
}
#endif // TOWN_FOCUS
SG_FN void sg_capture(Episode &ep,int f,int faction,int g) {
    int prior=ep.owner(f);
    if(prior==faction || ep.done()) return;
    if(f<SG_CAPS && prior==1) {ep.m[M_capital_fell]=1;ep.fail(3);}
    ep.side[SG_FIELDS+f]=faction;
    u32 before=ep.land.our_mines();
    ep.land.grow(f,f<SG_CAPS?CAPITAL_GROWTH:city_quota[ep.town_level(f-SG_CAPS)]*CAPTURE_PERCENT/100,faction,ep.stage);
    u32 after=ep.land.our_mines();
    ep.m[M_mines_gained]+=__popc(after&~before);
    ep.m[M_mines_lost]+=__popc(before&~after);
    ep.sync_posts();
#ifdef TOWN_FOCUS
    sg_town_change(ep,f,faction,prior);
#endif // TOWN_FOCUS
    if(faction==1) {
        ++ep.m[M_city_captures];
        sg_survey_fort(ep,f);
        sg_collect_post(ep,f,g);
        int n=__popc(SG_GOALS&ep.posts);
        if(n>ep.m[M_quest_city_peak]) {
            ep.m[M_quest_city_peak]=n;
#ifdef TOWN_FOCUS
            ep.mark(n,n==1?600:n==2?2400:6000);
            ep.m[M_target_peak_1+n-1]=1;
#else // TOWN_FOCUS
            ep.mark(n,n==1?100:180);
#endif // TOWN_FOCUS
        }
    } else ++ep.m[M_ai_captures];
    ep.note(64,SG_FIELDS+f,prior);
    sg_fire(ep,4,g,faction);
}
