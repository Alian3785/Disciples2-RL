// The genome supplies preferences only. Every action is drawn through legal[s].
enum Gene {
    REST_PCT, RUSH_WINS, RUSH_DAY, RUSH_LEVEL, RECRUIT_DAY, SPELL_LINE,
    POISON_HP, POISON_PCT, SAVE_GOLD, KILL_SCORE, AREA_SCORE, SUPPORT_SCORE,
    SECOND_HIRE, FIRST_BUILD, GARRISON, RETURN_LVL, HOME_DAYS, FIRST_HIRE,
    THIRD_HIRE, OPENING_WINS, ARMOR_PRIORITY, WAVE_POISON, HOME_LEVEL, TOWER,
    WAIT_DAYS, VETERAN, SUPPLIES, RODS, BOOK, BUILD_PIT, HERO_GUARD, DEFEND_HP,
    WARD_HOME, EXT_MAGIC, WAVE_FLOOR, FLANK, STORE_POTIONS, AVOID_MARCH, LARGE_HP, CATCH_UP,
    OIL, ASSAULT, REMOTE, SUPPORT, RESERVE_MANA, SPELL_THRESHOLD, CASTER_DELAY, NO_RUSH,
    WAVE_SPACE, BLOCK_FIRST, ARM_RELIC, CAPITAL_CASH, SIEGE_REST, CITY_READY, GUARD_RESERVE, FIELD_MAGIC,
    MAGIC_MARGIN, VENOM, SECOND_SHOP, RETAIN_GOLD, PREPARE, FOLLOW_ROAD, CONSERVE, SAFE_FORT,
    ROUTE, WIDTH=ROUTE+48
};

// Flags used by independently mutable travel and spell preferences.
enum Advance { TWO_INCUBI=1, PRECISE_PATH=2, LET_PASS=4, SEPARATE_SIEGES=8 };
enum Spells { WOLF_PACKS=1, SUMMON_AT_CITY=2, CAST_AT_CLANS=4, SAVE_FOR_BOSSES=8 };

D int weakest(const Party &p,int targets) {
    int answer=first(targets),best=-10000;
    for(int i=0;i<6;i++) if(targets&bit(i)) {
        int score=(p.maximum(i)-p.life(i))*100/max(1,p.maximum(i))+30*(i==p.leader)+100*(!p.life(i));
        if(score>best) {answer=i;best=score;}
    }
    return answer;
}

D int focus_fire(const Combat &b,const Party &p,int actor,int round,int mask,const int *x) {
    int targets=mask&63;
    if(!targets) return first(mask);
    int k=b.forms.get(actor);
    // Gumtik is immune to mind magic. Knights can reach him from all three
    // front cells. Let the Incubi keep the other four combatants disabled.
    if(b.group==GUMTIK && (targets&2) && unit_role[k]!=2 && x[ASSAULT]) return 1;
    if(x[ASSAULT]>1 && !round && (mask&64) && (b.group==5 || b.group==74) &&
       unit_role[k]==0 && (unit_base[p.id(3)]==19 || unit_base[p.id(4)]==19)) return 6;
    if(x[BLOCK_FIRST] && !round && !b.garrison && (mask&64) && unit_role[k]==0) {
        int incubi=0;
        for(int i=3;i<6;i++) incubi+=p.life(i) && unit_base[p.id(i)]==19;
        if(incubi>=x[BLOCK_FIRST] && (b.group==1 || b.group==8 || b.group==49 ||
              b.group==149 || b.group==75 || b.group==12 || b.group==5 || b.group==74)) return 6;
    }
    if((mask&64) && !b.garrison && actor==p.leader && __popc(b.active)>1 &&
       p.life(actor)*100<x[HERO_GUARD]*p.maximum(actor) && __popc(alive_enemies(b.foes))>1)
        return 6;
    if(unit_role[k]==2) return first(targets);
    if(unit_role[k]==3 || unit_primary[k]==17) return weakest(p,targets);
    int damage=b.hero_attack(actor,p),answer=first(targets),best=-1000000;
    for(int j=0;j<6;j++) if(targets&bit(j)) {
        int e=b.enemy(j),hp=b.foes.get(j),role=unit_role[e];
        int hurt=b.protected_damage(j,damage);
        int score=unit_damage[e]*(1+unit_twice[e])+x[AREA_SCORE]*(role==2)
                 +x[SUPPORT_SCORE]*(role==3)-hp+x[KILL_SCORE]*(hp<=hurt)
                 -20000*(immune_to(e,k) && !(b.imp&bit(j)))-int(bool(b.stone&bit(j)))*x[CATCH_UP];
        if(score>best) {answer=j;best=score;}
    }
    return answer;
}

D int veteran_slot(const Party &guard,int level) {
    for(int i=0;i<3;i++) if(guard.life(i) && unit_size[guard.id(i)]==2 &&
                            unit_level[guard.id(i)]>=level) return i;
    return -1;
}

D int skill_pick(const Party &p,int s,int mask,const int *x) {
    int offers=skill_offers(p,p.skill_level()+1);
    int group=s>=SKILL_LEAVES?(s-SKILL_LEAVES)/1024:-1;
    int extra=x[SUPPORT]?2:9, relic=x[ARM_RELIC]?0:9;
    const int priority[]={6,1,13,extra,relic,9,7,8,2,12,16,14,0,3,4,5,10,11,15,17,18,19,20,21,22,23};
    for(int i=0;i<26;i++) {
        int k=priority[i];
        if(!(offers&bit(k))) continue;
        if(group==-1 && (mask&bit(1+k/6))) return 1+k/6;
        if(group==k/6 && (mask&bit(k%6))) return k%6;
    }
    return first(mask);
}

// Keep clear of the main columns on their march to Wayrest. Only active
// orders, current positions and traversable cells enter the calculation.
D bool avoid_march(const Episode &ep) {
    if(ep.pos==HOME) return false;
    for(u64 bits=ep.moving&ep.orders;bits;bits&=bits-1) {
        int i=wild_first(bits),at=ep.mobile[i];
        if(ep.destination[i]!=HOME || salt_dist(ep.pos,at)>10 || salt_mover[i]==164) continue;
        if(salt_dist(HOME,at)>=salt_dist(HOME,ep.pos)-2) return true;
    }
    return false;
}

// An army with an active order can cut across our planned route. A forecast
// uses the normal enemy movement budget; the simulation still moves the unit.
D int column_risk(const Episode &ep,int radius) {
    int risk=0;
    for(u64 bits=ep.moving&ep.orders;bits;bits&=bits-1) {
        int i=wild_first(bits),at=ep.mobile[i];
        if(ep.destination[i]!=HOME || at==HOME || salt_dist(ep.pos,at)>radius) continue;
        int g=salt_mover[i];
        if(g==164 || g==136 || g==142 || g==133 || g==175) continue;
        int steps=0;
        if(wild_destination(ep,i,steps)==ep.pos) return 2;
        risk=1;
    }
    return risk;
}

D bool on_route(const Episode &ep,int i,int tile) {
    int at=ep.mobile[i],mp=salt_points[i],profile=salt_profile[i];
    while(mp>0 && at!=HOME) {
        int d=salt_next[HOME*NCELLS+at];
        if(d>=8) break;
        at+=delta[d];
        if(at==tile) return true;
        mp-=tile_cost[4*profile+travel_terrain[at]];
    }
    return false;
}

D int sidestep(const Episode &ep,const Party &p,bool precise) {
    int dirs=salt_movable[ep.pos]&salt_directions(p,ep);
    for(int bits=dirs;bits;bits&=bits-1) {
        int d=first(bits),tile=ep.pos+delta[d];
        bool held=false,threat=false;
        if(salt_fort[tile] || salt_contact(ep,tile)>=0 || salt_zone(ep,tile,held)>=0 || held) continue;
        for(u64 q=ep.moving&ep.orders;q;q&=q-1) {
            int i=wild_first(q);
            if(ep.destination[i]!=HOME) continue;
            int at=ep.mobile[i];
            // Compare an exact movement forecast with the more conservative
            // rule that avoids every cell on a shortest path to the capital.
            if(precise?on_route(ep,i,tile):salt_dist(HOME,at)==salt_dist(tile,at)+salt_dist(HOME,tile)) {threat=true;break;}
        }
        if(!threat) return d;
    }
    return -1;
}

D int full_health(int g) {
    int hp=0;
    for(int j=0;j<6;j++) hp+=lane(enemy_health[g],j);
    return hp;
}

D int needed_tonic(const Party &p,const Episode &ep) {
    int choices=p.tonics();
    int lasting=choices&P_PERMANENT;
    if(lasting) return first(lasting);
    if(ep.distance()<=1 && !ep.owned(SHORNHELM) && choices) return first(choices);
    return -1;
}

__device__ __noinline__ int WildAgent::suggest(int s,int mask) {
    const Episode &ep=*world;
    const Party &p=*party;
    const int *x=greedy;
    int day=ep.nights+1;
    bool rotate=x[VETERAN]>0;
    bool large_start=!rotate && x[FIRST_HIRE]>=2 && day==1 && ep.pos==HOME;
    const Party &guard=ep.defenders[N_TOWNS];
    bool waiting=rotate && !veteran && p.vacant()>=2;
    int worst=weakest(p,p.live()),pct=worst<0?0:p.life(worst)*100/max(1,p.maximum(worst));
    if(x[LARGE_HP]) for(int i=0;i<6;i++) if(p.life(i)) pct=min(pct,p.life(i)*100/p.maximum(i));
    bool down=(p.occupied()&~p.live())!=0;
    if(s<3328) return mask&bit(direction)?direction:first(mask);
    if(s<3584) return first(mask);
    if(s<4096) return mask&256?8:first(mask);
    if(s<5120) return (x[RODS] && day>=x[RODS] && p.gold>=500 && (mask&~1))?first(mask&~1):0;
    if(s<GOAL_ID) {
        if(attacker<0) return 0;
        int now=0,base=0;
        for(int i=0;i<6;i++) {
            now+=lane(ep.health(attacker),i);
            base+=lane(enemy_health[attacker],i);
        }
        bool boss=attacker==ALLEMON;
        bool dangerous=attacker==177 || attacker==178 || attacker==188 || attacker==189 ||
            (x[GUARD_RESERVE] && (attacker==174 || attacker==168 || attacker==182));
        if((mask&2) && (ep.pos!=HOME || x[WAVE_POISON]) &&
           (boss || ((base>=x[POISON_HP] || (dangerous && x[WAVE_FLOOR])) &&
                     (wild_free_thief(ep) || p.gold>=(dangerous && x[WAVE_FLOOR]?x[WAVE_FLOOR]:x[SAVE_GOLD]))))
           && 100*now>base*(boss?15:dangerous && x[VENOM]?x[VENOM]:x[POISON_PCT])) return 1;
        if((mask&4) && x[WARD_HOME] && (dangerous || boss || (base>=x[WARD_HOME] && ep.nights>=25))) return 2;
        return 0;
    }
    if(s<LANDMARK_ID) {
        if(ep.owned(SHORNHELM)) return REST;
        if(x[SIEGE_REST] && ep.distance()<=1 && !ep.remaining.has(5) &&
           (mp<=p.moves()/2 || ((x[PREPARE]&SEPARATE_SIEGES) && wild_attacker(ep)>=0) || (p.gold<x[CAPITAL_CASH] && day<DAYS-10))) return REST;
        if(x[WAVE_SPACE] && ep.pos!=HOME && day>=34 && !ep.settlement()) {
            int risk=column_risk(ep,x[WAVE_SPACE]);
            if(risk==2 && p.alive()) {
                int d=sidestep(ep,p,x[PREPARE]&PRECISE_PATH);
                if(d>=0) {direction=d;return STEP;}
            }
            if(risk) return REST;
            if((x[PREPARE]&LET_PASS) && ep.moving) {
                int target=salt_nearest_army(ep);
                for(u64 q=ep.moving&ep.orders;q;q&=q-1) {
                    int i=wild_first(q);
                    if(ep.destination[i]==HOME && target==ep.mobile[i] && salt_dist(target,ep.pos)<20) return REST;
                }
            }
        }
        if(x[AVOID_MARCH] && avoid_march(ep)) {
            if(ep.nights-stop<2) return REST;
            if(ep.nights-stop>2) {stop=ep.nights;return REST;}
        }
        if(day<=x[WAIT_DAYS] || (waiting && veteran_slot(guard,x[VETERAN])<0 && day<145)) {
            int safe=5*SALT_SIZE+21;
            if(ep.pos!=safe && p.alive()) {
                direction=nav_direction(p,safe,ep.pos);
                if(direction>=8) return REST;
                return STEP;
            }
            return REST;
        }
        if(waiting && ep.pos!=HOME && (mask&bit(RETURN))) return RETURN;
        if(ep.m[M_field_wins]>=x[OPENING_WINS] && day<=x[HOME_DAYS] && p.level()<x[HOME_LEVEL]) {
            if(ep.pos==HOME) return REST;
            if(mask&bit(RETURN)) return RETURN;
        }
        if((!p.alive() || (down && x[DEFEND_HP])) && !ep.settlement() && (mask&bit(RETURN))) return RETURN;
        if(pct<x[REST_PCT] && (mask&1)) return REST;
        if(x[BOOK] && p.level()>=2 && !ep.bag_open(1) && ep.nights<200) {
            int dir=nav_direction(p,salt_chest[1],ep.pos);
            if(dir<8) {direction=dir;return STEP;}
        }
        if(!traded && x[SUPPLIES] && p.gold>=900 && p.count(3)<x[SUPPLIES] &&
           ep.m[M_field_wins]>=12 && salt_shop[ep.pos]!=2 && ep.distance()>25) {
            int dir=nav_direction(p,NCELLS+SALT_RUINS+1,ep.pos);
            if(dir<8) {direction=dir;return STEP;}
        }
        if(p.vacant()>0 && p.level()>=x[RETURN_LVL] && !ep.settlement() && ep.nights<40 &&
           (mask&bit(RETURN)) && p.gold>=100) return RETURN;
        int incubi=0;
        for(int i=0;i<6;i++) incubi+=p.life(i) && unit_base[p.id(i)]==19;
        bool trained=!(x[PREPARE]&TWO_INCUBI) || incubi>=2 || p.level()>=6 || day>=140;
        if(x[SUPPORT] && p.level()>=x[SUPPORT] && trained && !ep.owned(0) && !ep.m[M_taken_0]) {
            if(x[SAFE_FORT] && ep.pos%SALT_SIZE>36 && ep.pos/SALT_SIZE<23 &&
               salt_dist(city_gate[2],ep.pos)<28) {
                int circle=12*SALT_SIZE+34;
                int d=nav_direction(p,circle,ep.pos);
                if(d<8) {direction=d;return STEP;}
            }
            if(x[CITY_READY] && salt_dist(city_gate[0],ep.pos)<3 &&
               (pct<99 || (p.gold<x[CITY_READY] && day<155))) return REST;
            int dir=nav_direction(p,city_gate[0],ep.pos);
            if(dir<8) {direction=dir;return STEP;}
        }
        if(x[SECOND_SHOP] && ep.m[M_taken_0] && !(traded&2) && p.gold>=1500 && p.count(3)<x[SECOND_SHOP] &&
           ep.distance()>=32 && salt_dist(NCELLS+SALT_RUINS,ep.pos)<15) {
            int d=nav_direction(p,NCELLS+SALT_RUINS,ep.pos);
            if(d<8) {direction=d;return STEP;}
        }
        bool ready=!x[NO_RUSH] || ep.army_levels(p)>=x[NO_RUSH] || day>170;
        if(ready && (day>=x[RUSH_DAY] || (ep.m[M_field_wins]>=x[RUSH_WINS] && p.level()>=x[RUSH_LEVEL]))) {
            if(x[FOLLOW_ROAD] && ep.distance()>25 && ep.pos/SALT_SIZE<50) {
                int d=nav_direction(p,52*SALT_SIZE+51,ep.pos);
                if(d<8) {direction=d;return STEP;}
            }
            if(x[SIEGE_REST] && ep.distance()<=18 && !ep.remaining.has(5) && ep.distance()>1) {
                int d=nav_direction(p,city_gate[SHORNHELM],ep.pos);
                if(d<8) {direction=d;return STEP;}
            }
            return (mask&bit(QUEST))?QUEST:REST;
        }
        while(waypoint<WIDTH-ROUTE) {
            int g=x[ROUTE+waypoint];
            if(g<0) break;
            if(g>=CAMPS || (ep.remaining.has(g) && ep.stationary.has(g))) {
                int dest=g>=CAMPS?g-CAMPS:salt_origin[g],dir=nav_direction(p,dest,ep.pos);
                if(dir<8 && (mask&bit(STEP))) {direction=dir;return STEP;}
            }
            ++waypoint;
        }
        return mask&bit(ARMY)?ARMY:QUEST;
    }
    if(s<LANDMARK_ID+2048 || (s>=NAV && s<EQUIP_ID))
        return focus_fire(*combat,*team,actor,round,mask,x);
    if(s<LANDMARK_ID+4096) {
        if(site!=N_TOWNS) return attacker>=0 && (mask&64)?6:0;
        if(rotate && !veteran && ep.pos==HOME) {
            if((mask&16) && p.vacant()>=2 && (veteran_slot(guard,x[VETERAN])>=0 || day>=145)) return 4;
            if(day==1 && p.id(0)==offer[0]) {
                if(guard.load<5 && (mask&2) && p.gold>=80) return 1;
                if(mask&8) return 3;
            }
        }
        if(large_start && p.id(0)==offer[0] && (mask&8)) return 3;
        if(large_start && p.vacant()>=2) {
            if((mask&16) && ep.defenders[site].large()) return 4;
            if(mask&2) return 1;
        }
        if((mask&2) && (day>=x[RECRUIT_DAY] || attacker>=0)) {
            if(guard.load>4 || p.gold>=80 || attacker>=0) return 1;
        }
        if(mask&4) {
            const Party &def=ep.defenders[site];
            if((def.occupied()&~def.live()) || attacker>=0) return 2;
        }
        return 0;
    }
    if(s<LANDMARK_ID+6144) {
        if(service==1) {
            if(large_start && p.vacant()>=2 && (mask&bit(1+x[FIRST_HIRE]))) return 1+x[FIRST_HIRE];
            if(x[GARRISON]==2 && (mask&32)) return 5;
            if(x[GARRISON] && (mask&8)) return 3;
            if(mask&2) return 1;
            if(mask&4) return 2;
        }
        if(service==2) return weakest(ep.defenders[site],mask>>1)+1;
        if(service==3 && (mask&2)) return 1;
        if(service==4) {
            if(rotate) {
                int slot=veteran_slot(guard,x[VETERAN]);
                if(slot>=0 && (mask&bit(slot+1))) return slot+1;
            }
            for(int i=0;i<6;i++) if((mask&bit(i+1)) && ep.defenders[site].id(i)==offer[x[FIRST_HIRE]]) return i+1;
        }
        return first(mask);
    }
    if(s>=LANDMARK_ID+6144+256*7 && s<FIELD_ID) return 31-__clz(mask);
    if(s>=LANDMARK_ID+6144 && s<LANDMARK_ID+6144+512) {
        int need=x[SECOND_SHOP] && salt_shop[ep.pos]==1?x[SECOND_SHOP]:x[SUPPLIES];
        if(need && (mask&2) && p.count(3)<need+1 && p.gold>=x[RETAIN_GOLD]) return 1;
        if(x[OIL] && (mask&16) && p.gold>=1400) return 4;
        return 0;
    }
    if(s<FIELD_ID) return first(mask);
    if(s<SLOT_ID) {
        if((large_start || rotate) && p.id(0)==offer[0] && day==1) return 0;
        if(waiting) return 0;
        if(x[STORE_POTIONS] && down && (mask&bit(5)) && ep.temple && ep.settlement()) {
            for(int i=0;i<6;i++) if(p.id(i) && !p.life(i) && p.gold>=unit_revive[p.id(i)]) return 5;
        }
        if(down && (mask&bit(4))) return 4;
        if(x[FLANK] && !p.swaps && p.leader==1 && !p.large() && p.id(x[FLANK]-1) && (mask&256)) return 8;
        if(x[OIL] && (mask&64) && needed_tonic(p,ep)>=0) return 6;
        if((mask&bit(7)) && ep.settlement() && p.vacant()>0) return 7;
        if((mask&bit(5)) && (down || (pct<65 && !x[CONSERVE]))) return 5;
        if(pct<50) {
            for(int i=1;i<=3;i++) if(mask&bit(i)) return i;
        }
        return 0;
    }
    if(s<HIRE_ID) {
        int phase=(s-SLOT_ID)/448;
        if(phase==2 && (mask&bit(p.leader))) return p.leader;
        if(phase==3 && x[FLANK] && (mask&bit(x[FLANK]-1))) return x[FLANK]-1;
        if(phase>=4 && phase<=8 && (mask&bit(p.leader))) return p.leader;
        return weakest(p,mask);
    }
    if(s<TONIC_ID) {
        if(s>=HIRE_ID+12*64) return down && (mask&2)?1:first(mask);
        int hire=p.load<=2?x[FIRST_HIRE]:p.load<=3?x[SECOND_HIRE]:x[THIRD_HIRE];
        return mask&bit(hire)?hire:first(mask);
    }
    if(s<SHOP_ID) {
        int k=needed_tonic(p,ep),code=s-TONIC_ID;
        for(int i=0;i<20;i++) if(tonic_index[i]==k) {
            int a=code<256?i/4:i%4;
            if(mask&bit(a)) return a;
        }
        return first(mask);
    }
    if(s>=CIVIC_ID && s<TOWN_ID) {
        if((mask&2) && (down || day>8)) return 1;
        if((mask&4) && x[TOWER] && day>=5) return 2;
        return 0;
    }
    if(s<BUILD_ID) return first(mask);
    if(s<COPY_ID) {
        if(large_start || (rotate && day==1) || (x[FIRST_HIRE]==1 && x[WAIT_DAYS] && day==1)) return 0;
        if(x[BUILD_PIT] && (mask&64)) return 6;
        if(x[ARMOR_PRIORITY] && p.spire<2 && (mask&32)) return 5;
        if(!p.caster && x[FIRST_BUILD] && (mask&4)) return 2;
        if(!p.melee && (mask&2)) return 1;
        if(!p.caster && (mask&4)) return 2;
        if(p.melee<2 && (mask&2)) return 1;
        if(x[CASTER_DELAY] && p.melee==2 && (mask&2)) return 1;
        if(p.caster<4 && (mask&4)) return 2;
        if(p.spire<2 && (mask&32)) return 5;
        if(mask&2) return 1;
        if(mask&4) return 2;
        return 0;
    }
    if(s<CAPITAL_ID) {
        if(s<COPY_ID+128 && (mask&64)) return 6;
        int score=-1,a=first(mask);
        for(int i=0;i<6;i++) if(mask&bit(i)) {
            int k=s<COPY_ID+128?combat->forms.get(i):combat->enemy(i);
            int f=unit_damage[k]*((unit_role[k]==2)?4:1)*(unit_role[k]!=0 || actor<3);
            if(f>score) {score=f;a=i;}
        }
        return a;
    }
    if(s>=SKILL_ROOT) return skill_pick(p,s,mask,x);
    if(s>=STUDY_ROOT && s<CAST_ROOT) {
        int allowed=funds(ep,learn_funds)&~ep.learned;
        const int prio[]={8,5,1,2,7,6,3,4,0,9};
        for(int j=0;j<10;j++) {
            int k=prio[j],lv=k/4;
            if(k>=8 && !x[EXT_MAGIC]) continue;
            if(!(allowed&bit(k))) continue;
            if(x[TOWER]==1 && (k==0 || (k==4 && !(x[FIELD_MAGIC]&SUMMON_AT_CITY)) || k==3)) continue;
            if(s<study_base[0] && (mask&bit(lv+1))) return lv+1;
            int a=k-4*lv+1;
            if(s>=study_base[lv] && s<study_base[lv+1] && (mask&bit(a))) return a;
        }
        // The policy can select a school that the heuristic would skip.
        // When the school is already committed, an actual spell is required.
        return first(mask);
    }
    if(s>=CAST_ROOT && s<CAST_LEAVES) {
        if(spell_foe<0 || (moment!=CONTACT_MAGIC && moment!=ATTACKER_MAGIC &&
                          !(moment==PLAN_MAGIC && spell_foe==GUMTIK && x[ASSAULT]))) return 0;
        if(x[MAGIC_MARGIN] && moment==ATTACKER_MAGIC && ep.mana[MAIN_POOL]<x[MAGIC_MARGIN] &&
           spell_foe!=ALLEMON && spell_foe!=189 && spell_foe!=188 && spell_foe!=177) return 0;
        bool hard=(x[FIELD_MAGIC]&WOLF_PACKS) && (spell_foe==149 || spell_foe==102);
        hard|=(x[FIELD_MAGIC]&CAST_AT_CLANS) && (spell_foe==12 || spell_foe==14 || spell_foe==15 ||
                                   spell_foe==135 || spell_foe==84 || spell_foe==137 || spell_foe==99);
        if(moment==CONTACT_MAGIC && (x[FIELD_MAGIC]&SUMMON_AT_CITY) && (mask&8) &&
           (spell_foe==1 || spell_foe==8 || spell_foe==49 || spell_foe==5 || spell_foe==74)) return 3;
        if(moment==CONTACT_MAGIC && (x[FIELD_MAGIC]&SAVE_FOR_BOSSES) && !hard && p.level()>=3 && !fear_protected[spell_foe] &&
           full_health(spell_foe)<x[SPELL_THRESHOLD] && spell_foe!=GUMTIK) return 0;
        if(!hard && moment==CONTACT_MAGIC && ep.mana[MAIN_POOL]<x[RESERVE_MANA] &&
           full_health(spell_foe)<x[SPELL_THRESHOLD] && p.level()>=2) return 0;
        if(mask&2) return 1;
        if(mask&4) return 2;
        if((mask&8) && (x[TOWER]==2 || (moment==ATTACKER_MAGIC && x[REMOTE]))) return 3;
        return 0;
    }
    if(s>=CAST_LEAVES) return 31-__clz(mask);
    if(s>=BRANCH_ID && s<BRANCH_ID+6)
        return bool(mask&2) && ((p.caster==1 && x[SPELL_LINE]==2) || (p.caster==3 && x[SPELL_LINE]==1));
    return first(mask);
}

__device__ __noinline__ int WildAgent::act(int s,int,Random &r) {
    int mask=legal[s];
    bool fighting=(s>=NAV && s<EQUIP_ID) || (s>=LANDMARK_ID && s<LANDMARK_ID+2048);
    if(fighting) last_foe=combat->group;
    int a=suggest(s,mask);
    if(unsigned(a)>8 || !(mask&bit(a))) {++violations;a=first(mask);}
#ifdef WILD_PPO
    u32 random=r.draw();
    if(policy) a=sample(s,mask,a,random);
#else // WILD_PPO
    r.draw();
#endif // WILD_PPO
    if(unsigned(a)>8 || !(mask&bit(a))) {++violations;a=first(mask);}
    if(s>=LANDMARK_ID+4096 && s<LANDMARK_ID+6144 && service==4 && a) veteran++;
    if(s>=LANDMARK_ID+6144 && s<LANDMARK_ID+6144+512) traded|=salt_shop[world->pos]==1?2:1;
    if(debug) {
        const Episode &ep=*world;
        int *t=debug+32*(ep.moves+ep.tactics);
        t[0]=ep.nights+1;t[1]=ep.pos;t[2]=s;t[3]=mask;t[4]=a;t[5]=fighting?last_foe:-1;
        t[6]=party->level();t[7]=party->gold;t[8]=party->built;t[9]=ep.victories;
        t[10]=ep.m[M_field_wins];t[11]=waypoint;t[12]=ep.army_levels(*party);
        t[13]=ep.distance();t[14]=ep.m[M_shornhelm];t[15]=ep.m[M_garrison_wins];
        const Party &grp=fighting?*team:*party;
        for(int j=0;j<6;j++) {t[16+j]=grp.id(j);t[22+j]=grp.life(j);}
        t[28]=ep.defenders[N_TOWNS].load;t[29]=attacker;t[30]=fighting?round:-1;
        t[31]=party->skills;
    }
    return a;
}
