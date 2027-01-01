// S100 strategic opponent. Orders limit the candidate set before scoring.
// Distances use the walking cost of the cell entered. No saved routes, target
// sequence, future death list, learned policy or user-side cheat flags.
enum ClanOrder { FREE_ORDER=1, STAND_ORDER=2, GUARD_ORDER=3, ESCORT_ORDER=5,
                 MOVE_ZONE_ORDER=8, DEFEND_ZONE_ORDER=9, ASSIST_ORDER=11 };
enum ClanAction { AI_WAIT, AI_DUKE, AI_HOME, AI_STACK, AI_CITY, AI_RUIN, AI_BAG, AI_MINE,
                  AI_ASSIST, AI_SHOP, AI_ESCORT, AI_ZONE, AI_RECOVER, AI_SCOUT, AI_BARONESS };
// S100's sole Clans planter is a dormant hire, outside the starting armies.
#ifdef NO_AI_PLANTERS
constexpr bool CLAN_PLANTER_ENABLED=false;
#else // NO_AI_PLANTERS
constexpr bool CLAN_PLANTER_ENABLED=true;
#endif // NO_AI_PLANTERS
D int clan_distance(int a,int b) {return clan_cost[b*NCELLS+a];}
D int clan_access_tile(int a,int obj) {return clan_access[obj*NCELLS+a];}
D int clan_range(int a,int b) {return max(abs(a/SALT_SIZE-b/SALT_SIZE),abs(a%SALT_SIZE-b%SALT_SIZE));}
D int clan_slot_of(int formation,int i) {return (formation>>(4*i))&15;}
D bool seal_alive(u64 hp,int i) {return lane(hp,i)!=0;}
D int seal_living(u64 hp) {
    int lives=0;
    #pragma unroll
    for(int j=0;j<6;j++) lives|=int(seal_alive(hp,j))<<j;
    return lives;
}
D void clan_reveal(Episode &ep,int tile,int radius) {
    const u32 *q=(radius>5?clan_reveal6:radius>4?clan_reveal5:clan_reveal4)+3*tile;
    u64 flags=q[0]|(u64(q[1])<<32);
    ep.observed|=flags&((1ull<<SEAL_FIRST)-1);
    u64 rest=(flags>>SEAL_FIRST)|(u64(q[2])<<(64-SEAL_FIRST));
    ep.visible_bags|=int(rest)&((1<<N_BAGS)-1);
    ep.visible_mines|=int(rest>>N_BAGS)&((1<<SALT_MINES)-1);
    ep.visible_shops|=int(rest>>(N_BAGS+SALT_MINES));
}
D void seal_activate(Episode &ep,int g,int at) {
    if(!CLAN_PLANTER_ENABLED && g==SEAL_ROD) return;
    int i=salt_mobile_index[g];
    if(!ep.remaining.has(g)) ep.remaining.toggle(g);
    if(ep.stationary.has(g)) ep.stationary.toggle(g);
    ep.moving|=bit(i);
    ep.mobile[i]=at;
}
D void seal_remove(Episode &ep,int g) {
    if(!ep.remaining.has(g)) return;
    ep.remaining.toggle(g);
    if(ep.stationary.has(g)) ep.stationary.toggle(g);
    ep.set_health(g,0);
    ep.cursed[0]&=~flag64(g);
    int i=salt_mobile_index[g];
    if(i>=0) {
        ep.moving&=~bit(i);
        ep.pending&=~bit(i);
        ep.pending_fort&=~bit(i);
        ep.post_target[i]=0;
        if(i<4) ep.ai_dead|=bit(i);
    }
}
D void clan_pay(Episode &ep,int price) {
    ep.ai_gold-=price;
    ep.ai_spent+=price;
}
D int clan_health_pct(const Episode &ep,int g) {
    u64 h=ep.health(g),full=ep.full_health(g);
    int a=0,b=0;
    #pragma unroll
    for(int j=0;j<6;j++) {a+=lane(h,j); b+=lane(full,j);}
    return 100*a/max(1,b);
}
D int clan_strength(u64 ids,u64 hp) {
    int power=0;
    #pragma unroll 1
    for(int j=0;j<6;j++) if(lane(hp,j)) {
        int k=lane(ids,j);
        power+=lane(hp,j)+3*unit_damage[k]*(1+int(unit_role[k]==2))+60*(unit_primary[k]==8);
    }
    return power;
}
D int clan_player_strength(const Party &p) {
    int power=0;
    #pragma unroll 1
    for(int j=0;j<6;j++) if(p.life(j)) {
        int k=p.id(j);
        power+=p.life(j)+3*unit_damage[k]*(1+int(unit_role[k]==2));
    }
    return power;
}
D bool clan_sees_tile(const Episode &ep,int tile) {
    for(int i=0;i<N_TOWNS;i++) if((ep.ai_cities&bit(i)) && clan_range(tile,city_gate[i])<=5) return true;
    if(clan_range(tile,EMPIRE_GATE)<=7) return true;
    #pragma unroll 1
    for(u64 bits=ep.remaining.lo&SEAL_CLANS;bits;bits&=bits-1) {
        int g=__ffsll(bits)-1,i=salt_mobile_index[g];
        if(clan_range(tile,ep.location(g))<=(i>=0?clan_scout[i]:5)) return true;
    }
    return false;
}
D bool clan_sees_duke(const Episode &ep) {
    return ep.pos!=HOME && clan_sees_tile(ep,ep.pos);
}
// A passive planter has no attack order. Do not camp on the exact square
// another planter has to reach when there is no further work to do.
D bool seal_on_rod(const Episode &ep,int at,int own) {
    int q=salt_touch[at]&own;
    return q && ep.rod_at[first(q)]==at;
}
D bool seal_free_step(const Episode &ep,int to,int mp) {
    return !salt_fort[to] && to!=ep.pos && (!ep.bar_hp || to!=ep.bar_at) &&
           tile_cost[4+travel_terrain[to]]<=mp && salt_contact(ep,to)<0;
}

// Transfer available soldiers from a real nearby garrison. Compute the bill
// before mutating either side, so a failed hire cannot duplicate troops.
D bool clan_form(Episode &ep,Party &p,int i,int fort) {
    int g=salt_mover[i],base=fort==N_TOWNS?MIZRAEL:SEAL_CITY_GUARD;
    if(!CLAN_PLANTER_ENABLED && g==SEAL_ROD) return false;
    if(ep.ai_join&bit(i) || ep.ai_dead&bit(i) || (!i && !ep.remaining.has(g))) return false;
    int at=fort==N_TOWNS?EMPIRE_GATE:city_gate[fort];
    if(ep.pos==at || (fort==N_TOWNS?ep.m[M_enemy_capital]:!(ep.ai_cities&bit(fort)))) return false;
    u64 pool=ep.remaining.has(base)?ep.roster(base):0;
    u64 stock=ep.remaining.has(base)?ep.health(base):0;
    u64 ids=clan_tpl[i],next_hp=0;
    int cost=0,transfers=0;
    #pragma unroll 1
    for(int j=0;j<6;j++) if(lane(ids,j)) {
        int k=lane(ids,j),hp=unit_hp[k],take=-1;
        if(!i && j==clan_lanes[i]) hp=lane(ep.health(g),0);
        else {
            for(int t=0;t<6;t++) if(lane(pool,t)==k && lane(stock,t)) {take=t;break;}
            if(take>=0) {
                hp=lane(stock,take);
                pool=put(pool,take,0,10);
                stock=put(stock,take,0,10);
                ++transfers;
            } else cost+=clan_tariff[unit_number[k]];
        }
        next_hp=put(next_hp,j,hp,10);
    }
    if(cost>ep.ai_gold) return false;
    if(transfers) {
        ep.parties[ep.mutable_index(base)]=pool;
        if(stock) ep.set_health(base,stock);
        else seal_remove(ep,base);
    }
    clan_pay(ep,cost);
    ep.parties[i]=ids;
    ep.layouts[i]=clan_slot[i];
    ep.set_health(g,next_hp);
    ep.ai_join|=bit(i);
    ep.m[M_clans_hires]+=i!=0;
    ep.m[M_clans_assists]+=ep.order[i]==ASSIST_ORDER;
    seal_activate(ep,g,at);
    EVENT(70,g,at,cost);
    return true;
}

D void clan_income(Episode &ep) {
    int mines=ep.land.enemy_mines();
    int gold=(100+MINE_INCOME*__popc(mines&salt_mine_group[0]))*GAI_D_AVG_M/100;
    ep.ai_gold=min(MAX_RESOURCE,ep.ai_gold+gold);
    #pragma unroll
    for(int i=0;i<5;i++) {
        int amount=25*(i==3)+MINE_INCOME*__popc(mines&salt_mine_group[1+i]);
        // In the saves an unspent 75 runes becomes 112, 149, 186...
        // The AI's research and casting accounts split incoming mana.
        // Keep both budgets, with the odd unit credited to spell casting.
        // BANK still shows the most recent credit. SPELL_BANK reserves
        // its casting share on this turn, debited at the next settlement.
        int casting=(amount+1)/2;
        int research=amount-ep.ai_reserved[i];
        ep.ai_reserved[i]=casting;
        ep.ai_mana[i]=min(MAX_RESOURCE,ep.ai_mana[i]+research);
        ep.ai_cast[i]=min(MAX_RESOURCE,ep.ai_cast[i]+casting);
    }
    ep.ai_used=ep.spell_targeted=ep.active_support=ep.active_magic=0;
}
D int clan_build_target(const Episode &ep) {
    // Demand comes from the actual soldiers approaching a promotion, not
    // dates. The order only breaks ties between equally useful branches.
    int best=-1,priority=0;
    for(int i=0;i<4;i++) if(!(ep.ai_built&bit(i))) {
        int need=0;
        for(int j=0;j<4;j++) if(ep.remaining.has(salt_mover[j])) {
            u64 team=ep.parties[j];
            for(int t=0;t<4;t++) {
                int k=lane(team,t);
                if(k && unit_number[k]+1==clan_evolution[i])
                    need=max(need,(100*lane(ep.experience[j],t))/max(1,int(unit_threshold[k]))+(i<2?25:0));
            }
        }
        if(need>priority && need>=60) {priority=need;best=i;}
    }
    return best;
}
D void clan_garrisons(Episode &ep,Party &p) {
    // Replace transferred troops from the same treasury. Preserve the HP
    // of Vidar and the surviving giant rather than resetting a siege.
    int total=clan_tariff[36]+clan_tariff[29];
    if(ep.remaining.has(MIZRAEL) && !lane(ep.parties[4],0) && ep.ai_gold>=total) {
        u64 hp=ep.health(MIZRAEL);
        ep.parties[4]=put(put(ep.parties[4],0,clan_id[36],10),3,clan_id[29],10);
        ep.layouts[4]=0|(3<<4)|(1<<8)|(2<<12);
        ep.set_health(MIZRAEL,put(put(hp,0,unit_hp[clan_id[36]],10),3,unit_hp[clan_id[29]],10));
        clan_pay(ep,total);
        EVENT(86,MIZRAEL,total);
        return;
    }
    if(!(ep.ai_cities&bit(SEAL_INTHURIC)) || ep.pos==city_gate[SEAL_INTHURIC]) return;
    int g=SEAL_CITY_GUARD;
    if(!ep.remaining.has(g)) {
        if(ep.ai_gold<total || salt_contact(ep,city_gate[SEAL_INTHURIC])>=0) return;
        ep.parties[5]=u64(clan_id[36])|(u64(clan_id[29])<<10);
        ep.layouts[5]=0|(1<<4);
        ep.remaining.toggle(g);ep.stationary.toggle(g);
        ep.set_health(g,0);
        clan_pay(ep,total);
        EVENT(86,g,total);
    } else if(!lane(ep.parties[5],0) && ep.ai_gold>=clan_tariff[36]+(CLAN_PLANTER_ENABLED?ROD_COST:0)) {
        u64 hp=ep.health(g);
        ep.parties[5]=put(ep.parties[5],0,clan_id[36],10);
        ep.set_health(g,put(hp,0,unit_hp[clan_id[36]],10));
        clan_pay(ep,clan_tariff[36]);
        EVENT(86,g,clan_tariff[36]);
    } else if(!(ep.ai_join&8) && ep.town_level(SEAL_INTHURIC)>=3 && !lane(ep.parties[5],2)
              && ep.ai_gold>=clan_tariff[26]) {
        u64 hp=ep.health(g);
        ep.parties[5]=put(ep.parties[5],2,clan_id[26],10);
        ep.layouts[5]=1|(3<<4)|(5<<8);
        ep.set_health(g,put(hp,2,unit_hp[clan_id[26]],10));
        clan_pay(ep,clan_tariff[26]);
        EVENT(86,g,clan_tariff[26]);
    }
}
D void clan_economy(Episode &ep,Party &p) {
    if(ep.m[M_enemy_capital]) return;
    clan_income(ep);
    if(!(ep.ai_join&1)) clan_form(ep,p,0,N_TOWNS);
    if(CLAN_PLANTER_ENABLED && GAI_R_MAX && !(ep.ai_join&2))
        clan_form(ep,p,1,(ep.ai_cities&bit(SEAL_INTHURIC))?SEAL_INTHURIC:N_TOWNS);
    if(ep.nights>0) clan_garrisons(ep,p);
    // Keep an operating budget for a reachable rod when the planter is
    // already en route. T_MIN, R_MIN and L_MAX apply to hireable groups,
    // never to scenario guards, the courier or Gymner.
    int rod=CLAN_PLANTER_ENABLED && ep.remaining.has(SEAL_ROD) && ep.rod_targets(2)?ROD_COST:0;
    int base=(ep.ai_cities&bit(SEAL_INTHURIC))?SEAL_INTHURIC:N_TOWNS;
    if(GAI_T_MAX && ep.remaining.has(SEAL_ALDERIC) && !(ep.ai_join&4) &&
       ep.ai_gold>=clan_tariff[48]+rod) clan_form(ep,p,2,base);
    int branch=clan_build_target(ep);
    if(branch>=0 && ep.ai_gold>=clan_cost_build[branch]+rod) {
        clan_pay(ep,clan_cost_build[branch]);
        ep.ai_built|=bit(branch);
        ++ep.m[M_clans_build];
        EVENT(71,branch,ep.ai_gold);
    }
    if(GAI_L_MAX>1 && !(ep.ai_join&8) && ep.remaining.has(SEAL_ALDERIC) &&
       ep.ai_gold>=clan_tariff[45]+rod) clan_form(ep,p,3,base);
    if((ep.ai_built&7)==7 && ep.ai_gold>=250) {
        for(int i=0;i<N_TOWNS;i++) if((ep.ai_cities&bit(i)) && ep.town_level(i)<SEAL_CITY) {
            int cost=city_cost[ep.town_level(i)];
            if(ep.ai_gold>=cost && (ep.town_level(i)<3 || ep.ai_gold>=900+rod)) {
                clan_pay(ep,cost);ep.levels+=bit(3*i);break;
            }
        }
    }
    // Spell levels and prices come from GSpells. The first affordable
    // entries follow the priorities inferred from the unopposed run.
    if(ep.ai_mana[3]>=100) {
        const int priority[9]={4,3,0,2,8,7,5,1,6};
        for(int j=0;j<9;j++) {
            int k=priority[j];
            if(ep.ai_known&bit(k)) continue;
            if(ep.ai_mana[3]<clan_research[k]) break;
            ep.ai_mana[3]-=clan_research[k];
            ep.ai_known|=bit(k);
            ++ep.m[M_clans_study];
            EVENT(72,k+21,ep.ai_mana[3]);
            break;
        }
    }
}
D void clan_progress(Episode &ep,int i,int killed) {
    if(i>=4) return;
    int g=salt_mover[i];
    u64 hp=ep.health(g),ids=ep.parties[i],xp=ep.experience[i];
    int share=max(1,killed/max(1,__popc(seal_living(hp))));
    #pragma unroll 1
    for(int j=0;j<6;j++) if(lane(hp,j)) {
        int k=lane(ids,j),num=unit_number[k],lv=unit_level[k],cap=unit_threshold[k];
        bool leader=clan_lanes[i]==j;
        if(lv>=(leader?SEAL_HERO:SEAL_BUILD) || !cap) continue;
        int now=lane(xp,j)+share,next=0;
        ep.m[M_clans_xp]+=share;
        if(now>=cap) {
            if(leader && num>=44 && num<=48) next=clan_rank[(num-44)*SEAL_HERO+lv];
            if(!leader) for(int n=0;n<4;n++)
                if(num+1==clan_evolution[n] && (ep.ai_built&bit(n))) next=clan_id[num+1];
        }
        if(next) {
            ids=put(ids,j,next,10);
            hp=put(hp,j,unit_hp[next],10);
            ++ep.m[M_clans_levels];
        }
        xp=put(xp,j,next?0:min(1023,min(now,cap-1)),10);
    }
    ep.experience[i]=xp;
    ep.parties[i]=ids;
    ep.set_health(g,hp);
}


// Neutral encounters don't call choice(), add a PPO step or grant the Duke
// credit. S100's neutral roster has direct, ranged and area damage only.
// Resolve initiative, slots, armour, accuracy, Herbalist buffs and attrition
// on the same unit tables as real tactical combat.
struct ClanSide {
    u64 ids,hp,boost=0;
    int slots,live,armor=0,power=100,accuracy=100,speed=100;
    D ClanSide(u64 units,u64 health,int layout):ids(units),hp(health),slots(layout),live(seal_living(health)) {}
    D int type(int i) const {return lane(ids,i);}
    D void hurt(int j,int amount) {
        int h=max(0,lane(hp,j)-amount);
        hp=put(hp,j,h,10);
        if(!h) live&=~bit(j);
    }
    D int ready(int mask,Random &r,int &priority) const {
        int result=-1;
        #pragma unroll 1
        for(int q=mask&live;q;q&=q-1) {
            int j=first(q);
            int rank=unit_initiative[type(j)]*speed/100+r.range(10);
            if(rank>priority) {result=j;priority=rank;}
        }
        return result;
    }
    D void strike(int j,ClanSide &other,Random &r) {
        int k=type(j),reach=unit_reach[k];
        if(unit_primary[k]==8) {
            int target=-1,high=0;
            for(int q=live;q;q&=q-1) {
                int t=first(q);
                if(!byte(boost,t) && unit_damage[type(t)]>high) {target=t;high=unit_damage[type(t)];}
            }
            if(target>=0) boost=put(boost,target,unit_number[k]==33?25:50,8);
            return;
        }
        int targets=0,self=clan_slot_of(slots,j);
        if(reach==3 && self>=3) {
            for(int q=live;q;q&=q-1) if(clan_slot_of(slots,first(q))<3) return;
        }
        int best=-1,priority=-1;
        #pragma unroll 1
        for(int q=other.live;q;q&=q-1) {
            int target=first(q),slot=clan_slot_of(other.slots,target),v=other.type(target);
            int cover=int(slot<3);
            int score=1000*cover*int(reach==3)+unit_damage[v]+(unit_primary[v]==8?40:0)
                      +300*(lane(other.hp,target)<=unit_damage[k])-lane(other.hp,target)/3+r.range(16);
            if(score>priority || best<0) {best=target;priority=score;}
        }
        if(best<0) return;
        targets=reach==1?other.live:bit(best);
        int hit=unit_damage[k]*power*(100+byte(boost,j))/10000;
        #pragma unroll 1
        for(;targets;targets&=targets-1) {
            int t=first(targets),v=other.type(t);
            if((unit_immune[v]&unit_source[k]) || !connects(r,min(100,unit_accuracy[k]*accuracy/100))) continue;
            other.hurt(t,mitigated(hit+r.range(6),min(90,other.armor+unit_armor[v])));
        }
    }
};
D void clan_damage(ClanSide &side,int amount,int element) {
    for(int q=side.live;q;q&=q-1) {
        int j=first(q),k=side.type(j);
        if(!((unit_ward[k]|unit_immune[k])&element)) side.hurt(j,amount);
    }
}
D void clan_fight(ClanSide &a,ClanSide &b,Random &r) {
    #pragma unroll 1
    for(int round=0;round<12 && a.live && b.live;round++) {
        int x=a.live,y=b.live;
        #pragma unroll 1
        while(((x&a.live)||(y&b.live)) && a.live && b.live) {
            int rank=-1,i=a.ready(x,r,rank),j=b.ready(y,r,rank);
            if(j>=0) {y&=~bit(j);b.strike(j,a,r);}
            else if(i>=0) {x&=~bit(i);a.strike(i,b,r);}
            else break;
        }
    }
}
D bool clan_can_cast(const Episode &ep,int n) {
    if(!(ep.ai_known&~ep.ai_used&bit(n))) return false;
    return n>=9?ep.ai_cast[2]>=100:ep.ai_cast[3]>=clan_cast_cost[n];
}
D bool clan_cast(Episode &ep,Party &p,int i,int n) {
    if(!clan_can_cast(ep,n)) return false;
    if(n>=9) ep.ai_cast[2]-=100;
    else ep.ai_cast[3]-=clan_cast_cost[n];
    ep.ai_used|=bit(n);
    ++ep.m[M_clans_spells];
    EVENT(73,salt_mover[i],n<9?n+21:n==9?62:64);
    return true;
}
D int clan_spell(Episode &ep,Party &p,int i,int strength,int threat,bool protected_site,Random &r) {
    if(!ep.ai_known || ep.m[M_enemy_capital]) return -1;
    if(threat<strength*2/3 || r.range(100)>=(threat>=strength?GAI_CSTCHNCE_2:GAI_CSTCHNCE)) return -1;
    const int priority[8]={7,3,9,4,0,2,10,5};
    #pragma unroll 1
    for(int j=0;j<8;j++) {
        int n=priority[j];
        if(protected_site && (n==3 || n==4 || n==7 || n>=9)) continue;
        if(clan_cast(ep,p,i,n)) return n;
    }
    return -1;
}

D bool clan_battle(Episode &ep,Party &p,Random &r,int i,int h) {
    int g=salt_mover[i];
    if(!ep.remaining.has(g) || !ep.remaining.has(h) || ep.is_clan(h)) return false;
    ClanSide a(ep.roster(g),ep.health(g),ep.formation(g)),b(ep.roster(h),ep.health(h),ep.formation(h));
    b.armor=ep.defense(h);
    int prior=b.live;
    if(ep.curse(g)) {
        MapModifiers hex;
        hex.read(ep.curse(g));
        a.power=spell_scale(100,hex.power,300);
        a.accuracy=spell_scale(100,hex.accuracy,300);
        a.speed=spell_scale(100,hex.speed,300);
        a.armor=hex.armor;
    }
    int spell=clan_spell(ep,p,i,clan_strength(a.ids,a.hp),seal_strength[h],ep.protected_site(h),r);
    if(spell==4) {
        ClanSide bird(SEAL_RUKH,unit_hp[SEAL_RUKH],1);
        clan_fight(bird,b,r);
    } else if(spell==3 || spell==7 || spell==9) clan_damage(b,spell==7?30:15,spell==9?S_DEATH:S_WATER);
    else if(spell==10) b.accuracy=90;
    else if(spell==0) a.armor+=10;
    else if(spell==2) a.power=a.power*110/100;
    else if(spell==5) a.speed=a.speed*115/100;
    bool remote=!b.live;
    clan_fight(a,b,r);
    ep.set_health(g,a.hp);
    ep.set_health(h,b.hp);
    if(!a.live) {
        seal_remove(ep,g);
        ++ep.m[M_clans_losses];
    }
    if(!b.live) {
        int xp=0;
        for(int q=prior;q;q&=q-1) xp+=unit_exp[b.type(first(q))];
        if(!remote) clan_progress(ep,i,xp);
        seal_remove(ep,h);
        ++ep.m[M_clans_wins];
        if(ep.is_ruin(h)) {
            ep.ai_gold=min(MAX_RESOURCE,ep.ai_gold+ruin_gold[h-RUIN_FIRST]);
            ++ep.m[M_clans_ruins];
        }
    }
    EVENT(74,g,h,b.hp);
    return !b.live;
}

D void clan_heal(Episode &ep,Party &p,int i) {
    int g=salt_mover[i],at=ep.mobile[i],f=salt_fort[at]-1;
    bool service=f==N_TOWNS || (f>=0 && f<N_TOWNS && (ep.ai_cities&bit(f)));
    u64 hp=ep.health(g),ids=ep.roster(g),prior=hp;
    bool spell=!service && clan_health_pct(ep,g)<GAI_HP_STAYMIN && clan_cast(ep,p,i,8);
    if(!service && !spell) return;
    for(int j=0;j<6;j++) if(lane(ids,j)) {
        int k=lane(ids,j),life=lane(hp,j);
        if(!life && service && unit_revive[k]<=ep.ai_gold) {
            clan_pay(ep,unit_revive[k]);life=1;
        }
        if(!life) continue;
        int cost=max(1,int(unit_heal[k]));
        int gain=min(int(unit_hp[k])-life,spell?30:ep.ai_gold/cost);
        if(!spell) clan_pay(ep,gain*cost);
        hp=put(hp,j,life+gain,10);
    }
    if(hp!=prior) {ep.set_health(g,hp);++ep.m[M_clans_heals];}
}


// In the executable Free scores many candidates. Stand is empty. Guard,
// DefendParty, MoveToZone and DefendLocation accept only their own action.
// Assist is restricted to movement towards its party and item handoff.
struct ClanTask {
    int action=AI_WAIT,to=-1,id=-1,score=0;
    D void consider(int from,int point,int kind,int index,int weight) {
        if(point<0) return;
        int d=clan_distance(from,point);
        if(d==65535) return;
        int merit=weight*256/(12+d);
        if(merit>score) {score=merit;action=kind;to=point;id=index;}
    }
};
D ClanTask clan_choose(const Episode &ep,const Party &p,int i,bool sees) {
    ClanTask task;
    int g=salt_mover[i],at=ep.mobile[i],order=ep.order[i],d=clan_range(at,ep.pos);
    if(order==STAND_ORDER || (!CLAN_PLANTER_ENABLED && g==SEAL_ROD)) return task;
    if(order==MOVE_ZONE_ORDER) {
        task.consider(at,SEAL_COURIER_DEST,AI_ZONE,0,100);
        return task;
    }
    if(order==DEFEND_ZONE_ORDER) {
        if(!ep.ritual) task.consider(at,SEAL_RITUAL,AI_ZONE,1,100);
        else if(sees && d<=2 && clan_range(ep.pos,SEAL_RITUAL)<=2) task.consider(at,ep.pos,AI_DUKE,0,100);
        return task;
    }
    if(order==ESCORT_ORDER) {
        int point=ep.location(SEAL_GYMNER);
        if(sees && clan_range(ep.pos,point)<=2 && d<=clan_scout[i]) task.consider(at,ep.pos,AI_DUKE,0,120);
        else if(clan_range(at,point)>2) task.consider(at,point,AI_ESCORT,SEAL_GYMNER,100);
        return task;
    }
    if(order==GUARD_ORDER) {
        int origin=salt_origin[g];
        if(sees && clan_range(ep.pos,origin)<=clan_scout[i] && d<=clan_scout[i])
            task.consider(at,ep.pos,AI_DUKE,0,100);
        else if(ep.bar_hp && ep.bar_at!=HOME && clan_range(ep.bar_at,origin)<=clan_scout[i] &&
                clan_range(at,ep.bar_at)<=clan_scout[i]) task.consider(at,ep.bar_at,AI_BARONESS,0,100);
        else if(at!=origin) task.consider(at,origin,AI_ZONE,2,100);
        return task;
    }
    if(order==ASSIST_ORDER) {
        if(ep.remaining.has(SEAL_ALDERIC)) {
            int point=ep.location(SEAL_ALDERIC);
            if(clan_range(at,point)>1) task.consider(at,point,AI_ASSIST,SEAL_ALDERIC,100);
        }
        return task;
    }
    if(g==SEAL_ROD) {
        // Reach a walkable neighbour before spending the gold. Newly
        // acquired land or a lost rod invalidates the previous destination.
        int visible=0;
        // Mine locations persist in memory. An enemy rod's location
        // is available only in the current sight of the Clans.
        for(int q=ep.visible_mines&ep.land.ours;q;q&=q-1) {
            int j=first(q);
            if(clan_sees_tile(ep,ep.rod_at[j])) visible|=bit(j);
        }
        int available=visible && ep.ai_gold<ROD_COST?visible:ep.rod_targets(2)|visible;
        #pragma unroll 1
        for(int q=available;q;q&=q-1) {
            int j=first(q);
            int target=(visible&bit(j))?ep.rod_at[j]:clan_access_tile(at,SALT_GATE+j);
            int weight=GAI_I_P_ROD+20*bool((salt_mine_group[0]|salt_mine_group[4])&bit(j));
            task.consider(at,target,AI_MINE,j,weight);
        }
        if(task.action==AI_WAIT && ep.visible_mines!=(1<<SALT_MINES)-1)
            task.consider(at,HOME,AI_SCOUT,0,50);
        return task;
    }
    int pct=clan_health_pct(ep,g);
    if(pct<GAI_HP_HEALMIN || !lane(ep.health(g),clan_leader[i])) {
        if(!ep.m[M_enemy_capital]) task.consider(at,EMPIRE_GATE,AI_RECOVER,0,GAI_I_HEAL);
        for(int f=0;f<N_TOWNS;f++) if(ep.ai_cities&bit(f)) task.consider(at,city_gate[f],AI_RECOVER,f,GAI_I_HEAL);
        return task;
    }
    if(pct<GAI_HP_STAYMIN && salt_fort[at]) return task;
    int strength=clan_strength(ep.roster(g),ep.health(g));
    if(ep.bar_hp && ep.bar_at!=HOME && ep.bar_at!=ep.pos && clan_range(at,ep.bar_at)<=clan_scout[i])
        task.consider(at,ep.bar_at,AI_BARONESS,0,GAI_I_STACKS_P+40);
    if(sees && ep.pos!=HOME && (d<=2 || strength*5>=clan_player_strength(p)*4))
        task.consider(at,ep.pos,AI_DUKE,0,GAI_I_STACKS_P+(d<=3?80:0));
    // Stationary neutrals can disappear on either side's turn.
    u64 live=ep.remaining.lo&ep.observed&~SEAL_CLANS;
    #pragma unroll 1
    for(u64 q=live;q;q&=q-1) {
        int h=__ffsll(q)-1,f=salt_fort_of[h];
        if(f>=0 && ep.owned(f)) continue;
        int threat=seal_strength[h];
        if(threat>strength*5/4) continue;
        int bonus=min(28,(strength-threat)*40/max(1,strength));
        if(ep.is_ruin(h)) {
            int t=h-RUIN_FIRST;
            task.consider(at,clan_access_tile(at,t),AI_RUIN,h,GAI_I_RUINS+bonus);
        } else task.consider(at,salt_origin[h],AI_STACK,h,(f>=0?GAI_I_CITIES_N:GAI_I_STACKS_N)+bonus);
    }
    for(int f=0;f<N_TOWNS;f++) if(!(ep.ai_cities&bit(f)) && salt_contact(ep,city_gate[f])<0 &&
          (clan_view[city_gate[f]] || clan_range(at,city_gate[f])<=clan_scout[i]))
        task.consider(at,city_gate[f],AI_CITY,f,ep.owned(f)?GAI_I_CITIES_P:GAI_I_CITIES_N);
    #pragma unroll 1
    for(int q=ep.visible_bags&~int(ep.opened);q;q&=q-1) {
        int j=first(q);
        task.consider(at,salt_chest[j],AI_BAG,j,GAI_I_BAGS);
    }
    if((ep.visible_shops&2) && (ep.ai_known&(3<<9))!=(3<<9) && ep.ai_gold>=yolan_price[0])
        task.consider(at,clan_access_tile(at,SALT_RUINS+1),AI_SHOP,1,GAI_I_TOWERS);
    if((ep.visible_shops&1) && ep.ai_goods>0)
        task.consider(at,clan_access_tile(at,SALT_RUINS),AI_SHOP,0,GAI_I_MERCHANT);
    if(!task.score && !ep.m[M_enemy_capital]) {
        // The capital's guardian is evaluated as part of the defense. A
        // defeated guardian or undefended capital can invite a siege.
        int defense=clan_player_strength(ep.reserve)+(ep.pos==HOME?clan_player_strength(p):0);
        if(strength*5>=defense*4) task.consider(at,HOME,AI_HOME,0,GAI_I_CITIES_P);
        else if(!ep.ritual && clan_range(at,SEAL_RITUAL)>3) task.consider(at,SEAL_RITUAL,AI_SCOUT,0,70);
    }
    return task;
}

D void clan_capture(Episode &ep,Party &p,int f) {
    if(f<0 || f>=N_TOWNS || (ep.ai_cities&bit(f)) || ep.pos==city_gate[f] || ep.towns[f].live()) return;
    ep.ai_cities|=bit(f);
    ep.captured&=~bit(f);
    ep.sync_posts();
    ep.land.grow(f+1,city_quota[ep.town_level(f)]*CAPTURE_PERCENT/100,2);
    ++ep.m[M_clans_cities];
    EVENT(75,f,ep.ai_cities);
}
D void clan_interact(Episode &ep,Party &p,int i,const ClanTask &task) {
    int g=salt_mover[i],j=task.id;
    if(CLAN_PLANTER_ENABLED && task.action==AI_MINE && g==SEAL_ROD) {
        bool removed=ep.remove_enemy_rod(j,ep.mobile[i],2);
        if(ep.ai_gold<ROD_COST || !ep.plant_rod(j,ep.mobile[i],2)) {
            if(removed) EVENT(89,g,j,ep.mobile[i]);
            return;
        }
        clan_pay(ep,ROD_COST);
        ++ep.m[M_clans_rods];
        EVENT(76,g,j,ep.mobile[i]);
    } else if(task.action==AI_CITY) clan_capture(ep,p,j);
    else if(task.action==AI_SHOP) {
        if(!j) {
            ep.ai_gold=min(MAX_RESOURCE,ep.ai_gold+ep.ai_goods);
            ep.ai_goods=0;
        } else {
            for(int t=0;t<SEAL_BOOK;t++) if(!(ep.ai_known&bit(t+9)) && ep.ai_gold>=yolan_price[t]) {
                clan_pay(ep,yolan_price[t]);
                ep.ai_known|=bit(t+9);
                ++ep.m[M_clans_study];
                EVENT(72,t==0?62:64,ep.ai_gold);
            }
        }
    }
}
D void clan_pickup(Episode &ep,Party &p,int i) {
    int at=ep.mobile[i];
    int q=salt_bag[at]&~u32(ep.opened);
    #pragma unroll 1
    for(;q;q&=q-1) {
        int j=first(q);
        if(salt_contact(ep,salt_chest[j])>=0 && salt_chest[j]!=at) continue;
        ep.opened|=flag64(j);
        ep.ai_goods+=seal_bag_value[j];
        ++ep.m[M_clans_bags];
        EVENT(77,salt_mover[i],j);
    }
}
D void clan_release(Episode &ep,Party &p) {
    if(ep.released) return;
    ep.released=true;
    for(int g=SEAL_GIANT1;g<=SEAL_GIANT2;g++) if(ep.remaining.has(g)) {
        int i=salt_mobile_index[g];
        ep.order[i]=FREE_ORDER;
        seal_activate(ep,g,ep.mobile[i]);
    }
    ep.m[M_giants_released]=1;
    EVENT(51,21);
}
D void clan_arrival(Episode &ep,Party &p,int i) {
    int g=salt_mover[i],at=ep.mobile[i];
    if(g==SEAL_MESSENGER && !ep.arrived && (salt_trigger[at]&16)) {
        ep.arrived=true;
        ep.order[i]=STAND_ORDER;
        ep.m[M_messenger_arrived]=1;
        ep.m[M_messenger_day]=ep.nights+1;
        EVENT(51,14,g);
        clan_release(ep,p);
    }
    if(g==SEAL_GYMNER && !ep.ritual && ep.order[i]==DEFEND_ZONE_ORDER && (salt_trigger[at]&8)) {
        ep.ritual=true;
        ep.m[M_ritual_started]=ep.m[M_stone_rain]=1;
        ep.m[M_ritual_day]=ep.nights+1;
        ClanSide gymner(ep.roster(g),ep.health(g),ep.formation(g));
        clan_damage(gymner,30,S_EARTH);
        if(gymner.hp) ep.set_health(g,gymner.hp);
        else {
            seal_remove(ep,g);
            ep.clear=1;
            ep.m[M_ritual_kill]=1;
        }
        EVENT(51,12,g,gymner.hp);
    }
}


// Preserve occupied tiles. An adjacent foe triggers contact from the
// attacker's last legal cell, so a retreat never leaves two parties there.
D int clan_step(const Episode &ep,int i,int target,int back,bool passive) {
    int at=ep.mobile[i];
    bool ordered=ep.order[i]==MOVE_ZONE_ORDER || (ep.order[i]==DEFEND_ZONE_ORDER && !ep.ritual);
    int dir=ordered?clan_order_path[(ep.order[i]==DEFEND_ZONE_ORDER)*NCELLS+at]:clan_next[target*NCELLS+at];
    if(dir>=8) return -1;
    int first_cell=at+delta[dir],other=salt_contact(ep,first_cell);
    if((other<0 || (!passive && !ep.is_clan(other))) && (!passive || first_cell!=ep.pos)
       && (first_cell!=HOME || target==HOME)) return first_cell;
    int best=-1,score=65535;
    for(int q=salt_movable[at];q;q&=q-1) {
        int z=at+delta[first(q)];
        if(z==back || z==HOME || (z==ep.pos && passive)) continue;
        int guard=salt_contact(ep,z);
        if(guard>=0 && (passive || ep.is_clan(guard))) continue;
        int d=clan_distance(z,target)+tile_cost[4+travel_terrain[z]];
        if(d<score && d<=clan_distance(at,target)+8) {best=z;score=d;}
    }
    return best;
}
D void clan_engage(Episode &ep,Party &p,Random &r,int i,bool home,int town=-1) {
    int g=salt_mover[i];
    if(home || town>=0) {
        ep.pending_fort|=bit(i);
        ep.post_target[i]=town+1;
    }
    else ep.pending|=bit(i);
    int power=clan_strength(ep.roster(g),ep.health(g));
    const Party &def=town>=0?ep.towns[town]:(home?ep.reserve:p);
    int spell=clan_spell(ep,p,i,power,clan_player_strength(def),town>=0 || home || ep.settlement(),r);
    if(spell==4) {
        int j=salt_mobile_index[SEAL_BIRD];
        ep.order[j]=STAND_ORDER;
        ep.set_health(SEAL_BIRD,0);
        seal_activate(ep,SEAL_BIRD,ep.mobile[i]);
        ep.pending|=bit(j);
    } else if(spell>=0) ep.promises[i]=spell+1;
    ++ep.m[M_clans_attacks];
    EVENT(78,g,town>=0?town+2:int(home),spell+1);
}
D void clan_intercept(Episode &ep,Party &p,Random &r,int i) {
    // The lone Baroness has a disabling attack and tries to disengage.
    // She never borrows the Duke's units, consumables, gold or decisions.
    int g=salt_mover[i];
    ++ep.m[M_baroness_fights];
    ClanSide enemy(ep.roster(g),ep.health(g),ep.formation(g)),def(U_BARONESS,ep.bar_hp,1);
    int stunned=-1,best=0;
    for(int q=enemy.live;q;q&=q-1) {
        int j=first(q),k=enemy.type(j);
        if(unit_damage[k]>best && !((unit_immune[k]|unit_ward[k])&S_MIND)) {stunned=j;best=unit_damage[k];}
    }
    if(stunned>=0 && !connects(r,unit_accuracy[U_BARONESS])) stunned=-1;
    // Everyone with higher initiative acts before she can escape. On
    // subsequent encounters she remains vulnerable in the field.
    for(int q=enemy.live;q && def.live;q&=q-1) {
        int j=first(q),k=enemy.type(j);
        bool faster=unit_initiative[k]+r.range(10)>unit_initiative[U_BARONESS]+r.range(10);
        if(faster || j!=stunned) enemy.strike(j,def,r);
    }
    ep.bar_hp=lane(def.hp,0);
    if(!ep.bar_hp) {
        ++ep.m[M_baroness_dead];
        ep.bar_mp=0;
        ep.bar_target=-1;
        clan_progress(ep,i,unit_exp[U_BARONESS]);
    }
    EVENT(85,g,ep.bar_at,ep.bar_hp);
}
D void clan_turn(Episode &ep,Party &p,Random &r,int i,bool sees) {
    int g=salt_mover[i];
    if(!CLAN_PLANTER_ENABLED && g==SEAL_ROD) return;
    if(!ep.remaining.has(g) || ep.order[i]==STAND_ORDER || ep.m[M_enemy_capital]) return;
    if(i<4) clan_heal(ep,p,i);
    int origin=ep.mobile[i],mp=clan_move[i];
    if(!i && !ep.nights) mp=15; // Native MOVE of the stack inside Tellumor.
    if(!lane(ep.health(g),clan_leader[i])) mp/=2;
    int parked=g==SEAL_ROD && seal_on_rod(ep,origin,ep.land.rods)?mp:0;
    bool support=ep.order[i]==ASSIST_ORDER;
    bool passive=support || g==SEAL_ROD;
    if(support && !ep.remaining.has(SEAL_ALDERIC)) {
        if(g==SEAL_ENGINEER) {ep.order[i]=FREE_ORDER;passive=support=false;}
        else return;
    }
    int last=-1,prev=-1;
    // A long walk can pass a bag or a city. Reconsider the target after
    // interacting. Bound zero-cost interactions independently of movement.
    #pragma unroll 1
    for(int task_num=0;task_num<4 && mp>0;task_num++) {
        ClanTask task=clan_choose(ep,p,i,sees);
        if(task.action==AI_WAIT || task.to==last) break;
        last=task.to;
        if(i<4) ep.goal[i]=task.to;
        if(ep.stationary.has(g)) seal_activate(ep,g,origin);
        if(i<4 && !passive && clan_distance(ep.mobile[i],task.to)>mp) {
            int dir=clan_next[task.to*NCELLS+ep.mobile[i]];
            int kind=dir<8?travel_terrain[ep.mobile[i]+delta[dir]]:0;
            if(kind==T_FOREST && clan_cast(ep,p,i,1)) ep.active_support|=bit(i);
            if(kind==T_WATER && clan_cast(ep,p,i,6)) ep.active_magic|=bit(i);
        }
        bool done=false;
        #pragma unroll 1
        while(mp>0) {
            int at=ep.mobile[i];
            if(task.action==AI_MINE && (ep.land.ours&bit(task.id)) &&
               clan_range(at,ep.rod_at[task.id])<=clan_scout[i]) task.to=ep.rod_at[task.id];
            if(task.action==AI_ESCORT && clan_range(at,task.to)<=2) {mp=0;break;}
            if((support || task.action==AI_SCOUT) && clan_range(at,task.to)<=1) {mp=0;break;}
            if(at==task.to) {done=true;break;}
            int next=clan_step(ep,i,task.to,prev,passive);
            if(next<0) {mp=0;break;}
            if(next==ep.pos || next==HOME) {
                if(!passive) clan_engage(ep,p,r,i,next!=ep.pos);
                mp=0;
                break;
            }
            int post=salt_fort[next]-1;
            if(ep.owned(post) && ep.towns[post].live()) {
                if(!passive) clan_engage(ep,p,r,i,false,post);
                mp=0;break;
            }
            if(ep.bar_hp && next==ep.bar_at) {
                if(!passive) clan_intercept(ep,p,r,i);
                mp=0;break;
            }
            int enemy=salt_contact(ep,next);
            if(enemy<0 && !passive && ep.order[i]==MOVE_ZONE_ORDER) {
                for(int q=salt_zones[next];q;q&=q-1) {
                    int guard=next+delta[first(q)],foe=salt_static_at(ep,guard);
                    if(foe>=0 && !ep.is_clan(foe) && salt_beside(guard,at)) {enemy=foe;break;}
                }
            }
            if(enemy>=0) {
                if(ep.is_clan(enemy) || passive) {mp=0;break;}
                bool win=clan_battle(ep,p,r,i,enemy);
                if(!ep.remaining.has(g)) return;
                if(!win) {mp=0;break;}
                mp=max(0,mp-(clan_move[i]+1)/2);
                // Winning a city battle transfers the town even if the
                // attack consumed the stack's last movement point.
                int city=salt_fort[next]-1;
                if(city>=0 && city<N_TOWNS) clan_capture(ep,p,city);
                if(!mp) break;
            }
            int t=travel_terrain[next];
            bool bonus=(t==T_FOREST && (ep.active_support&bit(i))) ||
                       (t==T_WATER && (ep.active_magic&bit(i)));
            mp-=bonus?2:tile_cost[4+t];
            prev=at;
            ep.mobile[i]=next;
            ++ep.m[M_army_steps];
            clan_reveal(ep,next,clan_scout[i]);
            if(!support && g!=SEAL_ROD) clan_pickup(ep,p,i);
            if(salt_fort[next]) clan_capture(ep,p,salt_fort[next]-1);
            if((g==SEAL_MESSENGER && (salt_trigger[next]&16)) ||
               (g==SEAL_GYMNER && (salt_trigger[next]&8))) {
                clan_arrival(ep,p,i);
                mp=0;break;
            }
            if(next==task.to) {done=true;break;}
            if(!passive && !sees && clan_range(next,ep.pos)<=clan_scout[i] && ep.pos!=HOME) {
                sees=true;
                if(ep.order[i]==FREE_ORDER) break;
            }
        }
        if(done) {
            if(task.action==AI_RUIN && mp>0 && ep.remaining.has(task.id)) {
                if(!clan_battle(ep,p,r,i,task.id)) break;
                mp=max(0,mp-(clan_move[i]+1)/2);
            } else if(task.action==AI_RECOVER) {clan_heal(ep,p,i);break;}
            else if(task.action==AI_MINE && mp<=0) break;
            else if(task.action==AI_ZONE) {clan_arrival(ep,p,i);break;}
            else clan_interact(ep,p,i,task);
            if(task.action==AI_MINE || task.action==AI_SHOP) break;
        }
    }
    if(parked && ep.mobile[i]==origin && prev<0) {
        // No move was taken. Leave the rod and, if possible, move far
        // enough that our zone of control no longer covers its square.
        mp=parked;
        for(int step=1;step<=2;step++) {
            int at=ep.mobile[i],next=-1;
            for(int q=salt_movable[at];q;q&=q-1) {
                int to=at+delta[first(q)];
                if(clan_range(origin,to)!=step || !seal_free_step(ep,to,mp)) continue;
                if(next<0 || clan_distance(to,EMPIRE_GATE)<clan_distance(next,EMPIRE_GATE)) next=to;
            }
            if(next<0) break;
            mp-=tile_cost[4+travel_terrain[next]];
            ep.mobile[i]=next;
            ++ep.m[M_army_steps];
            clan_reveal(ep,next,clan_scout[i]);
        }
    }
    if(origin!=ep.mobile[i]) EVENT(52,g,ep.mobile[i],max(0,mp));
}
D void clan_land(Episode &ep) {
    // The first morning is already on the map in S100. A rod planted
    // during the turn gets its next quota on the next Clans morning.
    if(!ep.nights) return;
    ep.land.grow(N_TOWNS+1,CAPITAL_GROWTH,2);
    for(int f=0;f<N_TOWNS;f++) if(ep.ai_cities&bit(f))
        ep.land.grow(f+1,city_quota[ep.town_level(f)],2);
    ep.grow_rods(ep.land.rods,2);
}
D void clan_tick(Party &p,Episode &ep,Random &r) {
    if(ep.m[M_enemy_capital]) return;
    int before=ep.land.mines();
    clan_land(ep);
    clan_economy(ep,p);
    bool sees=clan_sees_duke(ep);
    #pragma unroll 1
    for(int i=0;i<SALT_MOVERS && !ep.clear;i++) {
        int g=salt_mover[i];
        if(!ep.remaining.has(g) || ep.order[i]==STAND_ORDER) continue;
        if(!sees && !ep.bar_hp && ep.order[i]==GUARD_ORDER && ep.mobile[i]==salt_origin[g]) continue;
        if(!sees && ep.order[i]==ESCORT_ORDER && !ep.m[M_march_order]) continue;
        clan_turn(ep,p,r,i,sees);
    }
    ep.m[M_mines_lost]+=__popc(before&~ep.land.mines());
}
