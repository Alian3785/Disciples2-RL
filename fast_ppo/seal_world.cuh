// S100 world resolution. Turn 1 starts after the introduction and before
// the Duke's first action, exactly as in the captured SG.
D void salt_begin(Party &p,Episode &ep) {
    p.units=p.hp=Six{};
    p.gold=SALT_GOLD;
    p.load=0;
    Party &def=ep.reserve;
    def.units=def.hp=Six{};
    def.leader=SALT_SLOT;
    def.skills=def.hands=def.gold=def.load=0;
    def.inv=def.more=0;
    for(int f=0;f<N_TOWNS;f++) {
        Party &guard=ep.towns[f];
        guard.units=guard.hp=Six{};
        guard.skills=guard.hands=guard.gold=guard.load=0;
        guard.inv=guard.more=0;
    }
    for(int j=0;j<6;j++) {
        p.place(j,salt_start[j],salt_hp[j]);
        int k=seal_reserve[j];
        def.place(j,k,unit_hp[k]);
        if(k && k!=SALT_GUARD) def.load+=unit_size[k];
    }
    for(int j=0;j<5;j++) ep.m[M_credited_mana_infernal+j]=ep.mana[j]=salt_mana[j];
    ep.stationary=ep.remaining;
    for(int i=0;i<SALT_MOVERS;i++) {
        ep.mobile[i]=salt_origin[salt_mover[i]];
        ep.order[i]=clan_order[i];
    }
    for(int i=0;i<6;i++) {
        int g=i==5?SEAL_CITY_GUARD:i==4?MIZRAEL:salt_mover[i];
        ep.parties[i]=enemy_id[g];
        ep.layouts[i]=enemy_slot[g];
    }
    #pragma unroll 1
    for(int j=0;j<SEAL_FIRST+N_BAGS+SALT_MINES+2;j++) if(clan_view[clan_objects[j]]) {
        int k=j-SEAL_FIRST;
        if(k<0) ep.observed|=flag64(j);
        else if(k<N_BAGS) ep.visible_bags|=bit(k);
        else if(k<N_BAGS+SALT_MINES) ep.visible_mines|=bit(k-N_BAGS);
        else ep.visible_shops|=bit(k-N_BAGS-SALT_MINES);
    }
    // Capital potions are already in START_INVENTORY. Equipment uses
    // the same one-shot source table as every other settlement.
    int source=salt_source[N_BAGS+SALT_RUINS+1+N_TOWNS];
    if(source>=0) {
        int movement=p.moves();
        receive_items(p,ep,source,movement);
    }
    ep.refresh_sight(p);
    ep.gymner_hp=0;
    for(int j=0;j<6;j++) ep.gymner_hp+=lane(enemy_health[SEAL_GYMNER],j);
    ep.m[M_gold_start]=p.gold;
    ep.m[M_seal_start]=p.occupied()==2 && p.level()==1 && p.life(1)==150 && def.load==4 &&
        def.life(SALT_SLOT)==900 && !ep.temple && !ep.tower && !p.built && !ep.learned;
    EVENT(0,p.moves(),ep.surveyed);
}
D bool salt_goal(const Party &p,const Episode &ep) {
    return !ep.lost && !ep.remaining.has(SEAL_GYMNER);
}
D void seal_day(Party &p,Episode &ep) {
    int day=ep.nights+1;
    if(day==SEAL_FREE) clan_release(ep,p);
    if(day==SEAL_MARCH && ep.remaining.has(SEAL_GYMNER)) {
        int i=salt_mobile_index[SEAL_GYMNER];
        ep.order[i]=DEFEND_ZONE_ORDER;
        seal_activate(ep,SEAL_GYMNER,ep.mobile[i]);
        ep.m[M_march_order]=1;
        // EV0004 enables the two linked trigger zones again. A one-shot
        // event which has already fired still cannot fire twice.
        ep.fired&=~8;
        EVENT(51,4,SEAL_GYMNER);
    }
    if(day>=SEAL_END && ep.ritual && ep.remaining.has(SEAL_GYMNER)) {
        ep.lost=ep.m[M_ritual_fail]=1;
        EVENT(51,22,SEAL_GYMNER);
    }
}
D void seal_party_spell(Party &p,Episode &ep,int damage,int source) {
    for(int j=0;j<6;j++) if(p.life(j)) {
        int k=p.id(j);
        if((unit_immune[k]|unit_ward[k]|p.wards(j)|potion_ward(p.buffs(j)))&source) continue;
        int now=max(0,p.life(j)-damage);
        p.hp.set(j,now);
        ep.m[M_deaths]+=now==0;
    }
    if(!p.alive()) {p.hands=0;ep.eyes=false;}
    if(!p.live()) ep.lost=1;
}
D int seal_free_tile(const Episode &ep,int dest) {
    if(dest!=ep.pos && salt_contact(ep,dest)<0) return dest;
    for(int q=salt_movable[dest];q;q&=q-1) {
        int t=dest+delta[first(q)];
        if(t!=ep.pos && salt_contact(ep,t)<0 && !salt_fort[t]) return t;
    }
    return -1;
}
D void seal_triggers(Party &p,Episode &ep) {
    int q=salt_trigger[ep.pos]&7&~ep.fired;
    if(!q) return;
    if((q&1) && !(ep.fired&8) && ep.remaining.has(SEAL_SNOW)) {
        ep.fired|=1|8;
        ++ep.m[M_blizzard];
        seal_party_spell(p,ep,15,S_WATER);
        EVENT(51,7,SEAL_SNOW);
    }
    if((q&2) && !(ep.fired&8) && ep.remaining.has(SEAL_CALL)) {
        int at=seal_free_tile(ep,salt_origin[SEAL_VALKYRIE]);
        if(at>=0) {
            ep.fired|=2|8;
            seal_activate(ep,SEAL_VALKYRIE,at);
            ep.summoned_days=1;
            ++ep.m[M_valkyrie];
            EVENT(51,8,SEAL_VALKYRIE);
        }
    }
    if((q&4) && ep.remaining.has(SEAL_SOUTH)) {
        int at=seal_free_tile(ep,SEAL_TELEPORT);
        if(at>=0) {
            ep.fired|=4;
            seal_activate(ep,SEAL_SOUTH,at);
            ++ep.m[M_ambush];
            EVENT(51,19,SEAL_SOUTH);
        }
    }
}
D void salt_night(Party &p,Episode &ep,int &mp,Random &r) {
    // The enemy's income and actions occur before the next human payday.
    // Defenders fight before receiving their next morning's healing.
    if(!ep.dispatch) {
        seal_baroness_turn(p,ep);
        ep.restore_enemies();
        clan_tick(p,ep,r);
        ep.refresh_sight(p);
        ep.dispatch=1;
        if(ep.pending || ep.pending_fort || ep.clear) return;
    }
    ep.dispatch=0;
    if(ep.summoned_days && !--ep.summoned_days) seal_remove(ep,SEAL_VALKYRIE);
    ++ep.nights;
    ep.town_offers=0;
    seal_day(p,ep);
    if(ep.lost || ep.clear) return;
    if(ep.nights>=DAYS) return;
    int side=ep.land.owner(ep.pos);
    ep.m[M_own_land_rests]+=side==1 && !ep.settlement();
    ep.m[M_foreign_land_rests]+=side==2 && !ep.settlement();
    ep.m[M_skill_healing]+=p.recover(ep.rest_bonus(side));
    ep.reserve.recover(35);
    for(int f=0;f<N_TOWNS;f++) if(ep.owned(f) && ep.towns[f].load)
        ep.towns[f].recover(city_rest[ep.town_level(f)]);
    if(ep.bar_hp) {
        ep.bar_mp=BARONESS_MP;
        int recovery=unit_regen[U_BARONESS]+WARRIOR_REGEN+(ep.land.owner(ep.bar_at)==1?10:0);
        ep.bar_hp=min(int(unit_hp[U_BARONESS]),ep.bar_hp+unit_hp[U_BARONESS]*recovery/100);
    }
    ep.advance_land(p);
    mp=p.moves();
    magic_night(ep);
    EVENT(7,mp,0);
}
D void seal_take(Party &p,Episode &ep,int source,int &mp) {
    salt_take(p,ep,source,mp);
    ep.scrolls|=seal_scroll[source];
    ep.m[M_scrolls_found]+=__popc(seal_scroll[source]);
}
D int salt_pickup(Party &p,Episode &ep,int &mp) {
    int count=0;
    #pragma unroll 1
    for(int q=salt_bag[ep.pos]&~u32(ep.opened);q;q&=q-1) {
        int i=first(q);
        if(salt_contact(ep,salt_chest[i])>=0) continue;
        ep.opened|=flag64(i);
        ep.notebook&=~flag64(i);
        ++count;
        ++ep.m[M_bags_opened];
        seal_take(p,ep,i,mp);
        EVENT(6,i);
    }
    if(p.alive()) {
        for(int q=ep.land.rods;q;q&=q-1) {
            int j=first(q);
            if(mp>0 && ep.remove_enemy_rod(j,ep.pos,1)) {
                mp=0;
                EVENT(79,j);
            }
        }
    }
    return count;
}
D void salt_capture(Party &p,Episode &ep,int city,int &mp) {
    ep.pos=city_gate[city];
    ep.captured|=bit(city);
    ep.ai_cities&=~bit(city);
    if(!(ep.town_claimed&bit(city))) {
        ep.town_claimed|=bit(city);
        seal_take(p,ep,N_BAGS+SALT_RUINS+1+city,mp);
        ++ep.m[M_town_captures];
    }
    ep.land_step(city+1);
    ep.sync_posts();
    ep.check_gymner();
    EVENT(41,city);
}
D bool seal_at_town(const Party &p,const Episode &ep,int f) {
    return ep.owned(f) && ep.city()==f && !ep.defending && p.alive();
}
D int seal_town_take_mask(const Party &p,const Episode &ep,int f) {
    if(!seal_at_town(p,ep,f) || p.vacant()<=0) return 0;
    const Party &guard=ep.towns[f];
    int mask=0;
    for(int i=0;i<6;i++) if(guard.life(i) && salt_transfer_slot(guard,p,i,true)>=0) mask|=bit(i);
    return mask;
}
D bool seal_town_take(Party &p,Episode &ep,int f,int i) {
    if(unsigned(i)>=6 || !(seal_town_take_mask(p,ep,f)&bit(i))) return false;
    Party &guard=ep.towns[f];
    int k=guard.id(i),target=salt_transfer_slot(guard,p,i,true);
    p.place(target,k,guard.life(i),guard.exp(i),guard.buffs(i)&P_PERMANENT);
    p.load+=unit_size[k];
    guard.place(i,0,0);
    guard.load-=unit_size[k];
    ep.peak_load=max(ep.peak_load,p.load);
    ++ep.m[M_reserve_transfers];
    ++ep.m[M_town_transfers];
    EVENT(88,f,k,i|(target<<8));
    return true;
}
D int seal_town_offers(const Party &p,const Episode &ep,int f) {
    if(!seal_at_town(p,ep,f)) return 0;
    const Party &guard=ep.towns[f];
    int space=min(6,ep.town_level(f)+1)-guard.load,mask=0;
    for(int j=0;j<5;j++) if(p.gold>=price[j] && (j!=3 || p.shrine) &&
       unit_size[offer[j]]<=space && recruit_squares(guard,offer[j])) mask|=bit(j);
    return mask;
}
D bool seal_town_hire(Party &p,Episode &ep,int f,int j) {
    if(unsigned(j)>=5 || !(seal_town_offers(p,ep,f)&bit(j))) return false;
    Party &guard=ep.towns[f];
    int k=offer[j],i=first(recruit_squares(guard,k));
    guard.place(i,k,unit_hp[k]);
    guard.load+=unit_size[k];
    p.gold-=price[j];ep.m[M_spent]+=price[j];
    ++ep.m[M_reserve_hires];
    ++ep.m[M_town_hires];
    EVENT(87,f,k,i);
    return true;
}
template<bool learn>
__device__ __noinline__ void seal_town_services(Party &p,Agent &agent,Random &r,Episode &ep) {
    int f=ep.city();
    if(!seal_at_town(p,ep,f)) return;
    #pragma unroll 1
    while(!ep.capped()) {
        int mask=seal_town_take_mask(p,ep,f);
        if(!mask) break;
        int a=choice<learn>(agent,r,ep,5632+mask+64*(min(4,p.vacant())-1),-1);
        if(!a) break;
        if(!seal_town_take(p,ep,f,a-1)) {++ep.m[M_illegal_service];return;}
    }
    if(ep.capped()) return;
    int mask=seal_town_offers(p,ep,f);
    if(!mask) return;
    int a=choice<learn>(agent,r,ep,5120+mask+256*int(ep.towns[f].load>0),-1);
    if(a && !seal_town_hire(p,ep,f,a-1)) ++ep.m[M_illegal_service];
}
D void salt_victory(int g,Party &p,Episode &ep,int &mp,bool remote) {
    if(!ep.remaining.has(g)) return;
    int tile=ep.location(g);
    seal_remove(ep,g);
    ep.last_progress=ep.nights;
    ++ep.victories;
    ++ep.m[M_defeat_0+g];
    if(!remote) {
        ++ep.m[M_duke_wins];
        ep.m[M_neutral_wins]+=!ep.is_clan(g) && !ep.is_ruin(g);
    }
    if(g==SEAL_GYMNER) {
        ep.m[M_gymner_contact]=ep.clear=1;
        EVENT(51,11,g);
        EVENT(51,16,g);
    }
    if(g==SEAL_MESSENGER) ep.m[M_messenger_killed]=1;
    if(ep.is_ruin(g)) {
        int ruin=g-RUIN_FIRST;
        ep.notebook&=~flag64(Episode::SITE_BIT+ruin);
        ++ep.m[M_ruins_cleared];
        ep.credit(p,ruin_gold[ruin]);
        ep.m[M_gold_ruins]+=ruin_gold[ruin];
        seal_take(p,ep,N_BAGS+ruin,mp);
        EVENT(31,ruin,ruin_gold[ruin]);
    }
    int town=salt_fort[tile]-1;
    if(town>=0 && town<=N_TOWNS && salt_contact(ep,tile)<0) {
        if(town==N_TOWNS && !ep.m[M_enemy_capital]) {
            ep.m[M_enemy_capital]=1;
            ep.ai_cities=0;
            ep.land.remove_rods(ep.land.rods);
            seal_take(p,ep,N_BAGS+SALT_RUINS,mp);
        } else if(town<N_TOWNS && !remote && !ep.owned(town)) salt_capture(p,ep,town,mp);
    }
    EVENT(16,g,mp);
}

template<bool learn>
D void salt_trade(Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    int shop=salt_shop[ep.pos]-1;
    if(shop<0 || !p.alive()) return;
    if(!shop) {++ep.m[M_merchant_visits];autosell(p,ep);}
    else ++ep.m[M_tower_visits];
    #pragma unroll 1
    while(!ep.capped()) {
        int mask=0;
        if(!shop) {
            for(int j=0;j<SEAL_SHOP;j++)
                if(((ep.goods>>(4*j))&15) && p.count(salt_goods[j])<15 && p.gold>=salt_price[j]) mask|=bit(j);
            // The Duke has no L_WAND_SCROLL_USE. Sell at the merchant
            // instead of granting spells or a fictitious reader.
            if(ep.scrolls) mask|=bit(SEAL_SHOP);
        } else {
            for(int j=0;j<SEAL_BOOK;j++) if(!(ep.learned&bit(yolan_id[j])) && p.gold>=yolan_price[j])
                mask|=bit(j);
        }
        if(!mask) break;
        int row=LANDMARK_ID+6144+mask+256*(shop+4*int(bool(p.wounded())));
        int a=choice<learn>(agent,r,ep,row,-1)-1;
        if(a<0) break;
        int cost;
        if(!shop && a==SEAL_SHOP) {
            int income=40*__popc(ep.scrolls);
            ep.scrolls=0;
            ep.credit(p,income);
            ep.m[M_scroll_sales]+=income;
            EVENT(58,shop,a,income);
            continue;
        }
        if(!shop) {
            ep.goods-=1u<<(4*a);
            cost=salt_price[a];
            p.receive(salt_goods[a]);
            ++ep.m[M_purchases];
            ++ep.m[M_buy_healing+seal_ware[a]];
        } else {
            int spell=yolan_id[a];
            cost=yolan_price[a];
            ep.learned|=bit(spell);
            ++ep.m[M_event_learned_0+spell];
            ++ep.m[M_tower_buys];
        }
        p.gold-=cost;
        ep.m[M_spent]+=cost;
        ep.m[M_shop_cost]+=cost;
        EVENT(58,shop,a,cost);
    }
}

// One optional formation choice for the starting garrison. The ordinary
// individual transfers, equipment and hiring menus still operate afterwards.
template<bool learn>
D void seal_deploy(Party &p,Agent &agent,Random &r,Episode &ep) {
    int a=choice<learn>(agent,r,ep,LANDMARK_ID+6144+31+256*7,-1);
    if(!a) return;
    if(a==1 || a==2 || a==5) salt_transfer(p,ep,0,true);
    if(a==2 || a==3 || a==4) salt_transfer(p,ep,3,true);
    if(a==4 || a==5) salt_transfer(p,ep,2,true);
    ep.m[M_first_party]=1;
    ep.m[M_first_party_load]=p.load;
}
