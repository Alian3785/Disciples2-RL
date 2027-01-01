// Guard command rules are compiled only into S143. Selecting an owned site
// remotely changes its recruitment, healing and formation menu. It never
// moves units: both ends of a transfer must be physically at one entrance.
D int wild_transfer_slot(const Party &p,const Episode &ep,int site,int i,bool take) {
    if(site<0 || site>N_TOWNS || !ep.controlled(site) || ep.settlement_at(ep.pos)!=site ||
       unsigned(i)>=6 || !leader_unit(p.id(p.leader))) return -1;
    const Party &def=ep.defenders[site];
    if(!take && (def.load+unit_size[p.id(i)]>ep.capacity(site) || p.live()==bit(i))) return -1;
    return take?salt_transfer_slot(def,p,i,true):salt_transfer_slot(p,def,i,false);
}
D bool wild_transfer(Party &p,Episode &ep,int site,int i,bool take) {
    int dest=wild_transfer_slot(p,ep,site,i,take);
    if(dest<0) return false;
    Party &def=ep.defenders[site];
    Party &from=take?def:p;
    Party &to=take?p:def;
    int k=from.id(i),effects=from.buffs(i)&P_PERMANENT;
    to.place(dest,k,min(from.life(i),to.maximum_for(k,effects)),from.exp(i),effects);
    from.place(i,0,0);
    to.load+=unit_size[k];
    from.load-=unit_size[k];
    if(def.load) ep.guarded|=bit(site); else ep.guarded&=~bit(site);
    ep.peak_load=max(ep.peak_load,p.load);
    ++ep.m[M_reserve_transfers];
    ++ep.m[take?M_to_party:M_to_guard];
    ep.m[M_city_transfers]+=site!=N_TOWNS;
    ep.m[M_capital_stores]+=site==N_TOWNS && !take;
    EVENT(56,take,i,dest|(u64(site)<<8)|(u64(k)<<16));
    return true;
}
D int wild_recruits(const Party &p,const Episode &ep,int site) {
    if(!ep.controlled(site)) return 0;
    const Party &def=ep.defenders[site];
    int hires=0;
    for(int j=0;j<5;j++) {
        if(p.gold>=price[j] && (j!=3 || p.shrine) && def.load+unit_size[offer[j]]<=ep.capacity(site)
           && recruit_squares(def,offer[j])) hires|=bit(j);
    }
    return hires;
}
D bool wild_enlist(Party &p,Episode &ep,int site,int j) {
    if(unsigned(j)>=5 || !(wild_recruits(p,ep,site)&bit(j))) return false;
    Party &def=ep.defenders[site];
    int k=offer[j], dest=first(recruit_squares(def,k));
    def.place(dest,k,unit_hp[k]);
    def.load+=unit_size[k];
    ep.guarded|=bit(site);
    p.gold-=price[j];
    ep.m[M_spent]+=price[j];
    ++ep.m[M_reserve_hires];
    ++ep.m[site==N_TOWNS?M_capital_hires:M_city_reserves];
    EVENT(53,j,dest,site);
    return true;
}
D bool wild_restore(Party &p,Episode &ep,int site,int i) {
    if(!ep.temple || unsigned(i)>=6 || !ep.controlled(site)) return false;
    Party &def=ep.defenders[site];
    int k=def.id(i),hp=def.life(i);
    if(!k || hp>=def.maximum(i)) return false;
    int restored=hp?min(def.maximum(i)-hp,p.gold/max(1,int(unit_heal[k]))):1;
    int bill=hp?restored*unit_heal[k]:unit_revive[k];
    if(!restored || bill>p.gold) return false;
    def.hp.set(i,hp+restored);
    p.gold-=bill;
    ep.m[M_spent]+=bill;
    ep.m[M_temple_cost]+=bill;
    ++ep.m[hp?M_reserve_heals:M_reserve_revivals];
    ep.m[hp?M_capital_heals:M_capital_revives]+=site==N_TOWNS;
    EVENT(54,i,restored,site);
    return true;
}
D int wild_swap_targets(const Party &def,int site,int i) {
    int mask=0,large=def.large(),occupied=def.occupied();
    for(int j=0;j<6;j++) {
        if(!swap_legal(def,i,j,large,occupied)) continue;
        if(site==N_TOWNS) {
            if(i==SALT_SLOT || j==SALT_SLOT) continue;
            if((large&(bit(col(i))|bit(col(j)))) && (col(i)==col(SALT_SLOT) || col(j)==col(SALT_SLOT))) continue;
        }
        mask|=bit(j);
    }
    return mask;
}
D bool wild_swap(Party &p,Episode &ep,int site,int i,int j) {
    if(!ep.controlled(site) || unsigned(i)>=6 || unsigned(j)>=6) return false;
    Party &def=ep.defenders[site];
    if(!(wild_swap_targets(def,site,i)&bit(j))) return false;
    if(def.large()&(bit(col(i))|bit(col(j)))) {
        def.exchange(col(i),col(j));
        def.exchange(3+col(i),3+col(j));
    } else def.exchange(i,j);
    def.used|=pair_bit(i,j);
    ++def.swaps;
    ++ep.m[M_fort_swaps];
    EVENT(57,i,j,site);
    return true;
}

#ifdef WILD_DEFENSE
template<bool learn>
D int fort_choice(Agent &agent,Random &r,Episode &ep,const Party &p,int s,int cost,
                  int site,int attacker,int kind);
#endif // WILD_DEFENSE
template<bool learn>
D void wild_services(Party &p,Agent &agent,Random &r,Episode &ep,int attacker) {
    int site=ep.settlement()?ep.settlement_at(ep.pos):N_TOWNS;
    int visited=0,exchange=0;
    #pragma unroll 1
    while(!ep.capped()) {
        Party &def=ep.defenders[site];
        visited|=bit(site);
        int hires=wild_recruits(p,ep,site),treats=0,store=0,take=0,shift=0;
        bool local=ep.settlement_at(ep.pos)==site;
        #pragma unroll 1
        for(int i=0;i<6;i++) {
            int k=def.id(i);
            if(ep.temple && k && def.life(i)<def.maximum(i) &&
               p.gold>=(def.life(i)?unit_heal[k]:unit_revive[k])) treats|=bit(i);
            if(local && exchange<6) {
                if(wild_transfer_slot(p,ep,site,i,false)>=0) store|=bit(i);
                if(wild_transfer_slot(p,ep,site,i,true)>=0) take|=bit(i);
            }
            if(def.load && def.swaps<3 && wild_swap_targets(def,site,i)) shift|=bit(i);
        }
        int other=(ep.captured|bit(N_TOWNS))&~visited;
        int options=bool(hires)+2*bool(treats)+4*bool(store)+8*bool(take)+16*bool(shift)+32*bool(other);
        if(!options) return;
        int ctx=(site==N_TOWNS)+2*local+4*(attacker>=0)+8*(def.load>=3)+16*(p.gold>=500);
#ifdef WILD_DEFENSE
        int kind=fort_choice<learn>(agent,r,ep,p,LANDMARK_ID+2048+options+64*ctx,-2,site,attacker,0);
#else // WILD_DEFENSE
        int kind=choice<learn>(agent,r,ep,LANDMARK_ID+2048+options+64*ctx,-2);
#endif // WILD_DEFENSE
        if(!kind || ep.capped()) return;
        if(kind==6) {
            // At most eight other controlled settlements, ranked by site ID.
            int mask=(1<<__popc(other))-1;
            int dest=choice<learn>(agent,r,ep,LANDMARK_ID+6144+mask+256*7,-1)-1;
            if(dest<0) return;
            site=nth_bit(other,dest);
            ++ep.m[M_fort_visits];
            EVENT(64,site);
            continue;
        }
        int mask=kind==1?hires:kind==2?treats:kind==3?store:kind==4?take:shift;
        int row=LANDMARK_ID+4096+mask+64*(kind+8*int(site==N_TOWNS)+16*(attacker>=0));
#ifdef WILD_DEFENSE
        int i=fort_choice<learn>(agent,r,ep,p,row,-1,site,attacker,kind)-1;
#else // WILD_DEFENSE
        int i=choice<learn>(agent,r,ep,row,-1)-1;
#endif // WILD_DEFENSE
        if(i<0) return;
        bool ok;
        if(kind==5) {
            if(ep.capped()) return;
            int dests=wild_swap_targets(def,site,i);
#ifdef WILD_DEFENSE
            int j=fort_choice<learn>(agent,r,ep,p,LANDMARK_ID+4096+dests+64*(16+i),-1,site,attacker,5)-1;
#else // WILD_DEFENSE
            int j=choice<learn>(agent,r,ep,LANDMARK_ID+4096+dests+64*(16+i),-1)-1;
#endif // WILD_DEFENSE
            if(j<0) return;
            ok=wild_swap(p,ep,site,i,j);
        } else {
            ok=kind==1?wild_enlist(p,ep,site,i):kind==2?wild_restore(p,ep,site,i):wild_transfer(p,ep,site,i,kind==4);
            exchange+=kind>=3;
            if(learn && kind>=3) agent.reward(-16);
        }
        if(!ok) {++ep.m[M_illegal_service];return;}
    }
}

D int wild_rod_mask(const Party &p,const Episode &ep) {
    if(!ep.baroness) return p.gold>=BARONESS_COST?1:0;
    if(p.gold<ROD_COST) return 0;
    int options=0;
    for(int i=0;i<ROD_COUNT;i++) {
        if(!(ep.land.mines()&bit(wild_source[i])) && !ep.remaining.has(wild_guard[i]))
            options|=bit(1+i);
    }
    return options;
}
D bool wild_rod(Party &p,Episode &ep,int a) {
    if(unsigned(a)>ROD_COUNT || !(wild_rod_mask(p,ep)&bit(a))) return false;
    int cost=a?ROD_COST:BARONESS_COST;
    p.gold-=cost;
    ep.m[M_spent]+=cost;
    ep.m[M_rod_cost]+=cost;
    if(a) {
        ep.land.rods|=bit(wild_source[a-1]);
        ++ep.m[M_rod_count];
        ++ep.m[M_rod_0+a-1];
    } else {
        ep.baroness=true;
        ++ep.m[M_baroness];
    }
    EVENT(65,a,cost);
    return true;
}
template<bool learn>
D void wild_rods(Party &p,Agent &agent,Random &r,Episode &ep) {
    #pragma unroll 1
    while(!ep.capped()) {
        int mask=wild_rod_mask(p,ep);
        if(!mask) return;
        int available=0;
        for(int j=0;j<ROD_COUNT;j++) available+=!ep.remaining.has(wild_guard[j])
                                               && !(ep.land.mines()&bit(wild_source[j]));
        int ctx=(p.gold>=450)+2*bool(available)+4*ep.tower+8*(p.gold>=900);
        int a=choice<learn>(agent,r,ep,4096+mask+64*ctx,-1)-1;
        if(a<0) return;
        if(!wild_rod(p,ep,a)) {++ep.m[M_illegal_service];return;}
        if(learn && a) agent.reward(256);
    }
}

D bool wild_free_thief(const Episode &ep) {return ep.thief && ep.attempts<2;}
D bool wild_can_poison(const Party &p,const Episode &ep,int target) {
    return target>=0 && (wild_free_thief(ep) || p.gold>=THIEF_COST+int(ep.attempts>0));
}
D bool wild_poison(Party &p,Episode &ep,Random &r,int g) {
    if(!wild_can_poison(p,ep,g) || g!=wild_attacker(ep)) return false;
    if(!wild_free_thief(ep)) {
        p.gold-=THIEF_COST;
        ep.m[M_spent]+=THIEF_COST;
        ep.m[M_thief_gold]+=THIEF_COST;
        ++ep.m[M_thief_recruits];
        ep.attempts=0;
    } else ++ep.m[M_thief_free];
    ++ep.attempts;
    ++ep.m[M_thief_uses];
    ep.thief=r.range(100)<THIEF_CHANCE;
    if(ep.thief) {
        ++ep.m[M_thief_success];
        u64 hp=ep.health(g);
        for(int i=0;i<6;i++) {
            int k=lane(enemy_id[g],i),h=lane(hp,i);
            if(!h || unit_number[k]==3003 || unit_number[k]==3004) continue;
            int damage=min(h-1,h*THIEF_PERCENT/100);
            hp=put(hp,i,h-damage,10);
            ep.m[M_thief_harm]+=damage;
        }
        ep.set_health(g,hp);
    }
    EVENT(66,g,ep.thief,ep.health(g));
    return true;
}

// The thief and offensive casts use the very same forecast. A failed
// thief is executed. A survivor gets two fresh attempts at dawn.
template<bool learn>
D int wild_intercept(Party &p,Agent &agent,Random &r,Episode &ep,int &g,int &mp) {
    #pragma unroll 1
    while(!ep.capped() && !ep.lost) {
        int enemy=wild_attacker(ep);
        if(enemy<0) return 0;
        bool poison=wild_can_poison(p,ep,enemy);
        bool spell=ep.learned&~ep.once&(BOOK_DAMAGE|BOOK_DEBUFF|BOOK_SUMMON)&funds(ep,cast_funds);
        if(!poison && !spell) return 0;
        int ctx=wild_free_thief(ep)+2*(p.gold>400)+4*(p.gold>=800)+8*(enemy==ALLEMON)
            +16*(ep.pos==HOME)+32*(ep.defenders[N_TOWNS].load>=4)
            +64*(ep.health(enemy)!=enemy_health[enemy])+128*(ep.attempts!=0);
#ifdef WILD_DEFENSE
        int a=fort_choice<learn>(agent,r,ep,p,5120+poison+2*spell+4*ctx,-1,N_TOWNS,enemy,0);
#else // WILD_DEFENSE
        int a=choice<learn>(agent,r,ep,5120+poison+2*spell+4*ctx,-1);
#endif // WILD_DEFENSE
        if(!a) return 0;
        if(a==1) {
            if(!wild_poison(p,ep,r,enemy)) {++ep.m[M_illegal_service];return 0;}
        } else {
            int before=ep.m[M_spell_casts];
            int cast=magic_window<learn>(p,agent,r,ep,ATTACKER_MAGIC,enemy,mp);
            ep.m[M_attacker_casts]+=ep.m[M_spell_casts]-before;
            if(cast>0) {g=enemy;return cast;}
            if(cast<0) {
                ++ep.m[M_attacker_kills];
                wild_victory(enemy,p,ep,r,mp,true);
                ep.clear=wild_goal(ep);
                if(ep.clear) return 0;
            } else if(before==ep.m[M_spell_casts]) return 0;
        }
    }
    return 0;
}

D int wild_trade_mask(const Party &p,const Episode &ep,int shop,int offset) {
    int mask=0;
    if(shop<2) {
        for(int j=0;j<4;j++) {
            int i=4*shop+j;
            if(((ep.goods>>(4*i))&15) && p.gold>=purchase_price(p,salt_price[i])) mask|=bit(j);
        }
        if(!(ep.purchases&bit(shop)) && p.gold>=purchase_price(p,wild_orb_price[shop])) mask|=16;
    } else if(shop<4) {
        int start=wild_shelves[shop-2]+offset, end=wild_shelves[shop-1];
        for(int j=0;j<8 && start+j<end;j++)
            if(!(ep.learned&bit(wild_spell[start+j])) && p.gold>=wild_price[start+j]) mask|=bit(j);
    } else if(shop==4) {
        for(int j=0;j<3;j++) {
            int k=wild_merc[j];
            if(!(ep.mercs&bit(j)) && p.gold>=purchase_price(p,wild_merc_price[j]) && unit_size[k]<=p.vacant() &&
               recruit_squares(p,k)) mask|=bit(j);
        }
    }
    return mask;
}
D bool wild_buy(Party &p,Episode &ep,int shop,int a,int &mp) {
    int offset=a>=8?8:0;
    if(unsigned(shop)>=5 || unsigned(a)>=16 || (offset && shop!=2) ||
       !(wild_trade_mask(p,ep,shop,offset)&bit(a-offset))) return false;
    int cost=0;
    if(shop<2) {
        if(a<4) {
            int i=4*shop+a;
            ep.goods-=1u<<(4*i);
            cost=purchase_price(p,salt_price[i]);
            p.receive(salt_goods[i]);
            ++ep.m[M_purchases];
        } else {
            cost=purchase_price(p,wild_orb_price[shop]);
            ep.purchases|=bit(shop);
            receive_items(p,ep,salt_source[N_BAGS+SALT_RUINS+N_TOWNS+shop],mp);
            ++ep.m[M_orb_purchases];
        }
    } else if(shop<4) {
        int i=wild_shelves[shop-2]+a;
        int spell=wild_spell[i];
        cost=wild_price[i];
        ep.learned|=bit(spell);
        ++ep.m[M_event_learned_0+spell];
        ++ep.m[M_tower_buys];
    } else {
        int k=wild_merc[a],slot=first(recruit_squares(p,k));
        cost=purchase_price(p,wild_merc_price[a]);
        ep.mercs|=bit(a);
        p.place(slot,k,unit_hp[k]);
        p.load+=unit_size[k];
        ep.peak_load=max(ep.peak_load,p.load);
        ++ep.m[M_merc_hires];
    }
    p.gold-=cost;
    ep.m[M_spent]+=cost;
    ep.m[M_shop_cost]+=cost;
    EVENT(58,shop,a,cost);
    return true;
}
template<bool learn>
D void wild_trade(Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    int shop=salt_shop[ep.pos]-1;
    if(shop<0 || shop>4) return;
    if(shop<2) {
        ++ep.m[M_merchant_visits];
        autosell(p,ep);
    } else if(shop<4) ++ep.m[M_tower_visits];
    if(!p.alive()) return;
    #pragma unroll 1
    while(!ep.capped()) {
        int mask=wild_trade_mask(p,ep,shop,0),offset=0;
        if(shop==2) {
            int extra=wild_trade_mask(p,ep,shop,8);
            if(extra) {
                int page=mask?choice<learn>(agent,r,ep,LANDMARK_ID+6144+3+256*5,-1):2;
                if(page<1 || ep.capped()) return;
                if(page==2) {offset=8;mask=extra;}
            }
        }
        if(!mask) return;
        int row=LANDMARK_ID+6144+mask+256*(offset?6:shop);
        int a=choice<learn>(agent,r,ep,row,-1)-1;
        if(a<0) return;
        if(!wild_buy(p,ep,shop,a+offset,mp)) {++ep.m[M_illegal_service];return;}
    }
}
