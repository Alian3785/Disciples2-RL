// Capital services use the party's gold. The reserve never has a second
// construction tree, a second inventory or a second set of leader skills.
D bool salt_transfer(Party &p,Episode &ep,int i,bool take) {
    if(ep.pos!=HOME || unsigned(i)>=6) return false;
    Party &from=take?ep.reserve:p;
    Party &to=take?p:ep.reserve;
    if(take && (i==SALT_SLOT || from.id(i)==SALT_GUARD)) return false;
#ifdef BROKEN_SEAL
    if(!p.alive() || !from.life(i) || ep.defending) return false;
#endif
    int dest=salt_transfer_slot(from,to,i,take);
    if(dest<0) return false;
    int k=from.id(i),effects=from.buffs(i)&P_PERMANENT;
    to.place(dest,k,min(from.life(i),to.maximum_for(k,effects)),from.exp(i),effects);
    from.place(i,0,0);
    to.load+=unit_size[k];
    from.load-=unit_size[k];
    ep.peak_load=max(ep.peak_load,p.load);
    ++ep.m[M_reserve_transfers];
    EVENT(56,take,i,dest);
    return true;
}
D int salt_reserve_recruits(const Party &p,const Episode &ep) {
    int hires=0;
    for(int j=0;j<5;j++) {
        if(p.gold>=price[j] && (j!=3 || p.shrine) && recruit_squares(ep.reserve,offer[j]))
            hires|=bit(j);
    }
    return hires;
}
D bool salt_enlist(Party &p,Episode &ep,int j) {
    if(unsigned(j)>=5 || !(salt_reserve_recruits(p,ep)&bit(j))) return false;
    int k=offer[j], dest=first(recruit_squares(ep.reserve,k));
    ep.reserve.place(dest,k,unit_hp[k]);
    ep.reserve.load+=unit_size[k];
    p.gold-=price[j];
    ep.m[M_spent]+=price[j];
    ++ep.m[M_reserve_hires];
    EVENT(53,j,dest);
    return true;
}
D bool salt_restore(Party &p,Episode &ep,int i) {
    if(!ep.temple || unsigned(i)>=6) return false;
    Party &def=ep.reserve;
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
    EVENT(54,i,restored);
    return true;
}
D int salt_swap_targets(const Party &def,int i) {
    int mask=0,large=def.large(),occupied=def.occupied();
    if(i==SALT_SLOT || !def.id(i)) return 0;
    for(int j=0;j<6;j++) {
        if(j==SALT_SLOT || !swap_legal(def,i,j,large,occupied)) continue;
        // A whole-column exchange must not dislodge the capital guardian.
        if((large&(bit(col(i))|bit(col(j)))) && (col(i)==col(SALT_SLOT) || col(j)==col(SALT_SLOT))) continue;
        mask|=bit(j);
    }
    return mask;
}
template<bool learn>
D void salt_services(Party &p,Agent &agent,Random &r,Episode &ep) {
    Party &def=ep.reserve;
#ifdef BROKEN_SEAL
    if(ep.pos!=HOME && !ep.pending_fort && def.live()==def.occupied()) return;
#else
    if(ep.pos!=HOME && ep.m[M_siege_kills]==__popc(SALT_SIEGE) && def.live()==def.occupied()) return;
#endif
    bool exchanged=false;
    #pragma unroll 1
    while(!ep.capped()) {
        int hires=salt_reserve_recruits(p,ep),treats=0,store=0,take=0,shift=0;
        #pragma unroll 1
        for(int i=0;i<6;i++) {
            int k=def.id(i);
            if(ep.temple && k && def.life(i)<def.maximum(i) &&
               p.gold>=(def.life(i)?unit_heal[k]:unit_revive[k])) treats|=bit(i);
            if(ep.pos==HOME && !exchanged) {
#ifdef BROKEN_SEAL
                if(p.alive() && !ep.defending) {
                    if(p.life(i) && salt_transfer_slot(p,def,i,false)>=0) store|=bit(i);
                    if(i!=SALT_SLOT && def.life(i) && salt_transfer_slot(def,p,i,true)>=0) take|=bit(i);
                }
#else
                if(salt_transfer_slot(p,def,i,false)>=0) store|=bit(i);
                if(i!=SALT_SLOT && salt_transfer_slot(def,p,i,true)>=0) take|=bit(i);
#endif
            }
            if(def.load && salt_swap_targets(def,i)) shift|=bit(i);
        }
        int options=bool(hires)+2*bool(treats)+4*bool(store)+8*bool(take)+16*bool(shift);
        if(!options) return;
#ifdef CUDA_PROFILE
        int code=agent.step->garrison(r,hires,treats,store,take,shift);
        ++ep.moves;
        if(!code || ep.capped()) return;
        int kind=code>>6,i=(code>>3)&7;
        if(kind==5) {
            int j=code&7;
#else // CUDA_PROFILE
#ifdef BROKEN_SEAL
        int context=bool(def.load)+2*(ep.pos==HOME)+4*(p.vacant()>0);
#else
        int context=bool(def.load)+2*(ep.pos==HOME)+4*(ep.m[M_siege_kills]<__popc(SALT_SIEGE));
#endif
        int kind=choice<learn>(agent,r,ep,LANDMARK_ID+2048+options+256*context,-1);
        if(!kind || ep.capped()) return;
        int mask=kind==1?hires:kind==2?treats:kind==3?store:kind==4?take:shift;
        int row=LANDMARK_ID+4096+mask+64*(kind+8*int(def.load!=0)+16*(p.gold>=500));
        int i=choice<learn>(agent,r,ep,row,-1)-1;
        if(i<0) return;
        if(kind==5) {
            if(ep.capped()) return;
            int dests=salt_swap_targets(def,i);
            int j=choice<learn>(agent,r,ep,LANDMARK_ID+4096+dests+64*(16+i),-1)-1;
            if(j<0) return;
#endif // CUDA_PROFILE
            if(def.large()&(bit(col(i))|bit(col(j)))) {
                def.exchange(col(i),col(j));
                def.exchange(3+col(i),3+col(j));
            } else def.exchange(i,j);
            def.used|=pair_bit(i,j);
            ++def.swaps;
            EVENT(57,i,j);
        } else {
            bool ok=kind==1?salt_enlist(p,ep,i):kind==2?salt_restore(p,ep,i):salt_transfer(p,ep,i,kind==4);
            if(!ok) {++ep.m[M_illegal_service];return;}
            exchanged|=kind>=3;
        }
    }
}

#ifndef BROKEN_SEAL
template<bool learn>
D void salt_trade(Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    int shop=salt_shop[ep.pos]-1;
    if(shop<0 || !p.alive()) return;
    if(shop<3) {
        ++ep.m[M_merchant_visits];
        autosell(p,ep);
    } else ++ep.m[M_tower_visits];
    #pragma unroll 1
    while(!ep.capped()) {
        int mask=0;
        if(shop<2) {
            for(int j=0;j<4;j++) {
                int i=4*shop+j;
                if(((ep.goods>>(4*i))&15) && p.count(salt_goods[i])<15 && p.gold>=salt_price[i]) mask|=bit(j);
            }
        } else if(shop==2) mask=!ep.bought_talisman && p.gold>=SALT_TALISMAN_COST;
        else {
            for(int j=0;j<3;j++)
                if(!(ep.learned&bit(yolan_id[j])) && p.gold>=yolan_price[j]) mask|=bit(j);
        }
        if(!mask) break;
        int row=LANDMARK_ID+6144+mask+256*(shop+4*int(bool(p.wounded())));
#ifdef CUDA_PROFILE
        int a=agent.step->draw(4*shop,r,MARKET,1+2*mask)-1;
        ++ep.moves;
#else // CUDA_PROFILE
        int a=choice<learn>(agent,r,ep,row,-1)-1;
#endif // CUDA_PROFILE
        if(a<0) break;
        int cost;
        if(shop<2) {
            int i=4*shop+a;
            ep.goods-=1u<<(4*i);
            cost=salt_price[i];
            p.receive(salt_goods[i]);
            ++ep.m[M_purchases];
        } else if(shop==2) {
            cost=SALT_TALISMAN_COST;
            ep.bought_talisman=true;
            receive_items(p,ep,SALT_TALISMAN,mp);
            ++ep.m[M_talisman_bought];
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
#endif
