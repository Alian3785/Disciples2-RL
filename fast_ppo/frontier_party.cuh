// The index of a champion is the level of the Duke. Other indices refer
// to the numbered forms in frontier_map.KEYS. Empty slots have id and hp 0.
D int bit(int x){return 1<<x;}
D u64 flag64(int x){return 1ull<<x;}
D int first(int mask){return __ffs(mask)-1;}
D int byte(u64 x,int i){return (x>>(i*8))&255;}
D int lane(u64 x,int i){return (x>>(i*10))&1023;}
D u64 put(u64 x,int i,int value,int width) {
    u64 mask=(1ull<<width)-1;
    return (x & ~(mask<<(width*i))) | (u64(value)<<(width*i));
}
D bool duke(int k){return k>0 && k<=7;}
D int col(int slot){return slot<3?slot:slot-3;}
D int leader_capacity(int level){return 3+int(level>=3)+int(level>=6);}

struct Party {
    u64 units=8ull | (1ull<<8) | (8ull<<16) | (12ull<<32);
    u64 hp=120ull | (150ull<<10) | (120ull<<20) | (45ull<<40);
    u64 front_xp=0,back_xp=0;
    int leader=1, load=3, gold=400, bags=(1<<N_BAGS)-1, stock=START_STOCK;
    u32 inv=START_INVENTORY, elixirs=0;  // 4 inventory bits per kind, 4 buff flags per fighter
    int melee=0,caster=0,spire=0,pit=0,shrine=0;
    int swaps=0,used=0;

    D int id(int i) const {return byte(units,i);}
    D int life(int i) const {return lane(hp,i);}
    D int level() const {return id(leader);}
    D int capacity() const {return leader_capacity(level());}
    D int vacant() const {return capacity()-load;}
    D bool alive() const {return life(leader)>0;}
    D bool claw() const {return !(bags&4) && alive();}
    D int price_mp() const {return alive()?2:4;}
    D int moves() const {return alive()?20+(level()-1)+4*(level()>=2):20;}
    D int exp(int i) const {return ((i<3?front_xp:back_xp)>>(16*col(i)))&65535;}
    D void set_xp(int i,int amount) {
        if(i<3) front_xp=put(front_xp,i,amount,16);
        else back_xp=put(back_xp,i-3,amount,16);
    }
    D int buffs(int i) const {return (elixirs>>(4*i))&15;}
    D int veterans() const {
        int count=0;
        #pragma unroll
        for(int i=0;i<6;i++) count+=(life(i) && unit_level[id(i)]>=VETERAN_LEVEL);
        return count;
    }
    D int occupied() const {
        int mask=0;
        #pragma unroll
        for(int i=0;i<6;i++) if(id(i)) mask|=1<<i;
        return mask;
    }
    D int live() const {
        int mask=0;
        #pragma unroll
        for(int i=0;i<6;i++) if(life(i)) mask|=1<<i;
        return mask;
    }
    D int large() const {
        int mask=0;
        #pragma unroll
        for(int i=0;i<3;i++) if(unit_size[id(i)]==2) mask|=1<<i;
        return mask;
    }
    D void place(int slot,int k,int health,int experience=0,int effects=0) {
        elixirs=put(elixirs,slot,effects,4);
        units=put(units,slot,k,8);
        hp=put(hp,slot,health,10);
        set_xp(slot,experience);
        if(duke(k)) leader=slot;
    }
    D void exchange(int a,int b) {
        int id_a=id(a), hp_a=life(a), xp_a=exp(a);
        int buffs_a=buffs(a);
        place(a,id(b),life(b),exp(b),buffs(b));
        place(b,id_a,hp_a,xp_a,buffs_a);
    }
    D int wounded() const {
        int severity=0;
        #pragma unroll
        for(int i=0;i<6;i++) {
            int k=id(i), h=life(i);
            int cap=unit_hp[k];
            if(h && 100*h<cap*(i<3?REST_HP:CAST_HP))
                severity=max(severity,1+int(4*h<3*cap)+int(5*h<2*cap));
        }
        return severity;
    }
    D void recover(int settlement_bonus) {
        swaps=used=0;
        elixirs=0;
        #pragma unroll
        for(int i=0;i<6;i++) {
            int h=life(i), k=id(i), cap=unit_hp[k];
            int pct=unit_regen[k]+15+settlement_bonus;
            if(h) hp=put(hp,i,min(cap,h+cap*pct/100),10);
        }
    }
};

struct Episode : BasicCounters {
    int m[COUNTER_N]={};
    // All 64 bits are used. Shifting 1ull by 64 would be undefined.
    u64 remaining=~0ull>>(64-CAMPS);
    int pos=HOME;
    D bool capped() const {return moves+tactics>=TRAJECTORY;}
    D int city() const {return pos==city_gate[0]?0:(pos==city_gate[1]?1:-1);}
    D bool owned(int i) const {return i>=0 && i<2 && !(remaining&flag64(CITY_FIRST+i));}
    D bool settlement() const {return pos==HOME || owned(city());}
    D bool near_empire() const {
        return danger_at[pos]==MIZRAEL && (remaining&flag64(MIZRAEL));
    }
    D bool near_boss() const {
        int g=danger_at[pos];
        return g<CAMPS && (remaining&flag64(g));
    }
    D int rest_bonus() const {
        int i=city();
        return pos==HOME?35:(owned(i)?city_bonus[i]:0);
    }
#ifdef RECORD_FRONTIER
    u64 *trace=nullptr;
    int written=0;
    D void record(const Party &p,int event,int a=0,int b=0,u64 foes=0) {
        if(!trace || written>=16384) return;
        u64 *x=trace+11*written++;
        x[0]=event | (u64(nights+1)<<8) | (u64(pos)<<20) | (u64(moves+tactics)<<32);
        x[1]=p.units;
        x[2]=p.hp;
        x[3]=p.front_xp;
        x[4]=p.back_xp;
        x[5]=u32(a)|(u64(u32(b))<<32);
        x[6]=foes;
        x[7]=remaining;
        x[8]=p.inv|(u64(p.gold)<<32)|(u64(p.bags)<<48);
        x[9]=p.elixirs|(u64(p.stock)<<32);
        x[10]=m[M_guard0]|(m[M_guard1]<<1);
    }
#endif
};
#ifdef RECORD_FRONTIER
#define EVENT(...) ep.record(p,__VA_ARGS__)
#else
#define EVENT(...) ((void)0)
#endif

template<bool learn>
D int choice(Agent &agent,Random &r,Episode &ep,int s,int cost,bool battle=false) {
    int a=agent.act(s,0,r);
    if(learn) agent.append(s,a,cost);
    if(battle) ++ep.tactics;
    else ++ep.moves;
    return a;
}

D int promotion(const Party &p,int k) {
    if(duke(k)) return k<7 ? k+1:0;
    if(k>=8 && k<11) return p.melee>k-8?k+1:0;
    if(k>=12 && k<=21) {
        int next=(branch[p.caster]>>(4*unit_level[k]))&15;
        return next?next+12:0;
    }
    if(k==22 || k==23) return p.spire>k-22?k+1:0;
    if(k>=25 && k<28) return p.pit>k-25?k+1:0;
    return 0;
}

D void grant_xp(Party &p,Episode &ep,int i,int share,bool escaped) {
    int k=p.id(i);
    if(!p.life(i)) return;
    int threshold=unit_threshold[k], earned=max(1,share);
    ep.m[M_xp]+=earned;
    int xp=p.exp(i)+earned;
    int next=promotion(p,k);
    if(xp>=threshold && next && !escaped) {
        p.place(i,next,unit_hp[next],0,p.buffs(i));
        ++ep.m[M_upgrades];
        EVENT(8,i,next);
    } else p.set_xp(i,min(xp,threshold-1));
}

D int building_mask(const Party &p) {
    int a=advance_c[2*p.caster], b=advance_c[2*p.caster+1];
    return (p.melee<3 && p.gold>=m_cost[p.melee+1]) |
           ((a && p.gold>=c_cost[a])<<1) | ((b && p.gold>=c_cost[b])<<2) |
           ((p.melee>0 && !p.shrine && p.gold>=750)<<3) |
           ((p.spire<2 && p.gold>=g_cost[p.spire+1])<<4) |
           ((p.pit<3 && p.gold>=d_cost[p.pit+1])<<5);
}

template<bool learn>
D void construct(Party &p,Agent &agent,Random &r,Episode &ep) {
    int legal_build=building_mask(p);
    if(!legal_build) return;
    int s=BUILD_ID+legal_build+64*(p.melee+4*p.caster);
    int a=choice<learn>(agent,r,ep,s,-1);
    if(a==0) return;
    int cost,stage;
    if(a==1) {stage=++p.melee;cost=m_cost[stage];}
    else if(a<=3) {
        stage=p.caster=advance_c[2*p.caster+a-2];
        cost=c_cost[stage];
    } else if(a==4) {stage=p.shrine=1;cost=750;}
    else if(a==5) {stage=++p.spire;cost=g_cost[stage];}
    else {stage=++p.pit;cost=d_cost[stage];}
    p.gold-=cost;
    ep.m[M_spent]+=cost;
    // One-time credit only when the new facility serves a current
    // troop line. Repeated passes and structures for absent units earn none.
    bool applicable=false;
    #pragma unroll
    for(int i=0;i<6;i++) {
        int k=p.id(i);
        applicable|=(a==1 && k>=8 && k<=10) || ((a==2 || a==3) && k>=12 && k<=20)
                    || (a==5 && (k==22 || k==23)) || (a==6 && k>=25 && k<28);
    }
    if(learn && applicable) agent.reward(48);
    ++ep.m[M_houses];
    EVENT(1,a,stage);
}

// Pair identity is independent of the order of the two clicks. An anchored
// giant's rear half is a valid handle for a column swap, never a new unit.
D int pair_bit(int i,int j) {
    int a=min(i,j),b=max(i,j);
    return 1<<(a+(b*(b-1))/2);
}
D bool swap_legal(const Party &p,int i,int j,int large,int occupied) {
    if(i==j || p.swaps>=3 || (p.used&pair_bit(i,j))) return false;
    int a=col(i), b=col(j);
    if(large&(bit(a)|bit(b))) return a!=b;
    return (occupied&(bit(i)|bit(j)))!=0;
}
D int swap_dests(const Party &p,int i,int large,int occ) {
    int valid=0;
    #pragma unroll
    for(int j=0;j<6;j++) if(swap_legal(p,i,j,large,occ)) valid|=bit(j);
    return valid;
}
D bool swap_pair(Party &p,const Episode &ep,int i,int j) {
    if(ep.city()>=0 || unsigned(i)>=6 || unsigned(j)>=6) return false;
    int large=p.large();
    if(!swap_legal(p,i,j,large,p.occupied())) return false;
    int a=col(i), b=col(j);
    if(large&(bit(a)|bit(b))) {
        p.exchange(a,b);
        p.exchange(a+3,b+3);
    } else p.exchange(i,j);
    p.used|=pair_bit(i,j);
    ++p.swaps;
    return true;
}

D int recruit_squares(const Party &p,int k) {
    int free=63 & ~(p.occupied()|(p.large()<<3));
    if(unit_size[k]==2) return free & (free>>3) & 7;
    return free & (unit_role[k]==0?7:56);
}
D int hire_mask(const Party &p,const Episode &ep) {
    if(!ep.settlement() || p.vacant()<1) return 0;
    int mask=0;
    #pragma unroll
    for(int j=0;j<5;j++) {
        int k=offer[j];
        if(price[j]<=p.gold && unit_size[k]<=p.vacant() &&
           (j!=3 || p.shrine) && recruit_squares(p,k)) mask|=bit(j);
    }
    return mask;
}
D bool enlist(Party &p,Episode &ep,int j) {
    if(unsigned(j)>=5 || !(hire_mask(p,ep)&bit(j))) return false;
    int k=offer[j], dest=first(recruit_squares(p,k));
    p.place(dest,k,unit_hp[k]);
    p.gold-=price[j];
    p.load+=unit_size[k];
    ep.m[M_spent]+=price[j];
    ep.m[M_hire_cost]+=price[j];
    ++ep.m[M_hires];
    ep.m[M_city_hires]+=ep.city()>=0;
    ++ep.m[M_hire_0+j];
    ep.m[M_big_hires]+=unit_size[k]==2;
    EVENT(4,j,dest);
    return true;
}

// 1..4 potions, 5 paid healing, 6 paid resurrection. This entry point
// belongs exclusively to the world phase; combat has no inventory action.
D int potion_count(const Party &p,int a) {return (p.inv>>(4*(a-1)))&15;}
D bool treat(Party &p,Episode &ep,int a,int slot) {
    if(unsigned(slot)>=6 || a<1 || a>6) return false;
    int k=p.id(slot),h=p.life(slot);
    bool revive=a==4 || a==6;
    if(!k || revive!=(h==0) || h>=unit_hp[k]) return false;
    int amount=0;
    if(a>=5) {
        if(!ep.settlement()) return false;
        int cost;
        if(revive) {cost=unit_revive[k];amount=1;}
        else {
            amount=min(unit_hp[k]-h,p.gold/unit_heal[k]);
            cost=amount*unit_heal[k];
        }
        if(cost>p.gold || amount<=0) return false;
        p.gold-=cost;
        ep.m[M_spent]+=cost;
        ep.m[M_temple_cost]+=cost;
        ++ep.m[revive?M_temple_revive:M_temple_heal];
        if(!revive) ep.m[M_temple_healed]+=amount;
        if(ep.city()>=0) ++ep.m[revive?M_city_revives:M_city_heals];
    } else {
        if(!potion_count(p,a)) return false;
        p.inv-=1<<(4*(a-1));
        amount=revive?1:min(unit_hp[k]-h,50<<(a-1));
        ++ep.m[M_potion_50+a-1];
        if(!revive) ep.m[M_potion_healed]+=amount;
    }
    p.hp=put(p.hp,slot,h+amount,10);
    EVENT(3,a,slot);
    return true;
}

D int collect_bags(Party &p,Episode &ep) {
    int got=pickups[ep.pos]&p.bags;
    if(got) {
        p.bags^=got;
        #pragma unroll
        for(int i=0;i<N_BAGS;i++) if(got&bit(i)) {
            p.inv+=bag_items[i];
            ++ep.m[M_bag0+i];
        }
        EVENT(6,got);
    }
    return got;
}

// Trade is a world action. Price and stock are checked again on execution.
// Neither changing location nor resting can reset the stock of this episode.
D int stock_left(const Party &p,int j) {return (p.stock>>(4*j))&15;}
D int buy_mask(const Party &p,const Episode &ep) {
    if(!shop_access[ep.pos] || !p.alive()) return 0;
    int mask=0;
    #pragma unroll
    for(int j=0;j<3;j++)
        if(stock_left(p,j) && p.gold>=shop_price[j]) mask|=bit(j);
    return mask;
}
D int shop_state(const Party &p) {
    int bracket=(p.gold>=shop_price[0])+(p.gold>=shop_price[1])+(p.gold>=shop_price[2]);
    return SHOP_ID+stock_left(p,0)+11*(stock_left(p,1)+4*(stock_left(p,2)+2*bracket));
}
D bool buy(Party &p,Episode &ep,int j) {
    if(unsigned(j)>=3 || !(buy_mask(p,ep)&bit(j))) return false;
    int item=shop_item[j],price_here=shop_price[j];
    p.stock-=bit(4*j);
    p.gold-=price_here;
    p.inv+=1u<<(4*item);
    ep.m[M_spent]+=price_here;
    ep.m[M_shop_cost]+=price_here;
    ++ep.m[M_purchases];
    ++ep.m[M_buy_healing+j];
    EVENT(18,j,price_here);
    return true;
}

// A lesson can prepare a promotion even before a building is finished.
// The last XP point always comes from a battle. The arena ends each line
// at its final form, and the Duke at level seven.
D bool has_next_form(int k) {
    return (duke(k) && k<7) || (k>=8 && k<11) || (k>=12 && k<=15)
           || k==17 || k==18 || k==22 || k==23 || (k>=25 && k<28);
}
D int lesson_amount(const Party &p,int i) {
    if(unsigned(i)>=6 || !p.life(i)) return 0;
    int k=p.id(i);
    if(!has_next_form(k) || training_price[k]<=0) return 0;
    return min(max(0,unit_threshold[k]-1-p.exp(i)),p.gold/training_price[k]);
}
D int lesson_menu(const Party &p,const Episode &ep) {
    if(!trainer_access[ep.pos] || !p.alive()) return 0;
    int code=0;
    #pragma unroll
    for(int i=5;i>=0;i--)
        code=5*code+(lesson_amount(p,i)>0?training_price[p.id(i)]-3:0);
    return code;
}
D bool lesson(Party &p,Episode &ep,int i) {
    if(!trainer_access[ep.pos] || !p.alive()) return false;
    int amount=lesson_amount(p,i);
    if(!amount) return false;
    int cost=amount*training_price[p.id(i)];
    p.gold-=cost;
    p.set_xp(i,p.exp(i)+amount);
    ep.m[M_spent]+=cost;
    ep.m[M_training_cost]+=cost;
    ep.m[M_training_xp]+=amount;
    ++ep.m[M_lessons];
    ep.m[M_hero_lessons]+=i==p.leader;
    EVENT(23,i,amount);
    return true;
}

// Four enhancement bits per slot: armor, accuracy, damage, initiative.
// A repeated dose of a given kind is illegal until the next rest.
D int buff_targets(const Party &p,int kind) {
    if(unsigned(kind)>=4 || !potion_count(p,kind+5)) return 0;
    int mask=0;
    #pragma unroll
    for(int i=0;i<6;i++) if(p.life(i) && !(p.buffs(i)&bit(kind))) mask|=bit(i);
    return mask;
}
D bool drink(Party &p,Episode &ep,int kind,int slot) {
    if(unsigned(slot)>=6 || !(buff_targets(p,kind)&bit(slot))) return false;
    p.inv-=1u<<(4*(4+kind));
    p.elixirs|=bit(4*slot+kind);
    ++ep.m[M_use_invulnerability+kind];
    EVENT(19,kind,slot);
    return true;
}

struct Services {
    int wounded=0,dead=0,paid=0,raise=0,hires=0,mask=0,flags=0,trade=0,tonics=0,lessons=0;
    int worst=-1,misplaced=-1;
    D void read(const Party &p,const Episode &ep) {
        bool access=ep.settlement();
        int worst_fraction=1000;
        #pragma unroll
        for(int i=0;i<6;i++) {
            int k=p.id(i),h=p.life(i);
            if(!k) continue;
            if(h && ((unit_role[k]==0 && i>=3) || (unit_role[k]!=0 && i<3 && unit_size[k]==1)))
                misplaced=i;
            if(!h) {
                dead|=bit(i);
                if(access && p.gold>=unit_revive[k]) raise|=bit(i);
            } else if(h<unit_hp[k]) {
                wounded|=bit(i);
                if(access && p.gold>=unit_heal[k]) paid|=bit(i);
                int fraction=h*100/unit_hp[k];
                if(fraction<worst_fraction) {worst_fraction=fraction;worst=i;}
            }
        }
        hires=hire_mask(p,ep);
        trade=buy_mask(p,ep);
        lessons=lesson_menu(p,ep);
        #pragma unroll
        for(int j=0;j<4;j++) if(buff_targets(p,j)) tonics|=bit(j);
        mask=1 | ((wounded && potion_count(p,1))<<1) | ((wounded && potion_count(p,2))<<2)
              | ((wounded && potion_count(p,3))<<3) | ((dead && potion_count(p,4))<<4)
              | ((paid || raise)<<5) | ((tonics!=0)<<6) | ((hires || trade || lessons)<<7)
              | ((ep.city()<0 && p.swaps<3)<<8);
        int place=access?1:(shop_access[ep.pos]?2:(trainer_access[ep.pos]?3:(ep.near_empire()?5:(ep.near_boss()?4:0))));
        flags=(worst_fraction<45)+(worst_fraction<75)+3*(!p.alive())+6*place;
    }
};

template<bool learn>
D int slot_choice(Agent &agent,Random &r,Episode &ep,int targets,int hint,int phase) {
    if(!(targets&(targets-1))) return first(targets);
    int s=SLOT_ID+targets+64*((hint+1)+7*phase);
    return choice<learn>(agent,r,ep,s,-1);
}

template<bool learn>
D void manage(Party &p,Agent &agent,Random &r,Episode &ep) {
    // Every non-pass spends a finite item, gold, vacancy or swap.
    #pragma unroll 1
    while(!ep.capped()) {
        Services menu;
        menu.read(p,ep);
        if(menu.mask==1) return;
        int s=FIELD_ID+(menu.mask>>1)+256*menu.flags;
        int a=choice<learn>(agent,r,ep,s,-1);
        ++ep.m[M_field_orders];
        if(!a || ep.capped()) return;
        if(a==8) {
            int occ=p.occupied(),large=p.large(),src=0;
            #pragma unroll 1
            for(int i=0;i<6;i++) if(swap_dests(p,i,large,occ)) src|=bit(i);
            int i=slot_choice<learn>(agent,r,ep,src,menu.misplaced,2);
            if(ep.capped()) return;
            int dests=swap_dests(p,i,large,occ);
            int j=slot_choice<learn>(agent,r,ep,dests,i,3);
            if(swap_pair(p,ep,i,j)) {
                ++ep.m[M_swaps];
                EVENT(5,i,j);
            }
        } else if(a==7 && menu.lessons) {
            int slot=choice<learn>(agent,r,ep,TRAINER_ID+menu.lessons,-1);
            lesson(p,ep,slot);
        } else if(a==7 && menu.trade) {
            int j=choice<learn>(agent,r,ep,shop_state(p),-1);
            buy(p,ep,j);
        } else if(a==7) {
            int j=(menu.hires&(menu.hires-1))?choice<learn>(agent,r,ep,HIRE_ID+menu.hires,-1):first(menu.hires);
            if(enlist(p,ep,j) && learn) agent.reward(768);
        } else if(a==6) {
            int flags=(p.veterans()>=5)+2*int(p.level()>=4)+4*int(p.claw())+8*int(ep.near_empire());
            int kind=(menu.tonics&(menu.tonics-1))?
                choice<learn>(agent,r,ep,TONIC_ID+menu.tonics+16*flags,-1):first(menu.tonics);
            if(ep.capped()) return;
            int targets=buff_targets(p,kind);
            int hint=(targets&bit(p.leader))?p.leader:first(targets);
            int phase=(!kind && ep.near_empire())?8:4+kind;
            int slot=slot_choice<learn>(agent,r,ep,targets,hint,phase);
            drink(p,ep,kind,slot);
        } else {
            if(a==5) {
                int options=(menu.paid!=0)+2*(menu.raise!=0);
                a+=(options==3)?choice<learn>(agent,r,ep,HIRE_ID+32+options,-1):first(options);
                if(ep.capped()) return;
            }
            bool revive=a==4 || a==6;
            int targets=a==6?menu.raise:(a==5?menu.paid:(revive?menu.dead:menu.wounded));
            int hint=revive?(p.alive()?-1:p.leader):menu.worst;
            int slot=slot_choice<learn>(agent,r,ep,targets,hint,int(revive));
            treat(p,ep,a,slot);
        }
    }
}
