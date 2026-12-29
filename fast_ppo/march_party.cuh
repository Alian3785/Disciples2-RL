// All six actual slots survive formation changes, including numeric ranks.
D int bit(int x){return 1<<x;}
D u64 flag64(int x){return 1ull<<x;}
D int first(int mask){return __ffs(mask)-1;}
D int byte(u64 x,int i){return (x>>(i*8))&255;}
D int lane(u64 x,int i){return (x>>(i*10))&1023;}
D u64 put(u64 x,int i,int value,int width) {
    u64 mask=(1ull<<width)-1;
    return (x & ~(mask<<(width*i))) | (u64(value)<<(width*i));
}
// Six 16-bit cells. At high levels both HP and unit rank IDs exceed 1023.
struct Six {
    u64 lo=0,hi=0;
    D int get(int i) const {return ((i<3?lo:hi)>>(16*(i<3?i:i-3)))&65535;}
    D void set(int i,int v) {if(i<3) lo=put(lo,i,v,16); else hi=put(hi,i-3,v,16);}
    D bool any() const {return lo||hi;}
};
D int byte(Six x,int i){return x.get(i);}
D Six put(Six x,int i,int value,int){x.set(i,value);return x;}
D bool leader_unit(int k){return unit_base[k]==army[0];}
D int faction(){return army[5];}
D int col(int slot){return slot<3?slot:slot-3;}
D int leader_capacity(int level){return army[3]+int(level>=3)+int(level>=6);}

struct Party {
    Six units{u64(army[0])<<16,0},hp{u64(army[1])<<16,0};
    u64 front_xp=0,back_xp=0;
    int leader=1, load=0, gold=400, bags=(1<<N_BAGS)-1, stock=START_STOCK;
    u64 inv=START_INVENTORY, elixirs=0;  // 4 bits per bottle count, 8 flags per fighter
    int hands=0, equipped_today=0;
    int melee=0,caster=0,spire=0,pit=0,shrine=0,built=0,lines=0;
    int swaps=0,used=0;
    D int hand(int i) const {return (hands>>(4*i))&15;}
    D int id(int i) const {return units.get(i);}
    D int life(int i) const {return hp.get(i);}
    D int level() const {return unit_level[id(leader)];}
    D int capacity() const {return leader_capacity(level());}
    D int vacant() const {return capacity()-load;}
    D bool alive() const {return life(leader)>0;}
    D bool claw() const {return !(bags&4) && alive();}
    D int price_mp() const {return alive()?2:4;}
    D int moves() const {return alive()?army[2]+(level()-1)+4*(level()>=2):army[2];}
    D int exp(int i) const {return ((i<3?front_xp:back_xp)>>(16*col(i)))&65535;}
    D void set_xp(int i,int amount) {
        if(i<3) front_xp=put(front_xp,i,amount,16);
        else back_xp=put(back_xp,i-3,amount,16);
    }
    D int buffs(int i) const {return byte(elixirs,i);}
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
        elixirs=put(elixirs,slot,effects,8);
        units=put(units,slot,k,8);
        hp=put(hp,slot,health,10);
        set_xp(slot,experience);
        if(leader_unit(k)) leader=slot;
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
        equipped_today=0;
        elixirs&=0x404040404040ull; // Iron skin survives rest, death, rank and swaps.
        #pragma unroll
        for(int i=0;i<6;i++) {
            int h=life(i), k=id(i), cap=unit_hp[k];
            int pct=unit_regen[k]+WARRIOR_REGEN+settlement_bonus;
            if(h) hp=put(hp,i,min(cap,h+cap*pct/100),10);
        }
    }
};

struct Sites {
    u64 lo=0,mid=0;
    D bool has(int g) const {
        return g>=0 && g<CAMPS && ((g<64?lo:mid)&flag64(g&63));
    }
    D void toggle(int g) {
        u64 b=flag64(g&63);
        if(g<64) lo^=b; else mid^=b;
    }
    D int size() const {return __popcll(lo)+__popcll(mid);}
    D u32 section(int j) const {
        int a=j?region_end[j-1]:0,n=region_end[j]-a, shift=a&63;
        u64 value=(a<64?lo:mid)>>shift;
        if(a<64 && shift>32) value|=mid<<(64-shift);
        return u32(value)&(~0u>>(32-n));
    }
};
static_assert(CAMPS>64 && CAMPS<=128);

struct Episode : BasicCounters {
    int m[COUNTER_N]={};
#ifdef TEMPO_VIEW
    int goals_since_win=0;
#endif // TEMPO_VIEW
#ifdef SURVIVAL_VIEW
    int saved_by_dose=0;
#endif // SURVIVAL_VIEW
#ifdef SUPPLY_VIEW
    int unused_doses=0;
#endif // SUPPLY_VIEW
    Sites remaining{~0ull,~0ull>>(128-CAMPS)};
    u64 ruin_hp0=enemy_health[RUIN_FIRST],ruin_hp1=enemy_health[RUIN_FIRST+1];
    int pos=HOME;
    D bool capped() const {return moves+tactics>=TRAJECTORY;}
    D int city() const {return pos==city_gate[0]?0:(pos==city_gate[1]?1:-1);}
    D bool owned(int i) const {return i>=0 && i<2 && !remaining.has(CITY_FIRST+i);}
    D bool settlement() const {return pos==HOME || owned(city());}
    D bool near_empire() const {
        return danger_at[pos]==MIZRAEL && remaining.has(MIZRAEL);
    }
    D bool near_boss() const {
        int g=danger_at[pos];
        return g<CAMPS && remaining.has(g);
    }
    D int rest_bonus() const {
        int i=city();
        return pos==HOME?35:(owned(i)?city_bonus[i]:0);
    }
#ifdef RECORD_MARCH
    u64 *trace=nullptr;
    int written=0;
    D void record(const Party &p,int event,int a=0,int b=0,u64 foes=0) {
        if(!trace || written>=32768) return;
        u64 *x=trace+24*written++;
        x[0]=event | (u64(nights+1)<<8) | (u64(pos)<<20) | (u64(moves+tactics)<<32);
        x[1]=p.units.lo;
        x[2]=p.hp.lo;
        x[16]=p.units.hi;
        x[17]=p.hp.hi;
        x[3]=p.front_xp;
        x[4]=p.back_xp;
        x[5]=u32(a)|(u64(u32(b))<<32);
        x[6]=foes;
        x[7]=remaining.lo;
        x[8]=p.inv|(u64(p.gold)<<48);
        x[9]=p.elixirs|(u64(p.hands)<<48);
        x[10]=m[M_guard0]|(m[M_guard1]<<1)|(u64(p.stock)<<2)|(u64(p.bags)<<24)|
              (u64(p.built)<<32)|(u64(p.equipped_today)<<54)|(u64(m[M_hire_5])<<55);
        x[18]=remaining.mid;
        x[19]=0;
    }
#endif
};
#ifdef RECORD_MARCH
#define EVENT(...) ep.record(p,__VA_ARGS__)
#else
#define EVENT(...) ((void)0)
#endif

template<bool learn>
D int choice(Agent &agent,Random &r,Episode &ep,int s,int cost,bool battle=false) {
    int a=agent.act(s,0,r);
#ifdef RECORD_MARCH
    if(ep.trace && ep.written<32768) {
        u64 *x=ep.trace+24*ep.written++;
        x[0]=24 | (u64(ep.nights+1)<<8) | (u64(ep.pos)<<20) | (u64(ep.moves+ep.tactics+1)<<32);
        x[5]=s | (u64(a)<<32);
    }
#endif
    if(learn) agent.append(s,a,cost);
    if(battle) ++ep.tactics;
    else ++ep.moves;
    return a;
}

D int promotion(const Party &p,int k) {
    if(next_rank[k]) return next_rank[k];
    int a=next_build0[k],b=next_build1[k];
    if(a && (p.built&bit(a-1))) return next_type0[k];
    if(b && (p.built&bit(b-1))) return next_type1[k];
    return 0;
}
D bool has_next_form(int k) {return next_rank[k] || next_build0[k];}

D void grant_xp(Party &p,Episode &ep,int i,int share,bool escaped) {
    int k=p.id(i);
    if(!p.life(i) || !has_next_form(k)) return;
    int threshold=unit_threshold[k], earned=max(1,share);
    ep.m[M_xp]+=earned;
    int xp=p.exp(i)+earned;
    int next=promotion(p,k);
    if(xp>=threshold && next && !escaped) {
        p.place(i,next,unit_hp[next],0,p.buffs(i));
        ++ep.m[M_upgrades];
        ep.m[M_rankups]+=unit_base[k]==unit_base[next];
        EVENT(8,i,next);
    } else p.set_xp(i,min(xp,threshold-1));
}

D int house(const Party &p,int a) {
    if(a==1) return p.melee==0?0:p.melee<3?p.melee+1:-1;
    if(a==2 || a==3) return caster_house[advance_c[2*p.caster+a-2]];
    if(a==4) return 1;
    if(a==5) return p.spire<2?13+p.spire:-1;
    return a==6?pit_left[p.pit]:pit_right[p.pit];
}
D bool can_build(const Party &p,int n) {
    return n>=0 && !(p.built&(bit(n)|conflicts[n])) &&
        (p.built&requires_bits[n])==requires_bits[n] && p.gold>=construction_cost[n];
}
D int building_mask(const Party &p) {
    int legal=0;
    #pragma unroll
    for(int a=1;a<=7;a++) if(can_build(p,house(p,a))) legal|=bit(a-1);
    return legal;
}

// Each line stores the last purchased building (one-based). Root
// prerequisites in another line, e.g. for werewolves, are still checked.
D int parent_house(const Party &p,int line) {
    int code=(p.lines>>(5*line))&31;
    return code?code-1:MAX_HOUSES+line;
}
D int branch_mask(const Party &p,int parent) {
    int a=branch_links[2*parent]-1,c=branch_links[2*parent+1]-1;
    return int(can_build(p,a))+2*int(can_build(p,c));
}
template<bool learn>
D void construct_native(Party &p,Agent &agent,Random &r,Episode &ep) {
    int mask=0;
    #pragma unroll
    for(int j=0;j<5;j++) if(branch_mask(p,parent_house(p,j))) mask|=bit(j);
    if(!mask) return;
    int a=choice<learn>(agent,r,ep,BUILD_ID+mask+128*(p.melee+4*p.caster),-1);
    if(!a || a>5) return;
    int line=a-1,parent=parent_house(p,line),options=branch_mask(p,parent);
    if(!options) return;
    int path=first(options);
    if(options==3) {
        if(ep.capped()) return;
        path=choice<learn>(agent,r,ep,BUILD_ID+96+512*fork_code[parent],-1)-6;
        if(unsigned(path)>1) return;
    }
    int n=branch_links[2*parent+path]-1;
    if(!can_build(p,n)) return;
    p.lines=(p.lines&~(31<<(5*line))) | ((n+1)<<(5*line));
    if(line==0) p.melee=min(3,p.melee+1);
    if(line==1) p.caster=min(9,p.caster+1);
    p.shrine|=n==army[4];
    p.built|=bit(n);
    p.gold-=construction_cost[n];
    ep.m[M_spent]+=construction_cost[n];
    bool applicable=false;
    #pragma unroll
    for(int i=0;i<6;i++) {
        int k=p.id(i);
        applicable|=unit_line[unit_base[k]]==a && next_build0[k];
    }
    if(learn && applicable) agent.reward(48);
    ++ep.m[M_houses];
    ++ep.m[M_built_0+n];
    EVENT(1,a,n);
}

template<bool learn>
D void construct(Party &p,Agent &agent,Random &r,Episode &ep) {
    if(faction()!=F_LEGIONS) {construct_native<learn>(p,agent,r,ep);return;}
    int legal_build=building_mask(p);
    if(!legal_build) return;
#ifdef BINARY_VIEW
    // Choose a line, then a successor only where both buildings are legal.
    int options=legal_build;
    if(options&4) legal_build=(legal_build&~4)|2;
    if(options&64) legal_build=(legal_build&~64)|32;
#endif // BINARY_VIEW
#ifdef PROGRESS_VIEW
    // Identify the five development lines actually represented in this party.
    int lines=0;
    #pragma unroll
    for(int i=0;i<6;i++) {
        int line=unit_line[unit_base[p.id(i)]];
        if(line) lines|=bit(line-1);
    }
    int s=BUILD_ID+legal_build+128*lines;
#ifdef STRATEGY_VIEW
    s=BUILD_ID+legal_build+128*((lines&3)+4*p.caster);
#endif // STRATEGY_VIEW
#else // PROGRESS_VIEW
    int s=BUILD_ID+legal_build+128*(p.melee+4*p.caster);
#endif // PROGRESS_VIEW
    int a=choice<learn>(agent,r,ep,s,-1);
    if(a==0) return;
#ifdef BINARY_VIEW
    if(a==2 || a==6) {
        int choices=(options>>(a-1))&3;
        if(choices==3) {
            if(ep.capped()) return;
            int parent=a==2?p.caster:10+p.pit;
            a+=choice<learn>(agent,r,ep,BRANCH_ID+parent,-1);
        } else if(choices==2) ++a;
    }
#endif // BINARY_VIEW
    int n=house(p,a);
    if(!can_build(p,n)) return;
    if(a==1) ++p.melee;
    else if(a<=3) p.caster=advance_c[2*p.caster+a-2];
    else if(a==4) p.shrine=1;
    else if(a==5) ++p.spire;
    else p.pit=n-14;
    p.built|=bit(n);
    p.gold-=construction_cost[n];
    ep.m[M_spent]+=construction_cost[n];
    bool applicable=false;
    #pragma unroll
    for(int i=0;i<6;i++) {
        int k=p.id(i);
        applicable|=(a==1 && k>=8 && k<=10) || ((a==2 || a==3) && k>=12 && k<=20)
                    || (a==5 && (k==22 || k==23)) || (a>=6 && ((k>=25 && k<=28)||k==31));
    }
#ifdef PROGRESS_VIEW
    if(learn) agent.reward(applicable ? 72 : -16);
#else // PROGRESS_VIEW
    if(learn && applicable) agent.reward(48);
#endif // PROGRESS_VIEW
    ++ep.m[M_houses];
    ++ep.m[M_built_0+n];
    EVENT(1,a,n);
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
    if(p.vacant()<1) return 0;
    if(merc_access[ep.pos] && p.alive() && !ep.m[M_hire_5] && p.gold>=price[5] &&
       recruit_squares(p,offer[5])) return bit(5);
    if(!ep.settlement()) return 0;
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
    if(unsigned(j)>=6 || !(hire_mask(p,ep)&bit(j))) return false;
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
    if(ep.nights==0 && ep.pos==HOME && !ep.m[M_walks]) {
        ++ep.m[M_initial_recruits];
        ep.m[M_initial_load]+=unit_size[k];
    }
    EVENT(4,j,dest);
    return true;
}

// 1..4 potions, 5 paid healing, 6 paid resurrection. This entry point
// Map and combat use the same physical supply, including reserved bottles.
D int potion_count(const Party &p,int a) {return (p.inv>>(4*(a-1)))&15;}
D int available(const Party &p,int a) {
    return potion_count(p,a)-int(p.hand(0)==a)-int(p.hand(1)==a);
}
template<bool learn>
D void equip(Party &p,Agent &agent,Random &r,Episode &ep) {
    if(p.equipped_today || !p.alive() || (p.hand(0) && p.hand(1)) || ep.capped()) return;
    int mask=0;
    #pragma unroll
    for(int j=1;j<=4;j++) if(available(p,j)>0) mask|=bit(j-1);
    if(!mask) return;
    int flags=(p.hands!=0)+2*(p.hand(0)==4 || p.hand(1)==4)+4*(p.level()>=4)
              +8*ep.near_empire()+16*(p.occupied()!=p.live());
    int kind=choice<learn>(agent,r,ep,EQUIP_ID+mask+16*flags,-1);
    if(kind && available(p,kind)>0) {
        int hand=p.hand(0)?1:0;
        p.hands|=kind<<(4*hand);
        p.equipped_today=1;
        ++ep.m[M_equipped];
        EVENT(29,hand,kind);
    }
}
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
        if(available(p,a)<=0) return false;
        p.inv-=1ull<<(4*(a-1));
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
    for(int j=0;j<5;j++)
        if(stock_left(p,j) && p.gold>=shop_price[j]) mask|=bit(j);
    return mask;
}
D int shop_state(const Party &p) {
    int bracket=(p.gold>=150)+(p.gold>=450)+(p.gold>=700)+(p.gold>=800);
    return SHOP_ID+stock_left(p,0)+11*stock_left(p,1)+44*stock_left(p,2)+88*stock_left(p,3)
           +176*stock_left(p,4)+352*bracket;
}
D bool buy(Party &p,Episode &ep,int j) {
    if(unsigned(j)>=5 || !(buy_mask(p,ep)&bit(j))) return false;
    int item=shop_item[j],price_here=shop_price[j];
    p.stock-=bit(4*j);
    p.gold-=price_here;
    p.inv+=1ull<<(4*item);
    ep.m[M_spent]+=price_here;
    ep.m[M_shop_cost]+=price_here;
    ++ep.m[M_purchases];
    ++ep.m[M_buy_healing+j];
    EVENT(18,j,price_here);
    return true;
}

// A lesson can prepare a promotion even before a building is finished.
// The last XP point always comes from a battle. Numeric ranks stop at level 99.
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
    for(int i=0;i<6;i++) if(lesson_amount(p,i)>0) code|=bit(i);
    return code?code+64*(p.level()>=6):0;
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

// A hint only: the action mask still contains all living eligible units.
D bool priority_ally(int k) {
    int n=unit_number[k];
    return n==65 || n==79 || n==174 || n==179 || n==151 || n==150 ||
           n==8034 || n==8035 || n==159;
}

// Distinct temporary modifiers stack. Permanent iron skin is bit 6.
// A repeated dose of a given kind is illegal until the next rest.
D int buff_targets(const Party &p,int kind) {
    if(unsigned(kind)>=7 || !potion_count(p,kind+5)) return 0;
    int mask=0;
    #pragma unroll
    for(int i=0;i<6;i++) if(p.life(i) && !(p.buffs(i)&bit(kind))) mask|=bit(i);
    return mask;
}
D bool drink(Party &p,Episode &ep,int kind,int slot) {
    if(unsigned(slot)>=6 || !(buff_targets(p,kind)&bit(slot))) return false;
    p.inv-=1ull<<(4*(4+kind));
    p.elixirs|=flag64(8*slot+kind);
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
        for(int j=0;j<7;j++) if(buff_targets(p,j)) tonics|=bit(j);
        mask=1 | ((wounded && available(p,1))<<1) | ((wounded && available(p,2))<<2)
              | ((wounded && available(p,3))<<3) | ((dead && available(p,4))<<4)
              | ((paid || raise)<<5) | ((tonics!=0)<<6) | ((hires || trade || lessons)<<7)
              | ((ep.city()<0 && p.swaps<3)<<8);
        int place=(access||merc_access[ep.pos])?1:(shop_access[ep.pos]?2:(trainer_access[ep.pos]?3:(ep.near_empire()?5:(ep.near_boss()?4:0))));
        flags=(worst_fraction<45)+(worst_fraction<75)+3*(!p.alive())+6*place;
#ifdef CAMPAIGN_VIEW
        // Service states distinguish the actual leadership already spent.
        // Never suppress a legal hire, including in an occupied city.
        if(place==1) flags=6+(hires && p.alive()?p.load:5);
#endif // CAMPAIGN_VIEW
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
    equip<learn>(p,agent,r,ep);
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
#ifdef TEMPO_VIEW
            // Choose between two nonempty level ranges, then a party slot.
            // All affordable lessons remain available, including rank-ups.
            int low=0, eligible=menu.lessons&63;
            for(int i=0;i<6;i++) if(unit_level[p.id(i)]<4) low|=bit(i);
            low&=eligible;
            if(low && low!=eligible) {
                int tier=choice<learn>(agent,r,ep,BRANCH_ID+24,-1);
                if(ep.capped()) return;
                eligible=tier?(eligible&~low):low;
            }
            int slot=choice<learn>(agent,r,ep,TRAINER_ID+eligible+64*int(!(eligible&low)),-1);
#else // TEMPO_VIEW
            int slot=choice<learn>(agent,r,ep,TRAINER_ID+menu.lessons,-1);
#endif // TEMPO_VIEW
#ifdef PROGRESS_VIEW
            int amount=lesson_amount(p,slot);
#ifdef QUEST_VIEW
            // Only initial training XP earns a small, bounded bonus.
            int credit=min(amount,max(0,600-ep.m[M_training_xp]));
            if(lesson(p,ep,slot) && learn) agent.reward(credit/4);
#else // QUEST_VIEW
            if(lesson(p,ep,slot) && learn) agent.reward(min(160,amount/2));
#endif // QUEST_VIEW
#else // PROGRESS_VIEW
            lesson(p,ep,slot);
#endif // PROGRESS_VIEW
        } else if(a==7 && menu.trade) {
            int j=choice<learn>(agent,r,ep,shop_state(p),-1);
#ifdef PROGRESS_VIEW
#ifdef SUPPLY_VIEW
            // The merchant has finite stock. No reward for repeat visits.
            if(buy(p,ep,j) && learn) agent.reward(12+shop_price[j]/10+320*(shop_item[j]==4));
#else // SUPPLY_VIEW
            if(buy(p,ep,j) && learn) agent.reward(12+shop_price[j]/10);
#endif // SUPPLY_VIEW
#else // PROGRESS_VIEW
            buy(p,ep,j);
#endif // PROGRESS_VIEW
        } else if(a==7) {
            int casters=0;
            #pragma unroll
            for(int i=0;i<6;i++) casters+=unit_line[unit_base[p.id(i)]]==2;
            int context=p.load+6*int(casters>0);
            int j=(menu.hires&(menu.hires-1))?choice<learn>(agent,r,ep,HIRE_ID+menu.hires+64*context,-1):first(menu.hires);
#ifdef PROGRESS_VIEW
#ifdef HORIZON_VIEW
            if(enlist(p,ep,j) && learn) agent.reward(384);
#else // HORIZON_VIEW
            if(enlist(p,ep,j) && learn) agent.reward(192*unit_size[offer[j]]);
#endif // HORIZON_VIEW
#else // PROGRESS_VIEW
            if(enlist(p,ep,j) && learn) agent.reward(768);
#endif // PROGRESS_VIEW
        } else if(a==6) {
            int flags=(p.veterans()>=5)+2*int(p.level()>=4)+4*int(p.claw())+8*int(ep.near_empire());
            int kind=(menu.tonics&(menu.tonics-1))?
                choice<learn>(agent,r,ep,TONIC_ID+menu.tonics+128*flags,-1):first(menu.tonics);
            if(ep.capped()) return;
            int targets=buff_targets(p,kind);
            int hint=(targets&bit(p.leader))?p.leader:first(targets);
#ifdef PROGRESS_VIEW
            hint=p.leader;
#else // PROGRESS_VIEW
            if(kind<=1 && ep.near_empire()) {
                #pragma unroll
                for(int i=5;i>=0;i--) if((targets&bit(i)) && priority_ally(p.id(i))) hint=i;
            }
#endif // PROGRESS_VIEW
            int phase=(!kind && ep.near_empire())?8:(kind==4?7:kind==5?6:kind==6?4:4+kind);
            int slot=slot_choice<learn>(agent,r,ep,targets,hint,phase);
#ifdef STRATEGY_VIEW
            // Temporary effects expire at night, including unused doses.
#ifdef SUPPLY_VIEW
            if(drink(p,ep,kind,slot) && learn && kind<6) {
                ++ep.unused_doses;
                agent.reward(-48);
            }
#else // SUPPLY_VIEW
            if(drink(p,ep,kind,slot) && learn && kind<6) agent.reward(-48);
#endif // SUPPLY_VIEW
#else // STRATEGY_VIEW
            drink(p,ep,kind,slot);
#endif // STRATEGY_VIEW
        } else {
            if(a==5) {
                int options=(menu.paid!=0)+2*(menu.raise!=0);
                a+=(options==3)?choice<learn>(agent,r,ep,HIRE_ID+64*12+options,-1):first(options);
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
