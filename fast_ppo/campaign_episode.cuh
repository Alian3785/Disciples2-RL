// Common settlement, wounds, economy and territory methods of Episode.
    D int location(int g) const {
        int i=salt_mobile_index[g];
        return i<0?salt_origin[g]:mobile[i];
    }
    D u64 health(int g) const {
        return (damaged[g>>6]&flag64(g&63))?wounds[g]:initial_health(g);
    }
    D u64 initial_health(int g) const {
#ifdef BROKEN_SEAL
        return full_health(g);
#else
        return enemy_health[g];
#endif
    }
    D void set_health(int g,u64 h) {
        u64 b=flag64(g&63);
        if(!h || h==initial_health(g)) damaged[g>>6]&=~b;
        else {damaged[g>>6]|=b;wounds[g]=h;}
    }
    D int curse(int g) const {
        return (cursed[g>>6]&flag64(g&63))?debuffs[g]:0;
    }
    D int town_level(int i) const {return (levels>>(3*i))&7;}
    D bool capped() const {return moves+tactics>=TRAJECTORY;}
    D int city() const {int i=salt_fort[pos]-1;return i<N_TOWNS?i:-1;}
    D bool owned(int i) const {return i>=0 && i<N_TOWNS && (captured&bit(i));}
    D bool settlement() const {return pos==HOME || owned(city());}
    D bool near_empire() const {
#ifdef BROKEN_SEAL
        return visible(MIZRAEL) && salt_hops[EMPIRE_GATE*NCELLS+pos]<=2;
#else
        return remaining.has(MIZRAEL) && salt_hops[EMPIRE_GATE*NCELLS+pos]<=2;
#endif
    }
    D int rest_bonus(int side) const {
        int i=city();
        return pos==HOME?35:(owned(i)?city_rest[town_level(i)]:10*(side==1));
    }
    D void credit(Party &p,int gold) {
        int total=p.gold+gold;
        p.gold=min(MAX_RESOURCE,total);
        m[M_gold_overflow]+=total-p.gold;
    }
    D void restore_enemies() {
        // Only a previously wounded stack needs work. Moving armies heal
        // at the cell where they spent the night, before they advance.
        #pragma unroll 1
        for(int word=0;word<(ENEMY_SITES+63)/64;word++) {
            #pragma unroll 1
            for(u64 bits=damaged[word];bits;bits&=bits-1) {
                int g=64*word+__ffsll(bits)-1;
                u64 hp=wounds[g];
#ifdef BROKEN_SEAL
                const int f=fort_of(g);
                u64 ids=roster(g);
                int bonus=f==N_TOWNS?35:(f>=0?city_rest[town_level(f)]:10*(land.owner(location(g))==(is_clan(g)?2:0)));
                if(is_clan(g)) bonus+=WARRIOR_REGEN;
#else
                const int f=salt_fort_of[g];
                u64 ids=enemy_id[g];
                int bonus=f==N_TOWNS?35:(f>=0?city_rest[town_level(f)]:10*(land.owner(location(g))!=1));
#endif
                u64 maximum=initial_health(g);
                #pragma unroll 1
                for(int i=0;i<6;i++) if(lane(hp,i)) {
                    int cap=lane(maximum,i);
                    int rate=g>=RUIN_FIRST && g<RUIN_FIRST+SALT_RUINS?20:min(100,bonus+unit_regen[lane(ids,i)]);
                    hp=put(hp,i,min(cap,lane(hp,i)+cap*rate/100),10);
                }
                set_health(g,hp);
            }
        }
    }
    D void land_step(int source) {
        int before=land.mines();
        if(source) land.grow(source,city_quota[town_level(source-1)]*CAPTURE_PERCENT/100);
        else {
            land.grow(0,CAPITAL_GROWTH);
            #pragma unroll 1
            for(int i=0;i<N_TOWNS;i++) if(owned(i)) land.grow(i+1,city_quota[town_level(i)]);
        }
        m[M_mines_gained]+=__popc(land.mines()&~before);
    }
    D void advance_land(Party &p) {
        land_step(0);
#ifdef WILD_MOUNTAINS
        m[M_rod_income]+=MINE_INCOME*__popc(land.rods&~land.resources);
#elif defined(BROKEN_SEAL)
        grow_rods(land.ours,1);
        m[M_rod_income]+=MINE_INCOME*__popc(land.rod_mines);
#endif
        int gold=MINE_INCOME*__popc(land.mines()&salt_mine_group[0]);
        m[M_mine_gold]+=gold;
        m[M_gold_income]+=capital_income[0]+gold;
        credit(p,capital_income[0]+gold);
        #pragma unroll
        for(int i=0;i<5;i++) {
            int gain=capital_income[i+1]+MINE_INCOME*__popc(land.mines()&salt_mine_group[i+1]);
            m[M_credited_mana_infernal+i]+=min(MAX_RESOURCE-mana[i],gain);
            mana[i]=min(MAX_RESOURCE,mana[i]+gain);
        }
    }
