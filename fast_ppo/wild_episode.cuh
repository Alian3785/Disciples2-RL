// S143 only. A city has no permanent leader. Its six physical cells are
// limited by city level. At Wayrest cell 4 belongs to Ashkael for the episode.
    Party defenders[N_TOWNS+1];
    Sites fought,stationary,spawned;
    u64 moving=0,orders=0,fired=0,enabled=WILD_ENABLED,pending=0,pending_fort=0;
    int mobile[SALT_MOVERS]={},destination[SALT_MOVERS]={};
    int captured=0,town_claimed=0,guarded=0,fort=N_TOWNS,defender_armor=0;
    bool defending=false,thief=false,baroness=false;
    int attempts=0;
    u64 opened=0;
    u32 opened_more=0,goods=salt_stock[0];
    int purchases=0,mercs=0;
    int peak_load=0,best_distance=0,last_progress=0,peak_level=3;
    int growth_step[5]={},first_city_step=0;
#ifdef WILD_NEUTRAL_GAP
    int last_neutral_day=0;
#endif // WILD_NEUTRAL_GAP
#ifdef WILD_DEFENSE
    int approach_step[WILD_MARKS]={};
#endif // WILD_DEFENSE
    int shorn_step=0,allemon_step=0,gumtik_step=0;
    bool tower=MAGE;
    unsigned learned=0,once=0,twice=0,enchantments=0;
    int declined=0,declined_terrain=0;
    u64 damaged[3]={},cursed[3]={},wounds[ENEMY_SITES];
    int debuffs[ENEMY_SITES];

    D bool bag_open(int i) const {
        return i<64 ? bool(opened&flag64(i)) : bool(opened_more&(1u<<(i-64)));
    }
    D int settlement_at(int tile) const {
        return tile==HOME?N_TOWNS:(salt_fort[tile]-1<N_TOWNS?salt_fort[tile]-1:-1);
    }
    D bool controlled(int i) const {return i==N_TOWNS || owned(i);}
    D int capacity(int i) const {return i==N_TOWNS?6:town_level(i);}
    D int armor_at(int i) const {return i==N_TOWNS?50:(owned(i)?city_rest[town_level(i)]:0);}
    D int distance() const {return salt_hops[city_gate[SHORNHELM]*NCELLS+pos];}
    D bool near_boss() const {return distance()<=3;}
    // Permanent fighters, including large units at their actual slot cost.
    D int army_levels(const Party &p) const {
        int levels=0;
        #pragma unroll
        for(int i=0;i<6;i++) if(p.life(i)) levels+=unit_level[p.id(i)]*unit_size[p.id(i)];
        return levels;
    }
