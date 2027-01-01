// Members of Episode used only for S103. The two parties share the treasury
// and buildings but no units, combat consumables, carried equipment or buffs.
    Party reserve;
    Sites fought;
    // Live stacks at their JSON positions and living movers under orders
    // form a disjoint partition of the remaining armies.
    Sites stationary;
    int moving=0;
    int mobile[SALT_MOVERS]={}, orders=0, fired=0, pending=0, pending_fort=0;
    int captured=0, defender_armor=0;
    bool defending=false, key=false, bought_talisman=false;
    u64 opened=0;
    u32 goods=salt_stock[0];
    int key_step=0, dragon_step=0, best_distance=0, last_progress=0;
    int town_claimed=0, peak_load=0;
    bool tower=MAGE;
    int learned=0,once=0,twice=0,enchantments=0,declined=0,declined_terrain=0;
    u64 damaged[2]={},cursed[2]={},wounds[ENEMY_SITES];
    int debuffs[ENEMY_SITES];
    static_assert(ENEMY_SITES<=128);

    D bool near_boss() const {
        return (!key && salt_routes[(SALT_KEY-RUIN_FIRST)*NCELLS+pos]<=2) ||
            (remaining.has(DRAGONS) && salt_hops[salt_origin[DRAGONS]*NCELLS+pos]<=3);
    }
    D int distance() const {
        return salt_routes[(key?SALT_GATE:SALT_KEY-RUIN_FIRST)*NCELLS+pos];
    }
