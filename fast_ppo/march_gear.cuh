// A source bit plus the immutable loot table describes the entire permanent
// inventory, including spare copies. The low five bytes hold the selected IDs.
#ifdef HERO_EQUIPMENT
enum ItemFlag { TOME_XP=1, FOREST_BOOT=2, WATER_BOOT=4, ORB_LORE=8,
                TALISMAN_LORE=16, FLEE_NOW=32, LIFE_DRAIN=64, REST_BANNER=128 };
struct Kit {
    u64 data=0,pending=0;
#ifdef LEGIONS_SAGA
    u64 sold[2]={};
#endif
#if defined(WILD_MOUNTAINS) || defined(LEGIONS_SAGA)
    u64 acquired[2]={};
#endif
#ifdef BATTLE_TOOLS
    unsigned charges[(N_TOOLS+7)/8]={};
    D int left(int i) const {return int((charges[i/8]>>(4*(i&7)))&15);}
    D void receive(int i) {charges[i/8]|=unsigned(tool_uses[i])<<(4*(i&7));}
    D void spend(int i) {charges[i/8]-=1u<<(4*(i&7));}
    D bool access(int i,int skills) const {
        return (skills&tool_skill[i]) ||
            (gear_flags[book()]&(tool_skill[i]==SK_TALISMAN_LORE?TALISMAN_LORE:ORB_LORE));
    }
#endif
    D int get(int i) const {return (data>>(8*i))&255;}
    D void set(int i,int id) {data=(data&~(255ull<<(8*i)))|(u64(id)<<(8*i));}
    D int flag() const {return get(2);}
    D int book() const {return get(3);}
    D int boots() const {return get(4);}
    D int properties() const {return gear_flags[get(0)]|gear_flags[get(1)];}
    D bool has(int id) const {return id==get(0) || id==get(1);}
    D int discount() const {
#ifdef GEAR_DISCOUNT
        return max(gear_discount[get(0)],gear_discount[get(1)]);
#else
        return 0;
#endif
    }
    D int increased_move(int base) const {
#ifdef GEAR_MOVEMENT
        return base*gear_move[boots()]/100;
#else
        return 0;
#endif
    }
    D bool faster(int type) const {
        return type==T_FOREST?(gear_flags[boots()]&FOREST_BOOT):type==T_WATER && (gear_flags[boots()]&WATER_BOOT);
    }
    D int regeneration() const {
#ifdef GEAR_REGEN
        return (gear_flags[flag()]&REST_BANNER)?10:0;
#else
        return 0;
#endif
    }
    // Store the two best physical copies in stable descending order.
    // The displaced item remains in the source inventory.
    D void acquire(int source,int *m,int skills) {
#if defined(WILD_MOUNTAINS) || defined(LEGIONS_SAGA)
        u64 key=1ull<<(source&63);
        if(acquired[source>>6]&key) {++m[M_gear_failures];return;}
        acquired[source>>6]|=key;
#else
        u64 key=1ull<<(40+source);
        if(data&key) {++m[M_gear_failures];return;}
        data|=key;
#endif
        #pragma unroll 1
        for(int j=gear_offsets[source];j<gear_offsets[source+1];j++) {
            int id=gear_loot[j];
            ++m[M_gear_found];
#ifdef BATTLE_TOOLS
            if(id<0) {receive(-1-id);continue;}
#endif
            int s=gear_slot[id];
            if(s==5) continue;  // Valuables never compete for wearable slots.
            // Keep the best unavailable items in the same slot order.
            // Neither their effects nor their equip counters start early.
            bool ready=!GEAR_REQUIRE_SKILLS || (skills&gear_skill[s]);
            u64 chosen=ready?data:pending;
            int dest=s==0?1:s, old=(chosen>>(8*dest))&255;
            if(gear_score[id]<=gear_score[old]) continue;
            if(ready) {
                ++m[M_gear_equips];
                m[M_gear_replacements]+=old!=0;
            }
            if(s==0 && gear_score[id]>gear_score[chosen&255]) {
                chosen=(chosen&~65535ull)|((chosen&255)<<8)|id;
            } else {
                chosen=(chosen&~(255ull<<(8*dest)))|(u64(id)<<(8*dest));
            }
            if(ready) data=chosen; else pending=chosen;
        }
    }
    D int waiting() const {
        int mask=0;
        #pragma unroll
        for(int i=0;i<5;i++) if((pending>>(8*i))&255) mask|=gear_skill[i];
#ifdef BATTLE_TOOLS
        #pragma unroll 1
        for(int i=0;i<N_TOOLS;i++) if(left(i)) mask|=tool_skill[i];
#endif
        return mask;
    }
    D void promote(int skill,int *m) {
        if(!pending) return;
        #pragma unroll
        for(int i=0;i<5;i++) if(gear_skill[i]==skill) {
            int id=(pending>>(8*i))&255;
            if(!id) continue;
            set(i,id);
            pending&=~(255ull<<(8*i));
            ++m[M_gear_equips];
        }
    }
    D void finish(int *m,bool alive) const {
        int count=0;
        #pragma unroll
        for(int i=0;i<5;i++) {
            int id=get(i);
            if(!id) continue;
            m[M_gear_failures]+=gear_slot[id]!=(i==1?0:i);
            if(alive) {
                ++count;
                ++m[M_gear_artifact_1+i];
                ++m[M_gear_found+gear_count[id]];
            }
        }
        m[M_gear_failures]+=gear_score[get(1)]>gear_score[get(0)];
        m[M_gear_full]=count==5;
#ifdef BATTLE_TOOLS
        #pragma unroll 1
        for(int i=0;i<N_TOOLS;i++) {
            m[M_gear_charges]+=left(i);
            m[M_gear_failures]+=left(i)>tool_uses[i];
        }
#endif
    }
};

// Snapshot on entry. Death, resurrection or escape during this combat must
// not change the banner, wards or XP multiplier of the other adventurers.
struct Worn {
    int a=0,b=0,banner=0,book=0;
    D void read(const Kit &kit) {
        a=kit.get(0);b=kit.get(1);banner=kit.flag();book=kit.book();
    }
    D bool artifacts() const {return a!=0;}
    D bool special(int prop) const {return (gear_flags[a]|gear_flags[b])&prop;}
    D bool experience() const {
#ifdef GEAR_BOOK_XP
        return gear_flags[book]&TOME_XP;
#else
        return false;
#endif
    }
    D int armor(bool hero) const {
        int armor=0;
#ifdef ART_ARMOR
        if(hero) armor=gear_armor[a]+gear_armor[b];
#endif
#ifdef FLAG_ARMOR
        armor+=gear_armor[banner];
#endif
        return armor;
    }
    D int accuracy(int value) const {
#ifdef FLAG_ACCURACY_PERCENT
        value=min(100,value+value*gear_accuracy[banner]/100);
#endif
        return value;
    }
    D int damage(int value,bool hero,int limit=300) const {
#ifdef ART_DAMAGE
        if(hero && a) value=__double2int_rn(value*(gear_damage[a]*gear_damage[b]));
#endif
#ifdef FLAG_DAMAGE
        if(banner) value=__double2int_rn(value*gear_damage[banner]);
#endif
        return min(limit,value);
    }
    D int initiative(int value,bool hero) const {
#ifdef ART_INITIATIVE
        if(hero && a) value=__double2int_rn(value*(gear_initiative[a]*gear_initiative[b]));
#endif
#ifdef FLAG_INITIATIVE
        if(banner) value=__double2int_rn(value*gear_initiative[banner]);
#endif
        return min(150,value);
    }
};
#endif
