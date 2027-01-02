#ifndef MARCH_TRACE_LIMIT
#define MARCH_TRACE_LIMIT 32768
#endif
// All six actual slots survive formation changes, including numeric ranks.
D int bit(int x){return 1<<x;}
D u64 flag64(int x){return 1ull<<x;}
D int first(int mask){return __ffs(mask)-1;}
D int byte(u64 x,int i){return (x>>(i*8))&255;}
#ifdef LEGIONS_SAGA
D int lane(u64 x,int i) {
    return int((x>>(i*10))&1023) | (i==2 ? int(x>>60)<<10 : 0);
}
#elif defined(WILD_MOUNTAINS)
D int lane(u64 x,int i) {
    return int((x>>(i*10))&1023) | (i==1 ? int(x>>60)<<10 : 0);
}
#else
#ifdef BEAST_MAP
// Only the first enemy HP lane may exceed 1023. The four extension
// bits are zero for packed IDs, summons and ordinary enemy squads.
D int lane(u64 x,int i) {
    return int((x>>(i*10))&1023) | (i==0 ? int(x>>60)<<10 : 0);
}
#else // BEAST_MAP
D int lane(u64 x,int i){return (x>>(i*10))&1023;}
#endif // BEAST_MAP
#endif
D u64 put(u64 x,int i,int value,int width) {
#ifdef LEGIONS_SAGA
    // Uther is the third packed enemy, behind Tiamat and the Doppelganger.
    if(width==10 && i==2) {
        x=(x & ((1ull<<60)-1)) | (u64(value>>10)<<60);
        value&=1023;
    }
#endif
#ifdef WILD_MOUNTAINS
    if(width==10 && i==1) {
        x=(x & ((1ull<<60)-1)) | (u64(value>>10)<<60);
        value&=1023;
    }
#endif
#ifdef BEAST_MAP
    if(width==10 && i==0) {
        x=(x & ((1ull<<60)-1)) | (u64(value>>10)<<60);
        value&=1023;
    }
#endif // BEAST_MAP
    u64 mask=(1ull<<width)-1;
    return (x & ~(mask<<(width*i))) | (u64(value)<<(width*i));
}
// Six 16-bit cells. At high levels both HP and unit rank IDs exceed 1023.
struct Six {
    u64 lo=0,hi=0;
    D int get(int i) const {return ((i<3?lo:hi)>>(16*(i<3?i:i-3)))&65535;}
    D void set(int i,int v) {if(i<3) lo=put(lo,i,v,16); else hi=put(hi,i-3,v,16);}
    D bool any() const {return lo||hi;}
    D explicit operator bool() const {return any();}
};
D int lane(Six x,int i){return x.get(i);}
D Six unpack_six(u64 x) {
    Six v;
    #pragma unroll
    for(int i=0;i<6;i++) v.set(i,lane(x,i));
    return v;
}
D int byte(Six x,int i){return x.get(i);}
D Six put(Six x,int i,int value,int){x.set(i,value);return x;}
#ifdef LEGIONS_SAGA
D bool leader_unit(int k){return k && sg_commander[k];}
#else
D bool leader_unit(int k){return unit_base[k]==army[0];}
#endif
D int faction(){return army[5];}
D int col(int slot){return slot<3?slot:slot-3;}


#ifdef BATTLE_TOOLS
constexpr int HAND_BITS=8;
#else
constexpr int HAND_BITS=4;
#endif
// Twenty effects fit in one 20-bit lane. Keep one word per row, so
// swapping, promoting and reviving a unit cannot detach its permanent doses.
struct Doses {
    u64 front=0,back=0;
    D int get(int i) const {return ((i<3?front:back)>>(20*col(i)))&0xfffff;}
    D void set(int i,int v) {
        if(i<3) front=put(front,i,v,20);
        else back=put(back,i-3,v,20);
    }
    D void rest() {
        constexpr u64 keep=u64(P_PERMANENT)*((1ull<<40)+(1ull<<20)+1);
        front&=keep;
        back&=keep;
    }
    D bool any() const {return front || back;}
};
D int highfather_hp(int h) {return min(9999,__double2int_rn(h*1.15));}
D int potion_hp(int k,int effects,bool tough=false) {
    int hp=unit_hp[k];
    if(tough) hp=min(9999,(hp*120+50)/100);
    return (effects&P_HIGHFATHER) && hp?min(9999,max(hp+1,highfather_hp(hp))):hp;
}
D int potion_armor(int f) {
    return 50*bool(f&P_INVULNERABILITY)+15*bool(f&P_PROTECTION)+30*bool(f&P_BARK)+10*bool(f&P_IRON_SKIN);
}
D int potion_ward(int f) {
    return S_FIRE*bool(f&P_FIRE_WARD)|S_WATER*bool(f&P_WATER_WARD)|
           S_EARTH*bool(f&P_EARTH_WARD)|S_AIR*bool(f&P_AIR_WARD);
}

struct Party {
#ifdef LEGIONS_SAGA
    int identity=-1, leadership_base=army[3], base_move=army[2], eyes=5, quest=0;
    int casting=0, skill_floor=1, initial_skills=0;
    bool flying=false;
#endif
#ifdef HERO_EQUIPMENT
    Kit kit;
#endif
    Six units,hp;
    D Party() {
        units.set(leader,army[0]);
        hp.set(leader,army[1]);
    }
    u64 front_xp=0,back_xp=0;
    int leader=army[6], load=0, gold=400, bags=START_BAGS, stock=START_STOCK;
    // Bits 0..23 are distinct abilities. Extra leadership ranks use 24..26.
    int skills=SKILL_START;
    int valuables=0; // Sources with unsold, priced valuables only.
#if defined(WILD_MOUNTAINS) || defined(LEGIONS_SAGA)
    int sale_payout=0;
#endif
    // Two 48-bit inventories. S143 has up to 66 copies of a basic potion.
    // The unused top 16 bits of inv hold four additional high nibbles.
    u64 inv=START_INVENTORY,more=0;
    int carried=0;
    Doses doses;
    D int count(int j) const {
        int n=((j<12?inv:more)>>(4*(j<12?j:j-12)))&15;
#if defined(WILD_MOUNTAINS) || defined(LEGIONS_SAGA)
        if(j<4) n|=(inv>>(44+4*j))&240;
#endif
        return n;
    }
    D void receive(int j) {
#if defined(WILD_MOUNTAINS) || defined(LEGIONS_SAGA)
        if(j<4 && (count(j)&15)==15) {
            inv+=flag64(48+4*j)-(15ull<<(4*j));
            return;
        }
        if(j>=4 && count(j)==15) return;
#elif defined(EVENT_POTIONS) || defined(MARCH_CAMPAIGN)
        if(count(j)==15) return; // A scripted reward can fill a four-bit lane.
#endif
        if(j<12) inv+=flag64(4*j); else more+=flag64(4*(j-12));
        if(j>=4) carried|=bit(j-4);
    }
    D void consume(int j) {
#if defined(WILD_MOUNTAINS) || defined(LEGIONS_SAGA)
        if(j<4 && !(count(j)&15)) {
            inv-=flag64(48+4*j)-(15ull<<(4*j));
            return;
        }
#endif
        if(j<12) inv-=flag64(4*j); else more-=flag64(4*(j-12));
        if(j>=4 && !count(j)) carried&=~bit(j-4);
    }
    int hands=0, equipped_today=0;
    int melee=0,caster=0,spire=0,pit=0,shrine=0,built=0,lines=0;
    int swaps=0,used=0;
    D int hand(int i) const {return (hands>>(HAND_BITS*i))&((1<<HAND_BITS)-1);}
    D void unhand(int i) {hands&=~(((1<<HAND_BITS)-1)<<(HAND_BITS*i));}
    D void reserve(int i,int item) {hands|=item<<(HAND_BITS*i);}
    D int id(int i) const {return units.get(i);}
    D int life(int i) const {return hp.get(i);}
    D int level() const {return unit_level[id(leader)];}
    D bool knows(int skill) const {return skills&skill;}
    D int leadership() const {return __popc(skills&(SK_LEADERSHIP|(7<<24)));}
#ifdef LEGIONS_SAGA
    D int capacity() const {return leadership_base+leadership();}
    D int skill_level() const {return skill_floor+__popc(skills&~initial_skills);}
    D int sight() const {return alive()?eyes+3*knows(SK_KEEN_SIGHT):0;}
    D bool forestwalk() const {return alive() && (flying || knows(SK_FORESTWALK));}
#else
    D int capacity() const {return army[3]+leadership();}
#ifdef MARCH_CAMPAIGN
    D int skill_level() const {return SALT_START_LEVEL+__popc(skills&~SKILL_START);}
#else
    D int skill_level() const {return 1+__popc(skills&~SKILL_START);}
#endif
    D int sight() const {return alive()?HERO_SIGHT+3*knows(SK_KEEN_SIGHT):0;}
    D bool forestwalk() const {return alive() && (HERO_FOREST || knows(SK_FORESTWALK));}
#endif
    D int wards(int i) const {
        if(i!=leader) return 0;
        return S_WATER*knows(SK_WATER_WARD)|S_FIRE*knows(SK_FIRE_WARD)|
               S_AIR*knows(SK_AIR_WARD)|S_EARTH*knows(SK_EARTH_WARD);
    }
    D int vacant() const {return capacity()-load;}
    D bool alive() const {return life(leader)>0;}
    D bool claw() const {
#ifdef HERO_EQUIPMENT
        return kit.has(GEAR_CLAW) && alive();
#else
        return !(bags&4) && knows(SK_ARTIFACT_KNOWLEDGE) && alive();
#endif
    }
    D int move_price_base() const {
#ifdef LEGIONS_SAGA
        return base_move;
#else
        return army[2];
#endif
    }
    D int rank_moves() const {
        int growth=min(level()-1,9);
        if(!alive()) return growth;
        int bonus=20*knows(SK_PATHFINDING)+25*knows(SK_ADVANCED_PATHFINDING);
        return growth+((move_price_base()+growth)*bonus+50)/100;
    }
    D int moves() const {
        int base=move_price_base();
        if(!alive()) return 20+rank_moves();
#ifdef HERO_EQUIPMENT
        base+=kit.increased_move(base);
#endif
        return base+rank_moves();
    }
    D int exp(int i) const {return ((i<3?front_xp:back_xp)>>(16*col(i)))&65535;}
    D void set_xp(int i,int amount) {
        if(i<3) front_xp=put(front_xp,i,amount,16);
        else back_xp=put(back_xp,i-3,amount,16);
    }
    D int buffs(int i) const {return doses.get(i);}
    D int maximum_for(int k,int dose) const {
        return potion_hp(k,dose,knows(SK_TOUGHNESS) && leader_unit(k));
    }
    D int maximum(int i) const {return maximum_for(id(i),buffs(i));}
    D int tonics() const {
        if(!carried) return 0;
        int taken=carried;
        #pragma unroll
        for(int i=0;i<6;i++) if(life(i)) taken&=buffs(i);
        return carried&~taken;
    }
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
        doses.set(slot,effects);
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
            int cap=maximum(i);
            if(h && 100*h<cap*(i<3?REST_HP:CAST_HP))
                severity=max(severity,1+int(4*h<3*cap)+int(5*h<2*cap));
        }
        return severity;
    }
    D int recover(int settlement_bonus) {
        int additional=0;
        swaps=used=0;
        equipped_today=0;
        doses.rest();
#ifdef GEAR_REGEN
        if(alive()) settlement_bonus+=kit.regeneration();
#endif
        #pragma unroll
        for(int i=0;i<6;i++) {
            int h=life(i), k=id(i), cap=maximum(i);
            int pct=unit_regen[k]+WARRIOR_REGEN+settlement_bonus;
            if(!h) continue;
            int restored=min(cap,h+cap*pct/100);
            if(i==leader && knows(SK_NATURAL_HEALING))
                additional=min(cap,h+cap*(pct+15)/100)-restored;
            hp.set(i,restored+(i==leader?additional:0));
        }
        return additional;
    }
};

struct Sites {
    u64 lo=0,mid=0;
#ifdef WILD_MOUNTAINS
    u64 hi=0;
    D u64 word(int i) const {return i==0?lo:i==1?mid:hi;}
    D bool has(int g) const {
        return unsigned(g)<CAMPS && (word(g>>6)&flag64(g&63));
    }
    D void toggle(int g) {
        u64 b=flag64(g&63);
        if(g<64) lo^=b; else if(g<128) mid^=b; else hi^=b;
    }
    D int size() const {return __popcll(lo)+__popcll(mid)+__popcll(hi);}
#else
    D u64 word(int i) const {return i?mid:lo;}
    D bool has(int g) const {
        return g>=0 && g<CAMPS && ((g<64?lo:mid)&flag64(g&63));
    }
    D void toggle(int g) {
        u64 b=flag64(g&63);
        if(g<64) lo^=b; else mid^=b;
    }
    D int size() const {return __popcll(lo)+__popcll(mid);}
#endif
    D u32 section(int j) const {
        int a=j?region_end[j-1]:0,n=region_end[j]-a, shift=a&63;
        u64 value=(a<64?lo:mid)>>shift;
        if(a<64 && shift>32) value|=mid<<(64-shift);
        return u32(value)&(~0u>>(32-n));
    }
};
#ifdef LEGIONS_SAGA
static_assert(CAMPS<=256);
#elif defined(WILD_MOUNTAINS)
static_assert(CAMPS<=192 && WILD_FIRST>128 && WILD_FIRST<=CAMPS);
#elif defined(BROKEN_SEAL)
static_assert(CAMPS<=64 && SEAL_FIRST<64);
#else
static_assert(CAMPS>64 && CAMPS<=128);
#endif

#ifdef MARCH_EVENTS
// Private to one rollout lane. Inactive and friendly actors are not enemies,
// but remain distinct from enemies which the player really defeated.
struct EventState {
    u32 enabled=EV_ENABLED, fired=0, hidden=EV_START_HIDDEN;
#ifdef EVENT_FOG
    u64 scouted[EV_HEIGHT]={};
#endif
    int objective=0, forced=-1, relation[EV_SIDES];
    u64 slain[2]={};
    D bool killed(int g) const {return slain[g>>6]&flag64(g&63);}
#ifdef EVENT_VARIABLES
    int vars[EV_VARS];
#endif
#ifdef EVENT_INVENTORY
    int items[EV_ITEMS];
#endif
#ifdef EVENT_STACKS
    int pos[EV_STACKS], owner[EV_STACKS], order[EV_STACKS], destination[EV_STACKS];
#endif
};
#endif

struct Episode : BasicCounters {
#ifdef MARCH_EVENTS
    EventState story;
#endif
    int m[COUNTER_N]={};
#ifdef SUSTAIN_VIEW
    int best_development=0;
#ifdef RECOVERY_VIEW
    int healer_progress=0;
#ifdef FIELD_XP_VIEW
    int backup=0,departure=0;
#endif // FIELD_XP_VIEW
#endif // RECOVERY_VIEW
#endif // SUSTAIN_VIEW
#ifdef FOCUS_VIEW
    int last_progress=0,stale_goals=0;
#endif // FOCUS_VIEW
#ifdef DEPTH_VIEW
    // Fractional progress toward the next late change of form (Q8).
    int progress_four=0,progress_five=0;
#endif // DEPTH_VIEW
#ifdef MASTERY_VIEW
    int advanced=0;
#endif // MASTERY_VIEW
#ifdef TEMPO_VIEW
    int goals_since_win=0;
#endif // TEMPO_VIEW
#ifdef SURVIVAL_VIEW
    int saved_by_dose=0;
#endif // SURVIVAL_VIEW
#ifdef SUPPLY_VIEW
    int unused_doses=0;
#endif // SUPPLY_VIEW
#ifdef LEGIONS_SAGA
#include "saga_episode.cuh"
#else
#ifdef WILD_MOUNTAINS
    Sites remaining{~0ull,~0ull,~0ull>>(192-WILD_FIRST)};
#elif defined(BROKEN_SEAL)
    Sites remaining{(1ull<<SEAL_FIRST)-1,0};
#else
    Sites remaining{~0ull,~0ull>>(128-CAMPS)};
#endif
    u64 ruin_hp0=enemy_health[RUIN_FIRST],ruin_hp1=enemy_health[RUIN_FIRST+1];
    int pos=HOME;
    Territory land;
    int levels=START_LEVELS, town_offers=0, mana[5]={};
    bool temple=false;
#ifdef MARCH_CAMPAIGN
#ifdef WILD_MOUNTAINS
#include "wild_episode.cuh"
#elif defined(BROKEN_SEAL)
#include "seal_episode.cuh"
#else
#include "salty_episode.cuh"
#endif
#include "campaign_episode.cuh"
#else
#ifdef WORLD_MAGIC
    bool tower=MAGE;
    int learned=0, once=0, twice=0, enchantments=0, declined=0, vacant_cities=0;
#ifdef MIXED_TERRAIN
    int declined_terrain=0;
#endif
    // Two bit sets index the live entries. No 80-stack sweep per night.
    u64 damaged[2]={}, cursed[2]={}, wounds[ENEMY_SITES];
    int debuffs[ENEMY_SITES];
    // Low half: night of last injury. High half: first night on owned
    // ground (or 65535). Recolouring never makes a tile neutral again.
    u32 wound_time[ENEMY_SITES];
    static_assert(ENEMY_SITES<=96);
    D u64 health(int g) const {
        if(!(damaged[g>>6]&flag64(g&63))) return enemy_health[g];
        u64 hp=wounds[g];
        int elapsed=nights-int(wound_time[g]&65535u);
        if(!elapsed) return hp;
        int neutral=min(nights,int(wound_time[g]>>16))-(nights-elapsed);
        int place=0;
        if(g>=CITY_FIRST && g<RUIN_FIRST) place=city_bonus[g-CITY_FIRST];
        if(g>=CAMPS) place=city_bonus[g-CAMPS];
        if(g==MIZRAEL && EMPIRE_ARMOR) place=35;
        bool ruin=g>=RUIN_FIRST && g<MIZRAEL;
        if(place || ruin) neutral=0;
        #pragma unroll 1
        for(int i=0;i<6;i++) if(lane(hp,i)) {
            int cap=lane(enemy_health[g],i);
            int rate=ruin?20:min(100,place+unit_regen[lane(enemy_id[g],i)]);
            int gain=(elapsed-neutral)*(cap*rate/100)+neutral*(cap*min(100,rate+10)/100);
            hp=put(hp,i,min(cap,lane(hp,i)+gain),10);
        }
        return hp;
    }
    D void set_health(int g,u64 h) {
        u64 b=flag64(g&63);
        if(!h || h==enemy_health[g]) damaged[g>>6]&=~b;
        else {
            damaged[g>>6]|=b;
            wounds[g]=h;
            bool own=g<CAMPS && ((land.stacks(g>>5)>>(g&31))&1);
#ifdef EVENT_STACKS
            if(g<CAMPS && ev_index[g]>=0) {
                int at=story.pos[ev_index[g]];
                own=at>=0 && land.owner(at);
            }
#endif
            wound_time[g]=u32(nights)|((own?u32(nights):65535u)<<16);
        }
    }
    D int curse(int g) const {
        return (cursed[g>>6]&flag64(g&63))?debuffs[g]:0;
    }
    D bool vacant_city(int g) const {
        return g>=CITY_FIRST && g<RUIN_FIRST && (vacant_cities&bit(g-CITY_FIRST));
    }
#endif
    D int town_level(int i) const {return (levels>>(3*i))&7;}
    D void land_step(int col) {
        int before=land.mines();
#ifdef WORLD_MAGIC
        u32 was[3]={land.stacks(0),land.stacks(1),land.stacks(2)};
#endif
        if(col) land.capture(col,town_level(col-1));
        else land.night(nights,levels);
        int now=land.mines();
        m[M_mines_lost]+=__popc(before&~now);
        m[M_mines_gained]+=__popc(now&~before);
#ifdef WORLD_MAGIC
        if(damaged[0]|damaged[1]) {
#ifdef EVENT_STACKS
            #pragma unroll 1
            for(int i=0;i<EV_STACKS;i++) {
                int g=ev_group[i],at=story.pos[i];
                if(at>=0 && (damaged[g>>6]&flag64(g&63)) && (wound_time[g]>>16)==65535u && land.owner(at))
                    wound_time[g]=(wound_time[g]&65535u)|(u32(nights)<<16);
            }
#endif
            #pragma unroll
            for(int w=0;w<3;w++) {
                u32 mask=u32(damaged[w>>1]>>(32*(w&1)))&land.stacks(w)&~was[w];
                #pragma unroll 1
                while(mask) {
                    int g=32*w+first(mask);
#ifdef EVENT_STACKS
                    if(g<CAMPS && ev_index[g]>=0) {mask&=mask-1;continue;}
#endif
                    wound_time[g]=(wound_time[g]&65535u)|(u32(nights)<<16);
                    mask&=mask-1;
                }
            }
        }
#endif
    }
    D bool capped() const {return moves+tactics>=TRAJECTORY;}
    D int city() const {return pos==city_gate[0]?0:(pos==city_gate[1]?1:-1);}
    D bool owned(int i) const {
        return i>=0 && i<2 && !remaining.has(CITY_FIRST+i)
#ifdef WORLD_MAGIC
               && !(vacant_cities&bit(i))
#endif
               ;
    }
    D bool settlement() const {return pos==HOME || owned(city());}
    D bool near_empire() const {
        return danger_at[land.tile(pos)]==MIZRAEL && remaining.has(MIZRAEL);
    }
    D bool near_boss() const {
        int g=danger_at[land.tile(pos)];
        return g<CAMPS && remaining.has(g);
    }
    D int rest_bonus(int side) const {
        int i=city();
        return pos==HOME?35:(owned(i)?city_rest[town_level(i)]:10*(side==1));
    }
    D void credit(Party &p,int gold) {
        // Discard overflow before any subsequent purchase, including ruin loot.
        int total=p.gold+gold;
        p.gold=min(MAX_RESOURCE,total);
        m[M_gold_overflow]+=total-p.gold;
    }
    D void advance_land(Party &p) {
        land_step(0);
        int mines=land.mines();
        int gold=MINE_INCOME*(mines&1);
        m[M_mine_gold]+=gold;
        credit(p,capital_income[0]+gold);
        #pragma unroll
        for(int i=0;i<5;i++) {
            int gain=capital_income[i+1]+MINE_INCOME*((mines>>(i+1))&1);
#ifdef WORLD_MAGIC
            m[M_credited_mana_infernal+i]+=min(MAX_RESOURCE-mana[i],gain);
#endif
            mana[i]=min(MAX_RESOURCE,mana[i]+gain);
        }
    }
#endif // MARCH_CAMPAIGN
#endif
#ifdef RECORD_MARCH
#ifdef LEGIONS_SAGA
#include "saga_trace.cuh"
#else
    u64 *trace=nullptr;
    int written=0,entry_hurt=0;
    D void record(const Party &p,int event,int a=0,int b=0,u64 foes=0) {
        if(!trace || written>=MARCH_TRACE_LIMIT) return;
        u64 *x=trace+TRACE_WORDS*written++;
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
#ifdef MARCH_EVENTS
        if(event==51 || event==52 || event==53) {
            x[22]=story.hidden|(u64(story.objective)<<32);
            x[23]=story.fired|(u64(story.enabled)<<32);
        }
#endif
        x[8]=(p.inv&0xffffffffffffull)|(u64(p.gold)<<48);
        x[9]=u64(p.stock)|(u64(p.hands)<<48);
        x[24]=p.more|(u64(p.valuables)<<48);
        x[25]=p.doses.front;
        x[26]=p.doses.back;
        x[10]=m[M_guard0]|(m[M_guard1]<<1)|(u64(p.bags)<<16)|
              (u64(p.built)<<32)|(u64(p.equipped_today)<<54)|(u64(m[M_hire_5])<<55);
        x[18]=remaining.mid;
#ifdef MARCH_CAMPAIGN
        x[0]=event | (u64(nights+1)<<8) | (u64(pos)<<20) | (u64(moves+tactics)<<33);
#ifdef WILD_MOUNTAINS
        x[19]=land.mines()|(u64(levels)<<17)|(u64(temple)<<41)|(u64(captured)<<42);
        x[29]=remaining.hi;
        x[30]=fired;
        x[31]=defenders[N_TOWNS].hp.lo;
        x[32]=defenders[N_TOWNS].hp.hi;
        x[33]=p.skills|(u64(learned)<<32);
        for(int i=0;i<SALT_MOVERS;i++) x[34+i/4]=put(x[34+i/4],i%4,mobile[i],16);
        x[44]=defenders[N_TOWNS].units.lo;
        x[45]=defenders[N_TOWNS].units.hi;
        x[46]=opened;
        x[47]=opened_more|(u64(land.rods)<<8)|(u64(baroness)<<25)|(u64(thief)<<26)|
              (u64(attempts)<<27)|(u64(defending)<<30)|(u64(fort)<<31)|(u64(defender_armor)<<36)|
              (p.inv&0xffff000000000000ull);
        x[48]=orders;
        x[49]=enabled;
        x[50]=defenders[SHORNHELM].hp.lo;
        x[51]=defenders[SHORNHELM].hp.hi;
        x[52]=defenders[SHORNHELM].units.lo;
        x[53]=defenders[SHORNHELM].units.hi;
#elif defined(BROKEN_SEAL)
        seal_record(x,p,a);
#else
        x[19]=land.mines()|(u64(levels)<<16)|(u64(temple)<<40)|(u64(captured)<<41);
        x[29]=opened;
        x[30]=fired|(u64(orders)<<8)|(u64(pending)<<20)|(u64(pending_fort)<<32)|
              (u64(key)<<44)|(u64(defending)<<45)|(u64(defender_armor)<<48);
        x[31]=reserve.hp.lo;
        x[32]=reserve.hp.hi;
        x[33]=p.skills|(u64(learned)<<32);
        #pragma unroll
        for(int i=0;i<SALT_MOVERS;i++) x[34+i/4]=put(x[34+i/4],i%4,mobile[i],16);
        x[37]=reserve.units.lo|(u64(reserve.id(SALT_SLOT))<<48);
#endif
#else
        x[19]=land.token()|(u64(levels)<<42)|(u64(temple)<<48)|(u64(land.stage)<<49);
#endif
#ifdef HERO_EQUIPMENT
        if(event==44 || event==17 || event==0 || event==8 || event==55) x[20]=p.kit.data;
#endif
        // Night, research and cast snapshots. Combat has a separate layout.
        if(event==7 || event==37 || event==38 || event==51) {
            x[20]=mana[0]|(u64(mana[1])<<16)|(u64(mana[2])<<32)|(u64(mana[3])<<48);
            x[21]=mana[4];
        }
    }
#endif
#endif
};
#ifdef RECORD_MARCH
#define EVENT(...) ep.record(p,__VA_ARGS__)
#else
#define EVENT(...) ((void)0)
#endif

#ifdef HERO_EQUIPMENT
D void receive_items(Party &p,Episode &ep,int source,int &mp) {
    if(gear_offsets[source]==gear_offsets[source+1]) return;
    int before=p.moves();
    p.kit.acquire(source,ep.m,p.skills);
#if defined(WILD_MOUNTAINS) || defined(LEGIONS_SAGA)
    p.valuables+=sale_pieces[source];
    p.sale_payout+=sale_value[source];
#else
    p.valuables|=SALE_SOURCES&bit(source);
#endif
    if(p.alive()) {
        int after=p.moves();
        int updated=min(after,max(0,mp+(after-before)));
        ep.m[M_gear_boot_mp]+=max(0,updated-mp);
        mp=updated;
    }
#ifdef BATTLE_TOOLS
    #pragma unroll
    for(int h=0;h<2;h++) if(p.hand(h)>4 && !p.kit.access(p.hand(h)-5,p.skills)) p.unhand(h);
#endif
    EVENT(44,source,mp);
}
#endif

template<bool learn>
D int choice(Agent &agent,Random &r,Episode &ep,int s,int cost,bool battle=false) {
#ifdef LEGIONS_SAGA
    if(unsigned(s)>=STATES || ep.capped()) {
        ++ep.m[M_illegal];
        return 0;
    }
    if(ep.scripted_combat()) return ep.auto_action(s);
#endif
    int a=agent.act(s,0,r);
#ifdef LEGIONS_SAGA
    if(!(legal[s]&bit(a))) ++ep.m[M_illegal];
#endif
#ifdef RECORD_MARCH
#ifdef LEGIONS_SAGA
    ep.record_choice(s,a);
#else
    if(ep.trace && ep.written<MARCH_TRACE_LIMIT) {
        u64 *x=ep.trace+TRACE_WORDS*ep.written++;
        x[0]=24 | (u64(ep.nights+1)<<8) | (u64(ep.pos)<<20) | (u64(ep.moves+ep.tactics+1)<<32);
#ifdef MARCH_CAMPAIGN
        x[0]=24 | (u64(ep.nights+1)<<8) | (u64(ep.pos)<<20) | (u64(ep.moves+ep.tactics+1)<<33);
#endif
        x[5]=s | (u64(a)<<32);
    }
#endif
#endif
    if(learn) agent.append(s,a,cost);
    if(battle) ++ep.tactics;
    else ++ep.moves;
    return a;
}

// Building the temple or the tower consumes the same daily construction
// opportunity as a military building. Skip keeps the normal branch menu.
template<bool learn>
D bool civic_build(Party &p,Agent &agent,Random &r,Episode &ep) {
    int available=int(!ep.temple && p.gold>=TEMPLE_PRICE);
#ifdef WORLD_MAGIC
    if(!ep.tower && p.gold>=TOWER_PRICE && CAN_STUDY) available|=2;
#endif
    if(!available) return false;
    int ctx=min(3,p.gold/400)+4*int(bool(p.wounded()))+8*(p.live()!=p.occupied())+
            16*int(ep.settlement())+32*int(p.load>0);
#ifdef CUDA_PROFILE
    int which=agent.step->building<=2?agent.step->building:0;
#else // CUDA_PROFILE
    int which=choice<learn>(agent,r,ep,CIVIC_ID+available+4*ctx,-1);
#endif // CUDA_PROFILE
    if(!which) return false;
    int cost=TEMPLE_PRICE;
    if(which==1) {
        ep.temple=true;
        ++ep.m[M_temple_built];
    }
#ifdef WORLD_MAGIC
    else {
        ep.tower=true;
        cost=TOWER_PRICE;
        ++ep.m[M_tower_built];
    }
#endif
    ++ep.m[M_houses];
    ep.m[M_spent]+=cost;
    p.gold-=cost;
    EVENT(which==1?47:36,which,cost);
    return true;
}

// Each town has its own daily upgrade, independent of the capital build.
// Offer remotely when affordable, including the day of a capture.
template<bool learn>
D void improve_towns(Party &p,Agent &agent,Random &r,Episode &ep) {
    #pragma unroll 1
    for(int i=0;i<N_TOWNS;i++) {
        if((ep.town_offers&bit(i)) || !ep.owned(i) || ep.capped()) continue;
        int level=ep.town_level(i),price=city_cost[level];
#ifdef BROKEN_SEAL
        if(level>=SEAL_CITY || p.gold<price) continue;
#else
        if(level>=5 || p.gold<price) continue;
#endif
        ep.town_offers|=bit(i);
        int ctx=min(7,p.gold/500)+8*(ep.city()==i)+16*int(ep.land.owner(city_gate[i])==2)+
                32*int(ep.temple)+64*(ep.victories>=MIZRAEL_MIN_WINS);
#ifdef CUDA_PROFILE
        int action=agent.step->draw(i,r,CITY_UPGRADE,3);
        ++ep.moves;
#else // CUDA_PROFILE
        int action=choice<learn>(agent,r,ep,TOWN_ID+(i&1)+2*(level-1)+8*ctx,-1);
#endif // CUDA_PROFILE
        if(!action) continue;
        p.gold-=price;
        ep.levels+=bit(3*i);
#ifdef LEGIONS_SAGA
        ep.sync_posts();
#elif defined(BROKEN_SEAL)
        ep.sync_posts();
        ep.check_gymner();
#endif
#ifdef MARCH_CAMPAIGN
        ++ep.m[M_town_upgrades];
#else
        ++ep.m[M_town0_upgrades+i];
#endif
        ++ep.m[M_upgrade_from_1+level-1];
        ep.m[M_town_cost]+=price;
        ep.m[M_spent]+=price;
        EVENT(48,i,level+1);
    }
}

D int promotion(const Party &p,int k) {
#ifdef BROKEN_SEAL
    if(unit_level[k]>=(leader_unit(k)?SEAL_HERO:SEAL_BUILD)) return 0;
#endif
    if(next_rank[k]) return next_rank[k];
    int a=next_build0[k],b=next_build1[k];
    if(a && (p.built&bit(a-1))) return next_type0[k];
    if(b && (p.built&bit(b-1))) return next_type1[k];
    return 0;
}
D bool has_next_form(int k) {
#ifdef BROKEN_SEAL
    if(unit_level[k]>=(leader_unit(k)?SEAL_HERO:SEAL_BUILD)) return false;
#endif
    return next_rank[k] || next_build0[k];
}

D void grant_xp(Party &p,Episode &ep,int i,int share,bool escaped,bool tome,bool master) {
    int k=p.id(i);
#ifdef LEGIONS_SAGA
    if(ep.automatic || ep.defending) return; // Compact mobile and guard XP are settled on the map.
#endif
    if(!p.life(i) || !has_next_form(k)) return;
    int threshold=unit_threshold[k], earned=max(1,share);
    if(tome || master) {
        const int bonus=earned/4;
        if(master) ep.m[M_master_xp]+=bonus;
#ifdef GEAR_BOOK_XP
        else ep.m[M_gear_xp]+=bonus;
#endif
        earned+=bonus;
    }
    ep.m[M_xp]+=earned;
#ifdef HEALER_SUPPLY_VIEW
    if(unit_primary[k]==6 || unit_primary[k]==24) ep.m[M_field_healer_xp]+=earned;
#endif // HEALER_SUPPLY_VIEW
    int xp=p.exp(i)+earned;
    int next=promotion(p,k);
    if(xp>=threshold && next && !escaped) {
        p.place(i,next,p.maximum_for(next,p.buffs(i)),0,p.buffs(i));
#ifdef MASTERY_VIEW
        ep.advanced+=(unit_level[next]>=4 && unit_base[k]!=unit_base[next]);
#endif // MASTERY_VIEW
        ++ep.m[M_upgrades];
#ifdef SIMPLER_CAPITAL
        // Only a new form in the Duke's party counts. A rank increase,
        // resurrection or swapping a defender back in cannot earn it again.
        if(p.identity==SG_DUKE && unit_number[next]==SG_INCUBUS_NUMBER && unit_number[k]!=SG_INCUBUS_NUMBER) {
            int count=0;
            for(int j=0;j<6;j++) count+=int(j!=p.leader && unit_number[p.id(j)]==SG_INCUBUS_NUMBER);
            for(int j=ep.m[M_incubus_peak];j<count;j++) ep.mark(10+j,SG_INCUBUS_PAY);
            ep.m[M_incubus_peak]=max(ep.m[M_incubus_peak],count);
        }
#endif // SIMPLER_CAPITAL
        ep.m[M_rankups]+=unit_base[k]==unit_base[next];
        EVENT(8,i,next);
    } else p.set_xp(i,min(xp,threshold-1));
#ifdef SAGA_GROWTH
    // The promotion consumes only the XP needed to reach the threshold.
    // Escaping, cap saturation and surplus XP cannot pay twice.
    if(i==p.leader) {
        int promoted=int(p.id(i)!=k);
        int credited=(promoted?threshold:p.exp(i))-(xp-earned);
        ep.duke_credit(p,i,max(0,credited),promoted,0);
    }
#endif // SAGA_GROWTH
}

D int house(const Party &p,int a) {
    if(a==1) return p.melee==0?0:p.melee<3?p.melee+1:-1;
    if(a==2 || a==3) return caster_house[advance_c[2*p.caster+a-2]];
    if(a==4) return 1;
    if(a==5) return p.spire<2?13+p.spire:-1;
    return a==6?pit_left[p.pit]:pit_right[p.pit];
}
D bool can_build(const Party &p,int n) {
#ifdef MARCH_CAMPAIGN
    if(n<0 || !(SALT_BUILD&bit(n))) return false;
#endif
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
#ifdef CUDA_PROFILE
    int line=(agent.step->building-3)/2,path=(agent.step->building-3)%2;
    int parent=parent_house(p,line),a=line+1;
#else // CUDA_PROFILE
    int mask=0;
    #pragma unroll
    for(int j=0;j<5;j++) if(branch_mask(p,parent_house(p,j))) mask|=bit(j);
    if(!mask) return;
#ifdef LINEAGE_VIEW
    int lines=0;
    #pragma unroll
    for(int i=0;i<6;i++) {
        int line=unit_line[unit_base[p.id(i)]];
        if(line) lines|=bit(line-1);
    }
#ifdef SUSTAIN_VIEW
    int a=choice<learn>(agent,r,ep,BUILD_ID+mask+32*lines,-1);
#else // SUSTAIN_VIEW
    int a=choice<learn>(agent,r,ep,BUILD_ID+mask+128*lines,-1);
#endif // SUSTAIN_VIEW
#else // LINEAGE_VIEW
    int a=choice<learn>(agent,r,ep,BUILD_ID+mask+128*(p.melee+4*p.caster),-1);
#endif // LINEAGE_VIEW
    if(!a || a>5) return;
    int line=a-1,parent=parent_house(p,line),options=branch_mask(p,parent);
    if(!options) return;
    int path=first(options);
    if(options==3) {
        if(ep.capped()) return;
#ifdef LINEAGE_VIEW
        path=choice<learn>(agent,r,ep,BRANCH_ID+fork_code[parent],-1);
#else // LINEAGE_VIEW
        path=choice<learn>(agent,r,ep,BUILD_ID+96+512*fork_code[parent],-1)-6;
#endif // LINEAGE_VIEW
        if(unsigned(path)>1) return;
    }
#endif // CUDA_PROFILE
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
#ifdef LINEAGE_VIEW
    if(learn) agent.reward(applicable ? 72 : -16);
#else // LINEAGE_VIEW
    if(learn && applicable) agent.reward(48);
#endif // LINEAGE_VIEW
    ++ep.m[M_houses];
    ++ep.m[M_built_0+n];
    EVENT(1,a,n);
}

template<bool learn>
D void construct(Party &p,Agent &agent,Random &r,Episode &ep) {
#ifdef CUDA_PROFILE
    agent.step->building=agent.step->construction(r,p);
    if(!agent.step->building) return;
#endif // CUDA_PROFILE
    if(civic_build<learn>(p,agent,r,ep) || ep.capped()) return;
    if(faction()!=F_LEGIONS) {construct_native<learn>(p,agent,r,ep);return;}
#ifdef CUDA_PROFILE
    int a=agent.step->building-2;
#else // CUDA_PROFILE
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
#endif // CUDA_PROFILE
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
#ifndef LEGIONS_SAGA
    if(merc_access[ep.pos] && p.alive() && !ep.m[M_hire_5] && p.gold>=price[5] &&
       recruit_squares(p,offer[5])) return bit(5);
#endif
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
#ifdef MARCH_CAMPAIGN
    // Transfers can free a slot at HOME. Buying the same place repeatedly
    // must not earn a new expansion reward.
    ep.m[M_hired_places]+=max(0,p.load-ep.peak_load);
    ep.peak_load=max(ep.peak_load,p.load);
#endif
#ifdef ENLISTMENT_VIEW
    // Measure the time of actual purchases, without changing gold prices
    // or leadership costs. The initial recruit is exempt.
    if(ep.m[M_hires]>1) ep.m[M_reinforcement_gap]+=max(0,30-ep.victories);
    if(ep.m[M_hires]==2) {
        ep.m[M_second_hire]=1;
        ep.m[M_wins_before_second]=ep.victories;
    }
#endif // ENLISTMENT_VIEW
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
D int potion_count(const Party &p,int a) {return p.count(a-1);}
D int available(const Party &p,int a) {
    return potion_count(p,a)-int(p.hand(0)==a)-int(p.hand(1)==a);
}
#ifdef BATTLE_TOOLS
D bool free_copy(const Party &p,int i) {
    return p.kit.left(i) && i+5!=p.hand(0) && i+5!=p.hand(1) && p.kit.access(i,p.skills);
}
#ifdef TOOL_SUBMENUS
// One bit per kind, independent of price, number of copies and acquisition
// order. Page and item decisions are omitted whenever there is no choice.
template<bool learn>
D int tool_choice(Agent &agent,Random &r,Episode &ep,int mask,int row,int width,int context) {
    if(!mask) return -1;
    if(!(mask&(mask-1))) return first(mask);
    if(ep.capped()) return -1;
    ++ep.m[M_gear_equip_details];
    return choice<learn>(agent,r,ep,row+mask+(context<<width),-1);
}
template<bool learn>
D int choose_tool_key(Agent &agent,Random &r,Episode &ep,u64 stock,int family,int context) {
    int pages=0;
    #pragma unroll
    for(int i=0;i<8;i++) if(byte(stock,i)) pages|=bit(i);
    int page=tool_choice<learn>(agent,r,ep,pages,tool_group_row[family],tool_group_width[family],context);
    if(page<0) return -1;
    int j=page+(family?ORB_PAGES:0);
    int slot=tool_choice<learn>(agent,r,ep,byte(stock,page),tool_page_row[j],tool_page_width[j],context);
    return slot<0 ? -1 : (family?ORB_KEYS:0)+8*page+slot;
}
#endif
#endif
template<bool learn>
D void equip(Party &p,Agent &agent,Random &r,Episode &ep) {
    if(p.equipped_today || !p.alive() || (p.hand(0) && p.hand(1)) || ep.capped()) return;
    int mask=0;
    #pragma unroll
    for(int j=1;j<=4;j++) if(available(p,j)>0) mask|=bit(j-1);
#ifdef BATTLE_TOOLS
#ifdef TOOL_SUBMENUS
    u64 orbs=0,talismans=0;
#endif
    #pragma unroll 1
    for(int i=0;i<N_TOOLS;i++) if(free_copy(p,i)) {
        int key=tool_key[i];
#ifdef TOOL_SUBMENUS
        if(key<ORB_KEYS) orbs|=flag64(key);
        else talismans|=flag64(key-ORB_KEYS);
#else
        mask|=bit(4+key);
#endif
    }
#ifdef TOOL_SUBMENUS
    mask|=16*bool(orbs)+32*bool(talismans);
#endif
#endif
    if(!mask) return;
    int flags=(p.hands!=0)+2*(p.hand(0)==4 || p.hand(1)==4)+4*(p.level()>=4)
              +8*ep.near_empire()+16*(p.occupied()!=p.live());
    int row=EQUIP_ID+mask+16*flags;
#ifdef BATTLE_TOOLS
    if(mask>15) {
        row=TOOL_EQUIP+mask+TOOL_MASKS*flags;
        ++ep.m[M_gear_equip_prompts];
    }
#endif
#ifdef CUDA_PROFILE
    unsigned options=(mask&15)*2u+1u;
#ifdef BATTLE_TOOLS
    for(int i=0;i<N_TOOLS;i++) if(free_copy(p,i)) options|=1u<<(5+tool_key[i]);
#endif
    int kind=agent.step->draw(row,r,EQUIPMENT,options);
    ++ep.moves;
#else // CUDA_PROFILE
    int kind=choice<learn>(agent,r,ep,row,-1);
#endif // CUDA_PROFILE
#ifdef BATTLE_TOOLS
    if(kind>4) {
        int key=kind-5;
#ifdef TOOL_SUBMENUS
#ifndef CUDA_PROFILE
        key=choose_tool_key<learn>(agent,r,ep,key?talismans:orbs,key,flags>>3);
        if(key<0) return;
#endif // CUDA_PROFILE
#endif
        // The policy has chosen the exact item. Only interchangeable
        // physical copies of that key are resolved in inventory order.
        #pragma unroll 1
        for(int i=0;i<N_TOOLS;i++) if(tool_key[i]==key && free_copy(p,i)) {
            int hand=p.hand(0)?1:0;
            p.reserve(hand,i+5);
            p.equipped_today=1;
            ++ep.m[M_gear_reserved];
            ++ep.m[M_gear_found+TOOL_RESERVED+key];
            EVENT(29,hand,i+5);
            return;
        }
        ++ep.m[M_gear_failures];
        return;
    }
#endif
    if(kind && available(p,kind)>0) {
        int hand=p.hand(0)?1:0;
        p.reserve(hand,kind);
        p.equipped_today=1;
        ++ep.m[M_equipped];
        EVENT(29,hand,kind);
    }
}
D bool treat(Party &p,Episode &ep,int a,int slot) {
    if(unsigned(slot)>=6 || a<1 || a>6) return false;
    int k=p.id(slot),h=p.life(slot);
    bool revive=a==4 || a==6;
    int cap=p.maximum(slot);
    if(!k || revive!=(h==0) || h>=cap) return false;
    int amount=0;
    if(a>=5) {
        if(!ep.temple || !ep.settlement()) return false;
        int cost;
        if(revive) {cost=unit_revive[k];amount=1;}
        else {
            amount=min(cap-h,p.gold/unit_heal[k]);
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
        p.consume(a-1);
        amount=revive?1:min(cap-h,50<<(a-1));
        ++ep.m[M_potion_50+a-1];
        if(!revive) ep.m[M_potion_healed]+=amount;
    }
    p.hp=put(p.hp,slot,h+amount,10);
    EVENT(3,a,slot);
    return true;
}

#ifndef MARCH_CAMPAIGN
D int collect_bags(Party &p,Episode &ep,int &mp) {
    int got=pickups[ep.land.tile(ep.pos)]&p.bags;
    if(got) {
        p.bags^=got;
        #pragma unroll
        for(int i=0;i<N_BAGS;i++) if(got&bit(i)) {
#ifdef EVENT_POTIONS
            // Saturate each packed quantity independently, including chests
            // picked up after repeatable scenario gifts.
            #pragma unroll 1
            for(int j=0;j<24;j++) {
                int q=int(((j<12?bag_items[i]:bag_more[i])>>(4*(j%12)))&15);
                if(q) {
                    int give=min(q,15-p.count(j));
                    if(give<q && ev_bottle[j]>=0) ep.m[EV_SPENT+ev_bottle[j]]+=q-give;
                    if(j<12) p.inv+=u64(give)<<(4*j); else p.more+=u64(give)<<(4*(j-12));
                }
            }
#else
            p.inv+=bag_items[i];
            p.more+=bag_more[i];
#endif
            p.carried|=bag_tonics[i];
            ++ep.m[M_bag0+i];
#ifdef HERO_EQUIPMENT
            receive_items(p,ep,i,mp);
#else
            p.valuables|=SALE_SOURCES&bit(i);
#endif
        }
        EVENT(6,got);
    }
    return got;
}
#endif

// Trade is a world action. Price and stock are checked again on execution.
// Neither changing location nor resting can reset the stock of this episode.
// The first two stocks have four-bit counts. The remaining 22 kinds
// each have a single physical copy for sale per episode.
D int stock_shift(int j) {return j<2?4*j:j+6;}
D int stock_left(const Party &p,int j) {return (p.stock>>stock_shift(j))&(j<2?15:1);}
D int purchase_price(const Party &p,int amount) {
#ifdef GEAR_DISCOUNT
    if(p.alive()) return amount*(100-p.kit.discount())/100;
#endif
    return amount;
}
D int buy_mask(const Party &p,const Episode &ep) {
    if(!shop_access[ep.pos] || !p.alive() || !p.stock) return 0;
    int mask=0;
    #pragma unroll 1
    for(int j=0;j<24;j++)
        if(stock_left(p,j) && p.count(shop_item[j])<15 && p.gold>=purchase_price(p,shop_price[j])) mask|=bit(j);
    return mask;
}

// Select one exact bottle. Only ambiguous menus add a decision. A shop
// page has six items, a tonic family has four, with no price auto-choice.
template<bool learn,bool shop>
D int select_bottle(Agent &agent,Random &r,Episode &ep,int mask,int ctx) {
    if(!(mask&(mask-1))) return first(mask);
    constexpr int groups=shop?4:5, width=shop?6:4, contexts=shop?4:8;
    constexpr int root=shop?SHOP_ID:TONIC_ID;
    int pages=0;
    #pragma unroll
    for(int i=0;i<groups;i++) {
        int members=shop?63<<(6*i):tonic_page[i];
        if(mask&members) pages|=bit(i);
    }
    int page=(pages&(pages-1))?choice<learn>(agent,r,ep,root+pages+(ctx<<groups),-1):first(pages);
    if(ep.capped()) return -1;
    int options=0;
    #pragma unroll
    for(int j=0;j<width;j++) {
        int key=shop?6*page+j:tonic_index[4*page+j];
        if(mask&bit(key)) options|=bit(j);
    }
    int row=root+(contexts<<groups)+((page*contexts+ctx)<<width)+options;
    int item=(options&(options-1))?choice<learn>(agent,r,ep,row,-1):first(options);
    return shop?6*page+item:tonic_index[4*page+item];
}
D bool buy(Party &p,Episode &ep,int j) {
    if(unsigned(j)>=24 || !(buy_mask(p,ep)&bit(j))) return false;
    int item=shop_item[j],price_here=purchase_price(p,shop_price[j]);
#ifdef GEAR_DISCOUNT
    ep.m[M_gear_discount]+=shop_price[j]-price_here;
#endif
    p.stock-=bit(stock_shift(j));
    p.gold-=price_here;
    p.receive(item);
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
#ifdef PROVISION_VIEW
#ifdef SUSTAIN_VIEW
D bool group_healer(int k) {
    return unit_reach[k]==1 && (unit_primary[k]==6 || unit_primary[k]==24);
}
D bool persistent_damage(int k) {
    int kind=unit_second[k];
    return kind==12 || kind==13 || kind==23;
}
#ifdef ATTRITION_VIEW
// The party can prioritise either group in camp and when using elixirs.
// No slot, recruit or mutually exclusive building is removed.
D bool large_student(int k) {
    return unit_size[k]==2 && (next_build0[k] || persistent_damage(k));
}
#endif // ATTRITION_VIEW
// A numeric level can bring a caster over the first-strike HP threshold
// or make a periodic effect stronger. Both groups of lessons stay legal.
D bool growing(int k) {
    return next_build0[k] || (next_rank[k] && ((group_healer(k) && unit_hp[k]<=130) ||
        (persistent_damage(k) && unit_level[k]<10)));
}
#endif // SUSTAIN_VIEW
// Is a change of form still possible, with missing XP that can be studied?
D int pending_students(const Party &p) {
    int trainees=0;
    for(int i=0;i<6;i++) {
        int k=p.id(i);
#ifdef SUSTAIN_VIEW
        if(p.life(i) && growing(k) && unit_level[k]>=3 &&
#else // SUSTAIN_VIEW
        if(p.life(i) && next_build0[k] && unit_level[k]>=3 &&
#endif // SUSTAIN_VIEW
           p.exp(i)+1<unit_threshold[k]) trainees|=bit(i);
    }
    return trainees;
}
#endif // PROVISION_VIEW
D bool lesson(Party &p,Episode &ep,int i) {
    if(!trainer_access[ep.pos] || !p.alive()) return false;
    int amount=lesson_amount(p,i);
    if(!amount) return false;
    int cost=amount*training_price[p.id(i)];
    p.gold-=cost;
    p.set_xp(i,p.exp(i)+amount);
#ifdef SAGA_GROWTH
    ep.duke_credit(p,i,amount,0,0,true);
#endif // SAGA_GROWTH
    ep.m[M_spent]+=cost;
    ep.m[M_training_cost]+=cost;
    ep.m[M_training_xp]+=amount;
#ifdef ATTRITION_XP_VIEW
    if(!ep.m[M_mizrael_episodes] && large_student(p.id(i))) ep.m[M_student_lessons]+=amount;
#endif // ATTRITION_XP_VIEW
#ifdef HEALER_SUPPLY_VIEW
    if(unit_primary[p.id(i)]==6 || unit_primary[p.id(i)]==24) ep.m[M_lesson_healer_xp]+=amount;
#endif // HEALER_SUPPLY_VIEW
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

// A kind is available once per unit (temporary effects expire at night).
D int buff_targets(const Party &p,int kind) {
    if(unsigned(kind)>=20 || !potion_count(p,kind+5)) return 0;
    int mask=0;
    #pragma unroll
    for(int i=0;i<6;i++) if(p.life(i) && !(p.buffs(i)&bit(kind))) mask|=bit(i);
    return mask;
}
D bool drink(Party &p,Episode &ep,int kind,int slot) {
    if(unsigned(slot)>=6 || !(buff_targets(p,kind)&bit(slot))) return false;
    p.consume(4+kind);
    p.doses.set(slot,p.buffs(slot)|bit(kind));
    if(bit(kind)==P_HIGHFATHER) p.hp.set(slot,highfather_hp(p.life(slot)));
    ++ep.m[M_use_invulnerability+kind];
#ifdef ATTRITION_VIEW
    ep.m[M_early_armor]+=kind==0 && !ep.near_empire();
#endif // ATTRITION_VIEW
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
                if(access && ep.temple && p.gold>=unit_revive[k]) raise|=bit(i);
            } else if(h<p.maximum(i)) {
                wounded|=bit(i);
                if(access && ep.temple && p.gold>=unit_heal[k]) paid|=bit(i);
                int fraction=h*100/p.maximum(i);
                if(fraction<worst_fraction) {worst_fraction=fraction;worst=i;}
            }
        }
        hires=hire_mask(p,ep);
        trade=buy_mask(p,ep);
        lessons=lesson_menu(p,ep);
        tonics=p.tonics();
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
#ifdef FOCUSED_XP_VIEW
        // Distinguish a chance to reinforce a two-point party early or
        // late. All hires, healing and leaving the settlement stay legal.
        if(place==1 && hires && p.alive() && p.load>=2)
            flags=p.load==2 ? 8+int(ep.victories>=30) : 10;
#endif // FOCUSED_XP_VIEW
#ifdef PROVISION_VIEW
        if(place==3) {
            int advanced=lessons&pending_students(p);
            flags=18+int(bool(advanced))+2*min(2,p.gold/2500);
        }
#endif // PROVISION_VIEW
#endif // CAMPAIGN_VIEW
    }
};

template<bool learn>
D int slot_choice(Agent &agent,Random &r,Episode &ep,int targets,int hint,int phase) {
    if(!(targets&(targets-1))) return first(targets);
    int s=SLOT_ID+targets+64*((hint+1)+7*phase);
    return choice<learn>(agent,r,ep,s,-1);
}

// Sell all available copies, even with a dead leader or an empty shop.
// The credit is available before shopping, resting or any new decision.
D void autosell(Party &p, Episode &ep) {
    if(!p.valuables) return;
#if defined(WILD_MOUNTAINS) || defined(LEGIONS_SAGA)
    int cash=p.sale_payout,count=p.valuables;
#ifdef LEGIONS_SAGA
    p.kit.sold[0]=p.kit.acquired[0];
    p.kit.sold[1]=p.kit.acquired[1];
#endif
    p.sale_payout=p.valuables=0;
#else
    int cash=0,count=0;
    #pragma unroll 1
    while(p.valuables) {
        int source=first(p.valuables);
        cash+=sale_value[source];
        count+=sale_pieces[source];
        ++ep.m[M_sold_source_0+source];
        p.valuables&=p.valuables-1;
    }
#endif
    int before=p.gold;
    ep.credit(p,cash);
    ep.m[M_gear_sale]+=cash;
    ep.m[M_sale_gold]+=p.gold-before;
    ep.m[M_sale_count]+=count;
    ++ep.m[M_sale_events];
    EVENT(49,count,p.gold-before);
}

template<bool learn>
D void manage(Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    improve_towns<learn>(p,agent,r,ep);
    equip<learn>(p,agent,r,ep);
    // Every non-pass spends a finite item, gold, vacancy or swap.
    #pragma unroll 1
    while(!ep.capped()) {
        Services menu;
        menu.read(p,ep);
        if(menu.mask==1) return;
#ifdef CUDA_PROFILE
        if(!agent.step->services(r,p,menu)) return;
#else // CUDA_PROFILE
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
#ifdef SIEGE_VIEW
                if(learn) agent.reward(-16);
#endif // SIEGE_VIEW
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
#ifdef STUDY_VIEW
            // Separate pending form changes from numeric levels, then choose
            // the individual trainee. Both categories include every legal slot.
            int eligible=menu.lessons&63, forms=0;
#ifdef RECOVERY_VIEW
            // Some lineages do not learn party-wide healing until tier IV.
            // Distinguish paying for a support unit from paying for a fighter.
            int aides=0;
#ifdef ATTRITION_VIEW
            for(int i=0;i<6;i++) if(large_student(p.id(i))) aides|=bit(i);
#else // ATTRITION_VIEW
            for(int i=0;i<6;i++) if(unit_role[p.id(i)]==3) aides|=bit(i);
#endif // ATTRITION_VIEW
            aides&=eligible;
            if(aides && aides!=eligible) {
#ifdef HEALER_SUPPLY_VIEW
                int group=choice<learn>(agent,r,ep,BRANCH_ID+6+(p.level()>=3),-1);
#else // HEALER_SUPPLY_VIEW
#ifdef FIELD_XP_VIEW
                // Learn separate priorities before and after the first
                // leadership increase. The native factions have six forks at most.
                int group=choice<learn>(agent,r,ep,BRANCH_ID+6+(p.level()>=3),-1);
#else // FIELD_XP_VIEW
                int group=choice<learn>(agent,r,ep,BRANCH_ID+6,-1);
#endif // FIELD_XP_VIEW
#endif // HEALER_SUPPLY_VIEW
                if(ep.capped()) return;
                eligible=group?aides:(eligible&~aides);
            }
#endif // RECOVERY_VIEW
#ifdef PROVISION_VIEW
            forms=pending_students(p);
#else // PROVISION_VIEW
            for(int i=0;i<6;i++) if(next_build0[p.id(i)]) forms|=bit(i);
#endif // PROVISION_VIEW
            forms&=eligible;
            if(forms && forms!=eligible) {
                int group=choice<learn>(agent,r,ep,BRANCH_ID+24,-1);
                if(ep.capped()) return;
                eligible=group?(eligible&~forms):forms;
            }
            int slot=choice<learn>(agent,r,ep,TRAINER_ID+eligible+64*int(!(eligible&forms)),-1);
#else // STUDY_VIEW
            int slot=choice<learn>(agent,r,ep,TRAINER_ID+menu.lessons,-1);
#endif // STUDY_VIEW
#endif // TEMPO_VIEW
#ifdef PROGRESS_VIEW
            int amount=lesson_amount(p,slot);
#ifdef QUEST_VIEW
            // Only initial training XP earns a small, bounded bonus.
            int credit=min(amount,max(0,600-ep.m[M_training_xp]));
#ifdef SIEGE_VIEW
            // Lessons cannot supply the last XP point. Reward only XP actually
            // purchased for a pending change of form, never a numeric rank.
#ifdef PROVISION_VIEW
#ifdef SUSTAIN_VIEW
            if(growing(p.id(slot)) && unit_level[p.id(slot)]>=3) credit+=6*amount;
#else // SUSTAIN_VIEW
            if(next_build0[p.id(slot)] && unit_level[p.id(slot)]>=3) credit+=6*amount;
#endif // SUSTAIN_VIEW
#else // PROVISION_VIEW
            if(next_build0[p.id(slot)]) credit+=2*amount;
#endif // PROVISION_VIEW
#ifdef READY_VIEW
            // Prefer a lesson that advances a high-tier form. The last point
            // and the promotion itself still require a won battle.
            if(next_build0[p.id(slot)] && unit_level[p.id(slot)]>=3) credit+=6*amount;
#endif // READY_VIEW
#endif // SIEGE_VIEW
#ifdef BALANCED_VIEW
            // Training may bridge a late XP gap. Avoid subsidising a long
            // opening that spends most of the game at the camp.
            if(lesson(p,ep,slot) && learn) agent.reward(ep.victories<12 ? min(64,credit/16) : credit/4);
#else // BALANCED_VIEW
            if(lesson(p,ep,slot) && learn) agent.reward(credit/4);
#endif // BALANCED_VIEW
#else // QUEST_VIEW
            if(lesson(p,ep,slot) && learn) agent.reward(min(160,amount/2));
#endif // QUEST_VIEW
#else // PROGRESS_VIEW
            lesson(p,ep,slot);
#endif // PROGRESS_VIEW
        } else if(a==7 && menu.trade) {
            int ctx=(p.gold>=800)+2*(p.level()>=5);
            int j=select_bottle<learn,true>(agent,r,ep,menu.trade,ctx);
            if(j<0) return;
#ifdef PROGRESS_VIEW
#ifdef SUPPLY_VIEW
            // The merchant has finite stock. No reward for repeat visits.
#ifdef MASTERY_VIEW
#ifdef SUSTAIN_VIEW
            if(buy(p,ep,j) && learn)
                agent.reward(12+shop_price[j]/10+640*(shop_item[j]==4)+384*(shop_item[j]==6)+256*(shop_item[j]==10));
#else // SUSTAIN_VIEW
            if(buy(p,ep,j) && learn) agent.reward(12+shop_price[j]/10+640*(shop_item[j]==4));
#endif // SUSTAIN_VIEW
#else // MASTERY_VIEW
            if(buy(p,ep,j) && learn) agent.reward(12+shop_price[j]/10+320*(shop_item[j]==4));
#endif // MASTERY_VIEW
#else // SUPPLY_VIEW
            if(buy(p,ep,j) && learn) agent.reward(12+shop_price[j]/10);
#endif // SUPPLY_VIEW
#else // PROGRESS_VIEW
            buy(p,ep,j);
#endif // PROGRESS_VIEW
        } else if(a==7) {
            int casters=0;
            #pragma unroll
#ifdef HEALER_PAIR_VIEW
            // Distinguish zero, one and two healers at every hiring decision.
            for(int i=0;i<6;i++) {
                int k=p.id(i);
                casters+=k && (unit_primary[k]==6 || unit_primary[k]==24);
            }
            int context=(p.load<2?p.load:3*(p.load-1))+min(2,casters);
#else // HEALER_PAIR_VIEW
#ifdef ENDURANCE_VIEW
#ifdef ATTRITION_VIEW
            for(int i=0;i<6;i++) casters+=unit_size[p.id(i)]==2;
#else // ATTRITION_VIEW
            for(int i=0;i<6;i++) casters+=p.id(i) && unit_role[p.id(i)]==3;
#endif // ATTRITION_VIEW
            int context=(p.load<2?p.load:3*(p.load-1))+min(2,casters);
#else // ENDURANCE_VIEW
            for(int i=0;i<6;i++) casters+=unit_line[unit_base[p.id(i)]]==2;
            int context=p.load+6*int(casters>0);
#endif // ENDURANCE_VIEW
#endif // HEALER_PAIR_VIEW
#ifdef ENLISTMENT_VIEW
            // Even a single offer can be declined. End this visit to avoid
            // a free loop and leave every future purchase available.
            int j=choice<learn>(agent,r,ep,HIRE_ID+menu.hires+64*context,-1);
            if(j==6) {++ep.m[M_declined_offers]; return;}
#else // ENLISTMENT_VIEW
            int j=(menu.hires&(menu.hires-1))?choice<learn>(agent,r,ep,HIRE_ID+menu.hires+64*context,-1):first(menu.hires);
#endif // ENLISTMENT_VIEW
#ifdef PROGRESS_VIEW
#ifdef HORIZON_VIEW
#ifdef MARCH_CAMPAIGN
            int places=ep.m[M_hired_places];
            if(enlist(p,ep,j) && learn) agent.reward(256*(ep.m[M_hired_places]-places));
#else
            if(enlist(p,ep,j) && learn) agent.reward(384);
#endif
#else // HORIZON_VIEW
            if(enlist(p,ep,j) && learn) agent.reward(192*unit_size[offer[j]]);
#endif // HORIZON_VIEW
#else // PROGRESS_VIEW
            if(enlist(p,ep,j) && learn) agent.reward(768);
#endif // PROGRESS_VIEW
        } else if(a==6) {
#ifdef DEPTH_VIEW
            // Assign this cost to the command to use a buff itself, before
            // choosing its type and target. Permanent effects are exempt
            // when available, since this menu can serve either purpose.
            if(learn && !ep.near_empire() && !(menu.tonics&P_PERMANENT)) agent.reward(-320);
#endif // DEPTH_VIEW
            int flags=(p.level()>=4)+2*int(p.claw())+4*int(ep.near_boss());
            int kind=select_bottle<learn,false>(agent,r,ep,menu.tonics,flags);
            if(kind<0 || ep.capped()) return;
            int targets=buff_targets(p,kind);
#ifdef SUSTAIN_VIEW
            // Choose a field role, then the recipient.
            int support=0;
#ifdef ATTRITION_VIEW
            for(int i=0;i<6;i++) if(unit_size[p.id(i)]==2) support|=bit(i);
#else // ATTRITION_VIEW
            for(int i=0;i<6;i++) if(unit_role[p.id(i)]==3) support|=bit(i);
#endif // ATTRITION_VIEW
            support&=targets;
            if(support && support!=targets) {
                int group=choice<learn>(agent,r,ep,BRANCH_ID+25+kind,-1);
                if(ep.capped()) return;
                targets=group?support:(targets&~support);
            }
#endif // SUSTAIN_VIEW
            int hint=(targets&bit(p.leader))?p.leader:first(targets);
#ifdef PROGRESS_VIEW
            hint=p.leader;
#else // PROGRESS_VIEW
            if(kind<=1 && ep.near_empire()) {
                #pragma unroll
                for(int i=5;i>=0;i--) if((targets&bit(i)) && priority_ally(p.id(i))) hint=i;
            }
#endif // PROGRESS_VIEW
            int effect=bit(kind);
            int phase=(!kind && ep.near_empire())?8:
                (effect&(P_STRIKING|P_ACCURACY|P_FORTUNE))?5:
                (effect&(P_VIGOR|P_STRENGTH|P_MIGHT|P_TITAN))?6:
                (effect&(P_SPEED|P_SWIFTNESS|P_CELERITY|P_QUICKSILVER))?7:4;
            int slot=slot_choice<learn>(agent,r,ep,targets,hint,phase);
#ifdef STRATEGY_VIEW
            // Temporary effects expire at night, including unused doses.
#ifdef SUPPLY_VIEW
            if(drink(p,ep,kind,slot) && learn && !(effect&P_PERMANENT)) {
                ++ep.unused_doses;
#ifdef SIEGE_VIEW
                // Armour remains legal everywhere. Encourage reserving it for
                // a serious threat instead of drinking it at the merchant.
#ifdef MASTERY_VIEW
                if(!kind && !ep.near_empire()) agent.reward(-192);
#else // MASTERY_VIEW
                if(!kind && !ep.near_empire()) agent.reward(-512);
#endif // MASTERY_VIEW
#endif // SIEGE_VIEW
                agent.reward(-48);
            }
#else // SUPPLY_VIEW
            if(drink(p,ep,kind,slot) && learn && !(effect&P_PERMANENT)) agent.reward(-48);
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
#ifdef HERO_EQUIPMENT
            bool recovering=revive && slot==p.leader && !p.alive();
#endif
            treat(p,ep,a,slot);
#ifdef HERO_EQUIPMENT
            if(recovering && p.alive()) {
                ++ep.m[M_gear_recovered];
                int bonus=p.kit.increased_move(army[2]);
                mp=min(p.moves(),mp+bonus);
                ep.m[M_gear_boot_mp]+=bonus;
            }
#endif
        }
#endif // CUDA_PROFILE
    }
}
