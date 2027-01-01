// Inside Episode. Keep one persistent inventory, formation, health, XP,
// remaining movement and set of learned skills per controlled field stack.
    Territory land;
    Party heroes[SG_PARTIES];
    int mp[SG_PARTIES]={}, peak[SG_PARTIES]={}, rest_mask=0, selected=0;
    int pos=HOME, levels=START_LEVELS, town_offers=0, peak_load=0, mana[5]={};
    int learned=0, once=0, twice=0, enchantments=0, declined=0, declined_terrain=0;
    SG_FN void area_cast(int g,int spell);
    u64 area_dead[SG_WORDS]={};
    int ai_spell=0;
    int defender_armor=0,focus=-1,versus=-1,travelled=0;
    bool temple=false,tower=false,defending=false,automatic=false;
#ifdef SAGA_GROWTH
    // One ledger unit per earned XP. Promotion and skill credits use the same scale.
    // Keep it outside the clipped 12-bit battle reward and the joint action.
    u32 *duke_rewards=nullptr;
    int reward_stride=0;
    // The host changes the rate only between complete on-policy batches.
    D int duke_unit() const {return sg_growth_boost[0]?SG_XP_UNIT:SG_OPENING_UNIT;}
    D void duke_credit(const Party &p,int slot,int xp,int levels,int ranks,bool lesson=false) {
        if(automatic || defending || p.identity!=SG_DUKE || slot!=p.leader) return;
        m[M_duke_xp_gained]+=xp;
        if(lesson) m[M_duke_training_xp]+=xp;
        m[M_duke_level_gains]+=levels;
        m[M_duke_leadership_gains]+=ranks;
        if(!duke_rewards) return;
        int j=moves+tactics-1;
        if(unsigned(j)>=TRAJECTORY) {++m[M_illegal];return;}
        duke_rewards[j*reward_stride]+=xp+duke_unit()*(SG_LEVEL_PAY*levels+SG_RANK_PAY*ranks);
    }
    // The terminal bonus uses this mission's credited XP, even across promotions.
    // The ledger also contains ranks and levels, which must not be paid twice.
    D float duke_reward(u32 units,bool last) const {
        if(!sg_growth_boost[0]) return float(units)*(1.f/SG_OPENING_UNIT);
        return float(units)*(1.f/SG_XP_UNIT)+(last && clear?SG_XP_WIN*m[M_duke_xp_gained]:0);
    }
#endif // SAGA_GROWTH
    int bar_at=-1,bar_hp=0,bar_mp=0,bar_hired_day=-1;
    int stage=0,posts=0,big_posts=0,claimed=0,closed=0;
    int enabled=SG_KNOWN,fired=0,got_fort=0,terminal=0,actor=-1;
#ifdef TOWN_FOCUS
    // 0,4,5 charted gates; 1..3 simultaneous control; 6..8 approach;
    // 9..11 first occupation by name; 12..14 one uninterrupted defence.
#ifdef TOWN_FINISH
    // 15..19: third gate approached with the first two towns still held.
    int achieved[20]={},bonus[20]={},nearest=255;
#else // TOWN_FINISH
    int achieved[15]={},bonus[15]={},nearest=255;
#endif // TOWN_FINISH
    int held_since[3]={};
#else // TOWN_FOCUS
#ifdef SIMPLER_CAPITAL
    // 0 ready, 1/3/5 damage, 2 sight, 4 personal battle, 6..9 approach,
    // 10..14 first formation with one through five promoted incubi.
    static constexpr int capital_marks=15;
    int achieved[capital_marks]={},bonus[capital_marks]={},nearest=255;
    D bool assault_ready() const {return m[M_duke_direct]>=SG_PERSONAL_WINS;}
#else // SIMPLER_CAPITAL
    int achieved[6]={},bonus[6]={},nearest=255;
#endif // SIMPLER_CAPITAL
#endif // TOWN_FOCUS
#ifdef SALT_EXPLORATION
    int salt_phase=-1,salt_best=255,salt_active=0;
#endif // SALT_EXPLORATION
#ifdef SALT_CLEARING
    int salt_cleared=0,salt_last_win=0;
#endif // SALT_CLEARING
    // Continuous map state. Unused wave slots have at=-1 until activated.
    short at[CAMPS],target[CAMPS];
    // Every moved or newly spawned stack stays eligible for the exact
    // tests even outside the mask of its original scenario coordinates.
    u64 shifted[SG_WORDS]={};
    D u64 near_start(int tile,int radius,int w) const {
        if(radius>10 || tile<0) {
            if(w==SG_WORDS-1 && (CAMPS&63)) return flag64(CAMPS&63)-1;
            return ~0ull;
        }
        int which=radius<=2 ? 0 : radius<=6 ? 1 : 2;
        return sg_base_near[(which*NCELLS+tile)*SG_WORDS+w];
    }
    D u64 visible_candidates(int w) const {
        u64 candidates=shifted[w];
        if(bar_hp) candidates|=near_start(bar_at,5,w);
        for(int i=0;i<SG_PARTIES;i++) {
            int g=sg_control[i];
            if(control(g)) candidates|=near_start(at[g],heroes[i].sight(),w);
        }
        for(int q=posts;q;q&=q-1) {
            int f=first(q);
            candidates|=sg_base_posts[2*f*SG_WORDS+w];
        }
        for(int q=big_posts;q;q&=q-1) {
            int f=first(q);
            candidates|=sg_base_posts[(2*f+1)*SG_WORDS+w];
        }
        return candidates;
    }
    sg_byte side[CAMPS],order[CAMPS],occ[NCELLS]={};
    u64 life[CAMPS],troops[CAMPS];
    int formation_bits[CAMPS],debuffs[CAMPS];
    u64 cursed[SG_WORDS]={}, movers[SG_WORDS]={}, hurt[SG_WORDS]={};
    u64 defeated[SG_WORDS]={}, inert[SG_WORDS]={}, looted[SG_WORDS]={};
    u64 chart[2*SALT_SIZE]={};
    u32 picked[3]={};
    sg_byte sold[SG_GOODS+1]={};
    int ai_gold[5]={},ai_mana[5]={},craft[5]={},studied[5]={};
    u32 ai_mines[5]={};
    sg_word army_xp[CAMPS*6]={};
    int pending[16],pending_target[16],queue=0;
    int scenarios=0,ai_cast_today=0;
    short roam[CAMPS];
    int passed[CAMPS]={};
    D bool capped() const {return moves+tactics>=TRAJECTORY;}
    D bool done() const {return lost || clear || capped();}
    D int day() const {return nights+1;}
    D void fail(int reason) {if(!clear && !lost) {lost=1;terminal=reason;}}
    D void mark(int i,int amount) {
        if(!achieved[i]) {
            achieved[i]=max(1,moves+tactics);
            bonus[i]=amount;
            ++m[M_completed_bonus];
        }
    }
    D bool scripted_combat() const {return automatic || (defending && focus<0);}
    D int auto_action(int s) const {
        // AI-only combats use the same legal tactical menu. No entries in
        // the learner's trajectory, no map orders chosen on its behalf.
        int mask=legal[s];
        return first(mask);
    }
    D int dist(int goal,int tile) const {
        if(goal<0 || tile<0) return 255;
        return goal<NCELLS?sg_dist[(stage*NCELLS+goal)*NCELLS+tile]:
                   sg_routes[(stage*SG_ROUTES+goal-NCELLS)*NCELLS+tile];
    }
    D int walk(int tile) const {return sg_walk[stage*NCELLS+tile];}
    D int town_level(int i) const {return (levels>>(3*i))&7;}
    D int owner(int f) const {return side[SG_FIELDS+f];}
    D int city() const {return max(-1,int(sg_fort[pos])-1-SG_CAPS);}
    D bool owned(int i) const {return i>=0 && i<N_TOWNS && owner(i+SG_CAPS)==1;}
    D bool settlement() const {return sg_fort[pos] && owner(sg_fort[pos]-1)==1;}
#ifdef TRADE_TRAIN
    D bool near_empire() const {return false;}
#else // TRADE_TRAIN
    D bool near_empire() const {return sg_gap(pos,EMPIRE_GATE)<=3;}
#endif // TRADE_TRAIN
    D bool near_boss() const {return visible(SG_OBJECTIVE);}
    D void credit(Party &p,int gold) {
        int total=p.gold+gold;
        p.gold=min(MAX_RESOURCE,total);
        m[M_gold_overflow]+=total-p.gold;
    }
    D int fort(int g) const {
        if(g>=SG_FIELDS && g<RUIN_FIRST) return g-SG_FIELDS;
        int f=at[g]>=0?int(sg_fort[at[g]])-1:-1;
        return f>=0 && owner(f)==side[g]?f:-1;
    }
    D int armor(int f) const {
        return f<0?0:f<SG_CAPS?50:city_rest[town_level(f-SG_CAPS)];
    }
    D int defense(int g) const {return armor(fort(g));}
    D bool protected_site(int g) const {return (g>=SG_FIELDS && g<SG_FIRST) || fort(g)>=0;}
    D int mutable_index(int g) const {return g;}
    D u64 roster(int g) const {return troops[g];}
    D int formation(int g) const {return formation_bits[g];}
    D u64 health(int g) const {return life[g];}
    D void set_health(int g,u64 h) {
        life[g]=h;
        if(h) hurt[g>>6]|=flag64(g&63);
        else hurt[g>>6]&=~flag64(g&63);
    }
    D int curse(int g) const {return (cursed[g>>6]&flag64(g&63))?debuffs[g]:0;}
    D bool frozen(int g) const {return (curse(g)&SG_FREEZE)!=0;}
    D bool exists(int g) const {return g>=0 && at[g]>=0;}
    D bool still(int g) const {return inert[g>>6]&flag64(g&63);}
    D bool control(int g) const {return exists(g) && side[g]==1 && sg_slot(g)>=0;}
    D bool hostile(int g,int faction) const {
#ifdef SIMPLER_CAPITAL
        if(faction==1 && g==MIZRAEL && !assault_ready()) return false;
#endif // SIMPLER_CAPITAL
        return exists(g) && !still(g) && side[g]!=faction && !(SG_MISSION==4 && g==SG_OBJECTIVE);
    }
    D void scout_mines(int g,int tile) {
        if(side[g]>1 && tile>=0)
            ai_mines[side[g]]|=sg_mine_view[sg_data(g,5)*NCELLS+tile];
    }
    D void moveable(int g) {
        u64 key=flag64(g&63);
        if(exists(g) && !still(g) && side[g]!=1 && order[g]!=2 && sg_data(g,4)>0)
            movers[g>>6]|=key;
        else movers[g>>6]&=~key;
    }
    D void place(int g,int tile) {
        if(tile<0) shifted[g>>6]&=~flag64(g&63);
        else shifted[g>>6]|=flag64(g&63);
        if(g<SG_FIELDS || g>=SG_FIRST) {
            if(at[g]>=0 && occ[at[g]]==g+1) occ[at[g]]=0;
            if(tile>=0) {occ[tile]=g+1;scout_mines(g,tile);}
        }
        at[g]=tile;
        if(sg_slot(g)==selected) pos=tile<0?HOME:tile;
    }
    D int field(int tile) const {return int(occ[tile])-1;}
    D int ahead(int tile,int faction) const {
        int g=field(tile);
        if(g>=0) return hostile(g,faction)?g:-1;
        int f=sg_fort[tile]-1;
        return f>=0 && owner(f)!=faction && exists(SG_FIELDS+f)?SG_FIELDS+f:-1;
    }
    D void sync_posts() {
        posts=big_posts=0;
        #pragma unroll 1
        for(int f=0;f<SG_FORTS;f++) if(owner(f)==1) {
            posts|=bit(f);
            if(f<SG_CAPS || town_level(f-SG_CAPS)>=3) big_posts|=bit(f);
        } else if(owner(f)>1)
            ai_mines[owner(f)]|=sg_fort_mines[2*f+int(f>=SG_CAPS && town_level(f-SG_CAPS)>=3)];
    }
    D bool scouted(int tile) const {
        if(tile<0) return false;
        int x=tile%SALT_SIZE;
        return chart[2*(tile/SALT_SIZE)+(x>>6)]&flag64(x&63);
    }
    D bool sees(int tile) const {
        if(tile<0) return false;
        if((sg_watch[2*tile]&posts) || (sg_watch[2*tile+1]&big_posts)) return true;
        if(bar_hp && sg_sees(bar_at,tile,5)) return true;
        #pragma unroll 1
        for(int i=0;i<SG_PARTIES;i++) {
            int g=sg_control[i];
            if(control(g) && sg_sees(at[g],tile,heroes[i].sight())) return true;
        }
        return false;
    }
    D bool visible(int g) const {return exists(g) && sees(at[g]);}
    SG_FN void discover(int tile,int radius,bool corners=false) {
        int y=tile/SALT_SIZE,x=tile%SALT_SIZE;
        for(int r=max(1,y-radius);r<=min(y+radius,SALT_SIZE-2);r++) {
            int d=radius-int(!corners && radius>0 && abs(r-y)==radius);
            int l=max(1,x-d),h=min(SALT_SIZE-2,x+d);
            for(int w=l>>6;w<=h>>6;w++) {
                u64 add=(~0ull<<(max(l,w*64)&63)) & (~0ull>>(63-(min(h,w*64+63)&63)));
                u64 &v=chart[2*r+w];
                m[M_explored]+=__popcll(add&~v);
                v|=add;
            }
        }
    }
    D void enqueue(int target_g,int ag) {
        if(queue<16) {pending[queue]=target_g;pending_target[queue++]=ag;}
        else ++m[M_illegal];
    }
