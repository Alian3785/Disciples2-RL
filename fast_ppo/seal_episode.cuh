// S100. A lane owns the entire world. The AI has a separate treasury, fog,
// unit XP and spell book. Its choices never enter the learner trajectory.
    Party reserve,towns[N_TOWNS];
    // Zero denotes the capital in the existing pending_fort queue.
    int post_target[SALT_MOVERS]={},defense_town=-1;
    Sites fought,stationary;
    int mobile[SALT_MOVERS]={},moving=0,pending=0,pending_fort=0;
    int captured=0,defender_armor=0,town_claimed=0,peak_load=0;
    bool defending=false, tower=false, ritual=false, released=false, arrived=false;
    int fired=0,last_progress=0, scrolls=0;
    u64 opened=0;
    u32 goods=salt_stock[0];
    int learned=0,once=0,twice=0,enchantments=0,declined=0,declined_terrain=0;
    u64 damaged[1]={},cursed[1]={},wounds[ENEMY_SITES];
    int debuffs[ENEMY_SITES];
    // Index 0..3 belongs to the four recruited parties. The two garrisons
    // lose their actual units when those are transferred into field armies.
    u64 parties[6], experience[4]={};
    int layouts[6], goal[4]={}, order[SALT_MOVERS];
    int ai_gold=SEAL_CLAN_GOLD,ai_mana[5]={},ai_cast[5]={},ai_reserved[5]={},ai_cities=1<<SEAL_INTHURIC;
    int ai_built=0,ai_known=0,ai_used=0,ai_join=0,ai_dead=0,ai_spent=0,ai_goods=0;
    int rod_at[SALT_MINES]={};
    int bar_at=HOME,bar_hp=0,bar_mp=0,bar_target=-1,bar_hired_day=-1;
    int summoned_days=0,active_magic=0,active_support=0,assisted=0, ai_focus=-1;
    int promises[SALT_MOVERS]={},spell_targeted=0;
    u64 observed=0;
    int visible_bags=0,visible_mines=0,visible_shops=0;
    int dispatch=0,contact_step=0,gymner_damage=0,gymner_hp=1;
    D int mutable_index(int g) const {
        if(g==MIZRAEL) return 4;
        if(g==SEAL_CITY_GUARD) return 5;
        int i=salt_mobile_index[g];
        return i>=0 && i<4?i:-1;
    }
    D u64 roster(int g) const {
        int i=mutable_index(g);
        return i>=0?parties[i]:enemy_id[g];
    }
    D int formation(int g) const {
        int i=mutable_index(g);
        return i>=0?layouts[i]:enemy_slot[g];
    }
    D u64 full_health(int g) const {
        if(mutable_index(g)<0) return enemy_health[g];
        u64 ids=roster(g),out=0;
        #pragma unroll
        for(int i=0;i<6;i++) out|=u64(unit_hp[lane(ids,i)])<<(10*i);
        return out;
    }
    D bool is_clan(int g) const {return g>=0 && (SEAL_CLANS&flag64(g));}
    D bool is_ruin(int g) const {return g>=RUIN_FIRST && g<SEAL_FIRST;}
    D int fort_of(int g) const {
        int i=salt_fort[location(g)]-1;
        if(i==N_TOWNS && !m[M_enemy_capital]) return i;
        if(i>=0 && i<N_TOWNS && !owned(i)) return i;
        return -1;
    }
    D bool protected_site(int g) const {return is_ruin(g) || fort_of(g)>=0;}
    D int defense(int g) const {
        int f=fort_of(g);
        return f<0?0:f==N_TOWNS?EMPIRE_ARMOR:city_rest[town_level(f)];
    }
    // The human map is independent of observed / visible_* (the Clans).
    // chart stores geography. A previously observed stack is NOT a live
    // target once every source of vision has moved away.
    static constexpr int FORT_BIT=N_BAGS+SALT_MINES,SITE_BIT=FORT_BIT+N_TOWNS+1;
    u64 chart[SALT_SIZE]={},notebook=0,post_objects=0,post_groups=0;
    int surveyed=0,posts=0;
    bool eyes=true;
    D bool explored(int at) const {return chart[at/SALT_SIZE]&flag64(at%SALT_SIZE);}
    D bool in_sight(int origin,int at) const {
        return seal_vision[origin*SALT_SIZE+at/SALT_SIZE]&flag64(at%SALT_SIZE);
    }
    D bool sees(int at) const {
        return (seal_post[at]&posts) || (eyes && in_sight(pos,at)) || (bar_hp && in_sight(bar_at,at));
    }
    D bool visible(int g) const {return remaining.has(g) && sees(location(g));}
    D bool near_boss() const {
        return visible(SEAL_GYMNER) && max(abs(location(SEAL_GYMNER)/SALT_SIZE-pos/SALT_SIZE),
                                          abs(location(SEAL_GYMNER)%SALT_SIZE-pos%SALT_SIZE))<=3;
    }
    D int mines_known() const {return int(notebook>>N_BAGS)&((1<<SALT_MINES)-1);}
    D int rod_targets(int side) const {
        int known=side==1?mines_known():visible_mines;
        int vacant=known&~land.excluded_from_planting(side);
        // A visible hostile rod can still be removed on friendly soil.
        // The Clans add these targets with their own vision in clan_choose.
        return side==1?vacant|rods_visible(land.mines()):vacant;
    }
    D void grow_rods(int mask,int side,bool planting=false) {
        if(!mask) return;
        int before=land.mines();
        #pragma unroll 1
        for(int i=0;i<land.rod_count;i++) {
            int j=land.rod_order[i];
            if(mask&bit(j)) land.grow_rod(rod_at[j],side,planting);
        }
        if(side==1) {
            int gained=land.mines()&~before;
            land.rod_mines|=gained;
            m[M_mines_gained]+=__popc(gained);
        } else m[M_clans_stolen_mines]+=__popc(before&~land.mines());
    }
    D bool remove_enemy_rod(int j,int tile,int side) {
        if(unsigned(j)>=SALT_MINES || rod_at[j]!=tile ||
           !((side==1?land.rods:land.ours)&bit(j))) return false;
        // Only the occupied tile authorises removal. Its soil and income
        // stay with their current owner until another front reaches them.
        land.remove_rods(bit(j));
        if(side==1) ++m[M_rods_removed];
        else ++m[M_rod_lost];
        return true;
    }
    D bool plant_rod(int j,int tile,int side) {
        if(unsigned(j)>=SALT_MINES || unsigned(tile)>=NCELLS || !salt_movable[tile] ||
           rod_base[tile]<0 || salt_touch[tile]!=bit(j)) return false;
        int flag=bit(j);
        if(((land.ours|land.rods)&flag) || (land.excluded_from_planting(side)&flag)) return false;
        (side==1?land.ours:land.rods)|=flag;
        land.rod_order[land.rod_count++]=j;
        rod_at[j]=tile;
        grow_rods(flag,side,true);
        return true;
    }
    D bool site_known(int j) const {return notebook&flag64(SITE_BIT+j);}
    D int rods_visible(int mask=~0) const {
        int visible=0;
        #pragma unroll 1
        for(int q=mask&land.rods&mines_known();q;q&=q-1) {
            int j=first(q);
            if(sees(rod_at[j])) visible|=bit(j);
        }
        return visible;
    }
    D u64 armies_visible() const {
        u64 seen=post_groups;
        if(eyes) seen|=seal_v_groups[pos];
        if(bar_hp) seen|=seal_v_groups[bar_at];
        seen&=stationary.lo;
        #pragma unroll 1
        for(int q=moving;q;q&=q-1) {
            int i=first(q);
            if(sees(mobile[i])) seen|=flag64(salt_mover[i]);
        }
        return seen;
    }
    D void observe_objects(u64 objects) {
        // Changes to a bag or a ruin outside our view do not change a menu.
        u64 gone=opened|(((~remaining.lo>>RUIN_FIRST)&((1ull<<SALT_RUINS)-1))<<SITE_BIT);
        notebook=(notebook&~objects)|(objects&~gone);
    }
    D void discover(int source) {
        int start=source>=NCELLS?1:max(1,source/SALT_SIZE-SEAL_SIGHT);
        int end=source>=NCELLS?SALT_SIZE-2:min(SALT_SIZE-2,source/SALT_SIZE+SEAL_SIGHT);
        #pragma unroll 1
        for(int y=start;y<=end;y++) {
            u64 add=seal_vision[source*SALT_SIZE+y]&~chart[y];
            chart[y]|=add;
            surveyed+=__popcll(add);
        }
        observe_objects(seal_v_objects[source]);
    }
    D void sync_posts() {
        int next=1;
        #pragma unroll
        for(int j=0;j<N_TOWNS;++j) if(owned(j)) next|=bit(1+j+N_TOWNS*(town_level(j)>=4));
        if(next==posts) return;
        post_objects=post_groups=0;
        #pragma unroll 1
        for(int q=next;q;q&=q-1) {
            int k=first(q),source=NCELLS+k;
            if(!(posts&bit(k))) discover(source);
            post_objects|=seal_v_objects[source];
            post_groups|=seal_v_groups[source];
        }
        posts=next;
    }
    D void check_gymner() {
        if(!m[M_gymner_seen] && visible(SEAL_GYMNER)) {
            m[M_gymner_seen]=1;
            m[M_gymner_first_day]=nights+1;
        }
    }
    D void refresh_sight(const Party &p) {
        if(!eyes && p.alive()) discover(pos);
        eyes=p.alive();
        sync_posts();
        observe_objects(post_objects|(eyes?seal_v_objects[pos]:0ull)|(bar_hp?seal_v_objects[bar_at]:0ull));
        check_gymner();
    }
#ifdef RECORD_MARCH
    D void record_sight(u64 *x) const {
        x[60]=armies_visible();
        x[61]=notebook;
        x[62]=posts|(u64(eyes)<<8)|(u64(surveyed)<<16)|(u64(rods_visible())<<32);
        for(int y=0;y<SALT_SIZE;++y) x[66+y]=chart[y];
    }
    D void seal_record(u64 *x,const Party &p,int g) const {
        record_sight(x);
        // Navigation decisions reuse 63..65 for their own context. For
        // world events keep the city currently managed or under attack.
        int f=defense_town>=0?defense_town:city();
        if(f>=0) {
            x[63]=f+1;
            x[64]=x[65]=0;
            for(int j=0;j<6;j++) {
                x[64]=put(x[64],j,towns[f].id(j),10);
                x[65]=put(x[65],j,towns[f].life(j),10);
            }
        } else x[63]=0;
        x[19]=land.mines()|(u64(levels)<<16)|(u64(temple)<<40)|(u64(captured)<<41);
        x[29]=opened;
        x[30]=fired|(u64(ritual)<<12)|(u64(arrived)<<13)|(u64(released)<<14)|
              (u64(defending)<<15)|(u64(defender_armor)<<16)|(u64(ai_cities)<<24)|(u64(moving)<<32);
        x[31]=reserve.hp.lo;
        x[32]=reserve.hp.hi;
        x[33]=p.skills|(u64(learned)<<32);
        for(int i=0;i<SALT_MOVERS;i++) x[34+i/4]=put(x[34+i/4],i%4,mobile[i],16);
        x[38]=reserve.units.lo; x[39]=reserve.units.hi;
        x[40]=land.enemy_mines()|(u64(land.rods)<<10)|(u64(ai_gold)<<20)|(u64(ai_built)<<40)|(u64(ai_known)<<44);
        x[41]=ai_mana[0]|(u64(ai_mana[2])<<16)|(u64(ai_mana[3])<<32)|(u64(scrolls)<<48);
        x[42]=ai_join|(u64(ai_dead)<<8)|(u64(m[M_clans_wins])<<24)|(u64(m[M_clans_rods])<<40);
        for(int i=0;i<4;i++) {
            x[43+i]=parties[i];
            x[47+i]=remaining.has(salt_mover[i])?health(salt_mover[i]):0;
        }
        x[51]=health(SEAL_GYMNER);
        x[52]=unsigned(g)<CAMPS?roster(g):0;
        x[53]=unsigned(g)<CAMPS?formation(g):0;
        x[54]=unsigned(g)<CAMPS && remaining.has(g)?health(g):0;
        x[55]=observed;
        x[56]=bar_at|(u64(bar_hp)<<12)|(u64(bar_mp)<<22)|(u64(bar_target+1)<<28)|
              (u64(land.ours)<<32)|(u64(land.rods)<<44);
        for(int j=0;j<SALT_MINES;j++) x[57+j/4]=put(x[57+j/4],j%4,rod_at[j],16);
    }
#endif
