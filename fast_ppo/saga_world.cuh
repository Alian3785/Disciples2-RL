// Ownership of buildings, gold, spell research and the daily cast limit
// belongs to a faction. Heroes carry their own items, XP, buffs and wounds.
D void sg_economy(Party &p,const Party &bank) {
    p.gold=bank.gold;p.built=bank.built;p.lines=bank.lines;p.shrine=bank.shrine;
    p.melee=bank.melee;p.caster=bank.caster;p.spire=bank.spire;p.pit=bank.pit;
}
D void sg_sync(Episode &ep) {
    Party &p=ep.heroes[ep.selected];
    p.casting=ep.enchantments;
    ep.peak[ep.selected]=ep.peak_load;
    if(ep.selected) sg_economy(ep.heroes[0],p);
}
D void sg_select(Episode &ep,int i) {
    sg_sync(ep);
    Party &p=ep.heroes[i];
    if(i) sg_economy(p,ep.heroes[0]);
    ep.pos=ep.at[sg_control[i]];
    if(ep.pos<0) ep.pos=HOME;
    ep.selected=i;
    ep.enchantments=p.casting;
    ep.peak_load=ep.peak[i];
}
D int sg_lane(const Episode &ep,int g,int j) {return (ep.formation(g)>>(4*j))&15;}
SG_FN void sg_unpack(Party &p,const Episode &ep,int g) {
    p.units=Six{};p.hp=Six{};
    p.skills=0;p.identity=g;p.inv=p.more=p.hands=p.carried=0;
    p.leader=max(0,sg_data(g,7));
    p.load=0;
    #pragma unroll 1
    for(int j=0;j<6;j++) {
        int k=lane(ep.roster(g),j);
        if(k) {
            int s=sg_lane(ep,g,j);
            p.place(s,k,lane(ep.health(g),j),ep.army_xp[g*6+j]);
            if(s!=p.leader) p.load+=unit_size[k];
        }
    }
}
SG_FN void sg_pack(Episode &ep,int g,const Party &p) {
    // Preserve native lane indices. Uther's extended HP uses lane two.
    u64 hp=0;
    #pragma unroll 1
    for(int j=0;j<6;j++) if(lane(ep.roster(g),j)) hp=put(hp,j,p.life(sg_lane(ep,g,j)),10);
    ep.set_health(g,hp);
}
SG_FN void sg_compact(Episode &ep,int g,const Party &p) {
    // A named hero may temporarily leave the player. Keep their exact Party
    // for the hand-back, using the closest compact form only in AI combat.
    u64 hp=0,ids=0;
    int slots=0,j=0;
    for(int s=0;s<6;s++) if(p.id(s)) {
        int k=p.id(s),raw=k<SG_COMPACT?k:unit_base[k];
        ids=put(ids,j,raw,10);
        hp=put(hp,j,min(p.life(s),unit_hp[raw]),10);
        slots|=s<<(j*4);++j;
    }
    ep.troops[g]=ids;ep.formation_bits[g]=slots;
    ep.set_health(g,hp);
}
SG_FN void sg_treasure(Party &p,Episode &ep,int item,int &mp,int charges=-1) {
    if(item<0) return;
    int source=sg_loot[item*26],keys=sg_loot[item*26+1];
    if(keys&1) {ep.m[M_key_found]=1;ep.mark(1,135);}
    p.quest|=keys;
    if(source>=0) {
        receive_items(p,ep,source,mp);
#ifdef BATTLE_TOOLS
        if(charges>=0) {
            int id=gear_loot[gear_offsets[source]];
            if(id<0) {
                int i=-1-id;
                while(p.kit.left(i)>charges) p.kit.spend(i);
            }
        }
#endif
    }
    #pragma unroll 1
    for(int i=0;i<24;i++) {
        int n=sg_loot[26*item+2+i];
        for(int j=0;j<n;j++) p.receive(i);
    }
    ++ep.m[M_loot];
    ep.record(p,58,item,source);
}
// Stores belong to the settlement. Empty them once, into the party
// actually taking possession, even if a different hero is selected.
SG_FN void sg_collect_post(Episode &ep,int f,int g) {
    if(ep.owner(f)!=1 || (ep.got_fort&bit(f)) || !ep.control(g)) return;
    ep.got_fort|=bit(f);
    int i=sg_slot(g);
    sg_treasure(ep.heroes[i],ep,sg_ftreasure[f],ep.mp[i]);
}
SG_FN void sg_collect(Party &p,Episode &ep,int &mp) {
    for(int w=0;w<(N_BAGS+31)/32;w++) {
        u32 q=sg_bags[ep.pos*3+w]&~ep.picked[w];
        ep.picked[w]|=q;
        for(;q;q&=q-1) {
            int j=32*w+first(q);
            sg_treasure(p,ep,sg_drop[j],mp);
            ep.record(p,88,j,ep.pos);
        }
    }
}
D void sg_survey_fort(Episode &ep,int f) {
    if(ep.owner(f)!=1) return;
    int radius=f<SG_CAPS?6:5+int(ep.town_level(f-SG_CAPS)>=3);
#ifdef TRADE_TRAIN
    int d=2; // The only fort on this map is 3x3.
#else // TRADE_TRAIN
    int d=f<SG_CAPS?4:3;
#endif // TRADE_TRAIN
    int top=sg_ftop[f];
    for(int k=0;k<4;k++) ep.discover(top+(k&1)*d+(k>>1)*d*SALT_SIZE,radius);
}
D void sg_look(Episode &ep,int i) {
    int g=sg_control[i];
    if(ep.control(g)) ep.discover(ep.at[g],ep.heroes[i].sight());
}
SG_FN void sg_reveal(Episode &ep) {
    ep.sync_posts();
    #pragma unroll 1
    for(int f=0;f<SG_FORTS;f++) sg_survey_fort(ep,f);
    for(int i=0;i<SG_PARTIES;i++) sg_look(ep,i);
}
D int sg_stride(const Party &p,int spells,int tile) {
    bool alive=p.alive();
    int wood=(p.forestwalk() || (alive && p.kit.faster(T_FOREST)) || (spells&FOREST_SPELLS))?1:0;
    int water=((alive && p.kit.faster(T_WATER)) || (spells&WATER_SPELLS))?2:0;
    int profile=(alive && p.flying)?0:1+4*int(!alive)+wood+water;
    return tile_cost[profile*4+travel_terrain[tile]];
}
SG_FN void sg_start_game(Episode &ep) {
    #pragma unroll 1
    for(int g=0;g<CAMPS;g++) {
        ep.roam[g]=-1;
        ep.side[g]=sg_data(g,1);
        ep.order[g]=sg_data(g,2);
        ep.target[g]=sg_data(g,3);
        ep.life[g]=sg_hp[g];
        ep.troops[g]=sg_data(g,14)?enemy_id[g]:0;
        ep.formation_bits[g]=enemy_slot[g];
        for(int j=0;j<6;j++) ep.army_xp[g*6+j]=sg_xp[g*6+j];
        int tile=(g<SG_FIRST && ep.life[g])?sg_data(g,0):-1;
#ifdef NO_AI_PLANTERS
        // Keep scenario IDs and their event targets intact. A missing
        // field stack occupies no tile and is not recorded as defeated.
        if(g<SG_FIELDS && ep.side[g]>=2 && sg_planter[g]) tile=-1;
#endif // NO_AI_PLANTERS
        ep.at[g]=tile;
        if(g<SG_FIELDS && tile>=0) {ep.occ[tile]=g+1;ep.scout_mines(g,tile);}
        if(SG_MISSION==7 && sg_idle[g]) ep.inert[g>>6]|=flag64(g&63);
        ep.moveable(g);
    }
    for(int faction=0;faction<5;faction++) ep.ai_gold[faction]=sg_startgold[faction];
#ifdef SIMPLER_TIMES
    ep.mana[MAIN_POOL]=SG_START_MANA;
    ep.ai_mana[2]=SG_EMPIRE_MANA;
#endif // SIMPLER_TIMES
    #pragma unroll 1
    for(int i=0;i<SG_PARTIES;i++) {
        int g=sg_control[i];
        Party &p=ep.heroes[i];
        sg_unpack(p,ep,g);
        p.gold=SALT_GOLD;
        p.eyes=sg_data(g,5);p.base_move=sg_data(g,4);
        p.flying=sg_data(g,8);
        p.skills=p.initial_skills=sg_initial_skill[i];
        // The Duke starts the campaign with one skill. Each selected
        // promotion, including a further Leadership rank, sets one bit.
        // A winning battle can end the map before the next skill menu.
        // Scripted allies instead keep their own scenario baseline.
        p.skill_floor=i?p.level():min(p.level(),__popc(p.initial_skills));
        p.leadership_base=max(0,sg_data(g,6)-unit_size[p.id(p.leader)]);
        if(p.knows(SK_TOUGHNESS)) p.hp.set(p.leader,p.maximum(p.leader));
        ep.peak[i]=p.load;
        ep.mp[i]=p.moves();
    }
    ep.peak_load=ep.peak[0];
    ep.pos=ep.at[SG_DUKE];
    sg_reveal(ep);
    ep.note(0,SG_DUKE,SG_MISSION,1); // Land-based rod rules.
    for(int j=0;j<SG_HEIRLOOMS;j++)
        sg_treasure(ep.heroes[0],ep,sg_heirlooms[2*j],ep.mp[0],sg_heirlooms[2*j+1]);
    sg_collect_post(ep,SG_HOME,SG_DUKE);
    ep.m[M_loot]=0;
}
template<bool learn>
D void sg_opening_skills(Episode &ep,Agent &agent,Random &r) {
    Party &duke=ep.heroes[0];
    if(duke.skill_level()<duke.level())
        choose_skills<learn>(duke,agent,r,ep,ep.mp[0]);
}
SG_FN void sg_income(Episode &ep) {
    u32 before=ep.land.our_mines();
    for(int f=0;f<SG_FORTS;f++) if(ep.owner(f))
        ep.land.grow(f,f<SG_CAPS?CAPITAL_GROWTH:city_quota[ep.town_level(f-SG_CAPS)],ep.owner(f),ep.stage);
    ep.land.grow_rods(ep.stage);
    int after=0,income[6]={};
    for(int t=0;t<6;t++) income[t]=capital_income[t];
    for(int j=0;j<SALT_MINES;j++) {
        int k=ep.land.mine(j),t=sg_resource[j];
        if(k==1) {
            after|=bit(j);income[t]+=MINE_INCOME;
            if(t==0) ep.m[M_mine_gold]+=MINE_INCOME;
        } else if(k>1) {
            if(t) ep.ai_mana[k]+=MINE_INCOME;
            else ep.ai_gold[k]+=MINE_INCOME;
        }
    }
    ep.m[M_rod_income]+=MINE_INCOME*__popc(ep.land.rod_mines);
    ep.m[M_mines_gained]+=__popc(after&~before);
    ep.m[M_mines_lost]+=__popc(before&~after);
    ep.m[M_gold_income]+=income[0];
    ep.credit(ep.heroes[0],income[0]);
    for(int t=0;t<5;t++) {
        ep.m[M_credited_mana_infernal+t]+=min(income[t+1],MAX_RESOURCE-ep.mana[t]);
        ep.mana[t]=min(MAX_RESOURCE,ep.mana[t]+income[t+1]);
    }
    for(int f=0;f<SG_CAPS;f++) if(ep.owner(f)>1) {
        int side=ep.owner(f);
        ep.ai_gold[side]=min(MAX_RESOURCE,ep.ai_gold[side]+capital_income[0]);
        ep.ai_mana[side]=min(MAX_RESOURCE,ep.ai_mana[side]+capital_income[MAIN_POOL+1]);
    }
}

SG_FN void sg_restore(Episode &ep) {
    for(int w=0;w<SG_WORDS;w++) {
        for(u64 bits=ep.hurt[w];bits;bits&=bits-1) {
            int g=w*64+__ffsll(bits)-1;
            if(!ep.exists(g) || ep.control(g)) continue;
            int f=ep.fort(g);
            int pct=f<0?10*(ep.land.owner(ep.at[g])==ep.side[g]):f<SG_CAPS?35:ep.armor(f);
            if(SG_WARRIORS&bit(ep.side[g])) pct+=WARRIOR_REGEN;
            u64 h=ep.health(g),before=h;
            bool full=true;
            #pragma unroll 1
            for(int j=0;j<6;j++) if(lane(h,j)) {
                int k=lane(ep.roster(g),j),cap=unit_hp[k];
                int regen=g>=RUIN_FIRST && g<SG_FIRST?20:pct+unit_regen[k];
#ifdef SIMPLER_TIMES
                // Default's blue dragon heals on the next dawn, even on foreign land.
                if(SG_OBJECTIVE==DRAGONS && g==DRAGONS) regen=100;
#endif // SIMPLER_TIMES
                int next=min(cap,lane(h,j)+cap*regen/100);
                h=put(h,j,next,10);
                full&=next==cap;
            }
            ep.life[g]=h;
            if(h!=before) ep.note(68,g);
            if(full) ep.hurt[w]&=~flag64(g&63);
        }
    }
}
SG_FN void Episode::area_cast(int center,int spell) {
    int radius=sg_area[spell],spot=at[center];
    int kind=spell_kind[spell],amount=spell_amount[spell];
    for(int r=max(1,spot/SALT_SIZE-radius);r<=min(SALT_SIZE-2,spot/SALT_SIZE+radius);r++)
    for(int c=max(1,spot%SALT_SIZE-radius);c<=min(SALT_SIZE-2,spot%SALT_SIZE+radius);c++) {
        int g=field(r*SALT_SIZE+c);
        if(g==center || !hostile(g,1) || protected_site(g)) continue;
        u64 hp=health(g);
        if(kind==SPELL_DAMAGE) {
            #pragma unroll 1
            for(int j=0;j<6;j++) if(lane(hp,j)) {
                int k=lane(roster(g),j);
                if((unit_immune[k]|unit_ward[k])&spell_element[spell]) continue;
                int loss=min(lane(hp,j),amount);
                hp=put(hp,j,lane(hp,j)-loss,10);
                m[M_spell_damage]+=loss;
            }
            set_health(g,hp);
            if(!hp) {
                area_dead[g>>6]|=flag64(g&63);
                ++m[M_spell_kills];
            }
        } else if(kind==SPELL_DEBUFF) {
            debuffs[g]=curse(g)|bit(spell);
            cursed[g>>6]|=flag64(g&63);
        }
        ++m[M_area_hits];
        note(69,g,spell);
    }
}
// Low nibble follows MOVES, high nibble minimises the walking fee.
D int sg_next_step(const Episode &ep,int target,int tile,bool foot) {
    int pair=sg_walk_next[(ep.stage*(NCELLS+SG_ROUTES)+target)*NCELLS+tile];
    return (pair>>(foot?4:0))&15;
}
D bool sg_leader_alive(const Episode &ep,int g) {
    if(ep.control(g)) return ep.heroes[sg_slot(g)].alive();
    int slot=sg_data(g,7);
    if(slot<0) return true; // No appointed leader, e.g. a roaming monster.
    #pragma unroll
    for(int j=0;j<6;j++) if(sg_lane(ep,g,j)==slot && lane(ep.health(g),j)) return true;
    return false;
}
D int sg_chief_race(const Episode &ep,int g) {
    if(g<0) return 5;
    if(ep.control(g)) {
        const Party &p=ep.heroes[sg_slot(g)];
        return unit_subrace[p.id(p.leader)];
    }
    #pragma unroll
    for(int j=0;j<6;j++) if(sg_lane(ep,g,j)==sg_data(g,7) && lane(ep.roster(g),j))
        return unit_subrace[lane(ep.roster(g),j)];
    return 5;
}
D bool sg_projects(const Episode &ep,int mover,int g) {
    // The exception is for a homogeneous non-neutral group, not just its leader.
    int race=sg_chief_race(ep,mover);
    if(race==5) return true;
    if(ep.control(g)) {
        const Party &p=ep.heroes[sg_slot(g)];
        #pragma unroll 1
        for(int i=0;i<6;i++) if(p.life(i) && unit_subrace[p.id(i)]!=race) return true;
    } else {
        #pragma unroll 1
        for(int j=0;j<6;j++) if(lane(ep.health(g),j) && unit_subrace[lane(ep.roster(g),j)]!=race) return true;
    }
    return false;
}
D int sg_entry_enemy(const Episode &ep,int mover,int dest,int faction,bool visible_only=false) {
    if(sg_fort[dest]) return -1;
    // One-cell map border. delta[] is ordered NW, N, NE, W, E, SW, S, SE.
    #pragma unroll 1
    for(int d=0;d<8;d++) {
        int spot=dest+delta[d],g=ep.field(spot);
        if(g>=0 && g!=mover && !sg_fort[spot] && ep.hostile(g,faction) &&
           (!visible_only || ep.visible(g)) && sg_projects(ep,mover,g)) return g;
    }
    return -1;
}
D int sg_zone(const Episode &ep,int from,int dest,int faction) {
    // Row-major MOVES skips the centre tile. Non-walk transitions use
    // the geometric check below instead of the precomputed intersection.
    int shift=dest-from;
    int dir=shift + (shift < -1 ? SALT_SIZE+1 : shift > 1 ? 6-SALT_SIZE : shift<0 ? 4 : 3);
    if(unsigned(dir)<8 && delta[dir]==shift && (ep.walk(from)&bit(dir))) {
        int q=sg_crossing[(ep.stage*NCELLS+from)*8+dir];
        for(;q;q&=q-1) {
            int g=ep.field(dest+delta[first(q)]);
            if(ep.hostile(g,faction) && sg_projects(ep,ep.field(from),g)) return g;
        }
        return -1;
    }
    // Crossing from one cell in a hostile zone to another provokes a fight.
    if(sg_fort[from] || sg_fort[dest]) return -1;
    int mask=ep.walk(dest);
    for(;mask;mask&=mask-1) {
        int tile=dest+delta[first(mask)];
        int g=ep.field(tile);
        if(ep.hostile(g,faction) && sg_gap(from,tile)<=1 && tile!=from && !sg_fort[tile]
           && sg_projects(ep,ep.field(from),g)) return g;
    }
    return -1;
}
