// The faction book is data, never a list of hard-coded opening moves.
// Per spell, one bit of knowledge and two daily-use masks suffice.
#ifdef WORLD_MAGIC
D int funds(const Episode &ep,const unsigned *table) {
    unsigned possible=CAN_STUDY;
#ifdef MARCH_CAMPAIGN
    if(table==cast_funds) possible|=YOLAN_MASK;
#endif
    #pragma unroll
    for(int k=0;k<5;k++) possible&=table[k*MANA_STRIDE+min(ep.mana[k],MANA_STRIDE-1)];
    return int(possible);
}
D void pay(Episode &ep,int spell,bool study) {
    #pragma unroll
    for(int k=0;k<5;k++) {
        int amount=(study?learn_cost:cast_cost)[spell*5+k];
        ep.mana[k]-=amount;
        ep.m[(study?M_research_mana_infernal:M_cast_mana_infernal)+k]+=amount;
    }
}

// One opportunity on the first management pass of the day, also when the
// tower has just been constructed. Skipping unchanged offers is remembered
// until stock, affordable choices or field progress changes.
template<bool learn>
D void research(const Party &p,Agent &agent,Random &r,Episode &ep) {
    if(!ep.tower || ep.capped() || (ep.learned&CAN_STUDY)==CAN_STUDY) return;
    int legal_spells=funds(ep,learn_funds)&~ep.learned;
    if(!legal_spells) return;
    int ctx=int(ep.mana[MAIN_POOL]>=500)+2*int(ep.learned!=0)+4*int(ep.victories>=12);
    // The research offer contains native spells only. Shop masks may
    // otherwise consume all 32 bits of the book.
    int offer=legal_spells|((ctx+8*int(ep.victories>=MIZRAEL_MIN_WINS))<<min(SPELL_COUNT,28));
    if(offer==ep.declined) return;
    ep.declined=offer;
    ++ep.m[M_research_offers];
#ifdef CUDA_PROFILE
    ++ep.m[M_research_steps];
    int id=agent.step->draw(STUDY_ROOT,r,LEARN_SPELL,legal_spells|(1u<<31));
    ++ep.moves;
    if(id==31) return;
    int lv=0;
    while(lv<4 && !(study_group[lv]&bit(id))) ++lv;
#else // CUDA_PROFILE
    int levels=0;
    #pragma unroll
    for(int i=0;i<5;i++) if(legal_spells&study_group[i]) levels|=bit(i);
    bool single=(levels&(levels-1))==0;
    int lv=first(levels);
    if(!single) {
        ++ep.m[M_research_steps];
        lv=choice<learn>(agent,r,ep,STUDY_ROOT+levels+32*ctx,-1)-1;
        if(lv<0 || ep.capped()) return;
    }
    int group=study_group[lv], options=group&legal_spells, id=first(options);
    if(single || (options&(options-1))) {
        int local=0;
        for(int q=options;q;q&=q-1) local|=bit(__popc(group&((q&-q)-1)));
        int s=study_base[lv]+local+((ctx+8*single)<<study_size[lv]);
        ++ep.m[M_research_steps];
        int which=choice<learn>(agent,r,ep,s,-1);
        if(!which) return;
        id=nth_bit(group,which-1);
    }
#endif // CUDA_PROFILE
    pay(ep,id,true);
    ep.learned|=bit(id);
    ep.declined=0;
    ++ep.m[M_spells_learned];
    ++ep.m[M_learned_0+id];
    EVENT(37,id,lv+1);
}

// A compact daily modifier is expanded once per engagement. Rounding
// happens only after multiplying all modifiers for that attribute.
struct MapModifiers {
    float power=1.f, accuracy=1.f, speed=1.f;
    int armor=0, health=0, wards=0;
    D void read(unsigned effects) {
        while(effects) {
            int i=first(effects),amount=spell_amount[i],kind=spell_kind[i];
            effects&=effects-1;
            if(kind==SPELL_WARD) wards|=spell_element[i];
            if(kind==SPELL_HEALTH) health+=amount;
            int stat=spell_stat[i];
            if(stat==MOD_ARMOR) armor+=amount;
            float factor=float(amount)/100.f;
            if(stat==MOD_DAMAGE) power*=factor;
            if(stat==MOD_ACCURACY) accuracy*=factor;
            if(stat==MOD_INITIATIVE) speed*=factor;
        }
    }
};
D int spell_scale(int base,float multiplier,int cap) {
    float t=float(base)*multiplier;
    int n=int(t);
    float rem=t-float(n);
    return min(cap,n+int(rem>.5f || (rem==.5f && (n&1))));
}

D void magic_night(Episode &ep) {
    ep.once=ep.twice=ep.enchantments=0;
#ifdef MIXED_TERRAIN
    ep.declined_terrain=0;
#endif
#ifdef LEGIONS_SAGA
    for(int w=0;w<SG_WORDS;w++) ep.cursed[w]=0;
#elif defined(WILD_MOUNTAINS) || defined(BROKEN_SEAL)
    // Keep a curse through an attack in this enemy turn, then discard
    // it in wild_battle even if the hero retreats or the city falls.
    u64 keep[3]={};
    for(u64 q=ep.pending|ep.pending_fort;q;q&=q-1) {
        int g=salt_mover[__ffsll(q)-1];
        keep[g>>6]|=flag64(g&63);
    }
    for(int w=0;w<(ENEMY_SITES+63)/64;w++) ep.cursed[w]&=keep[w];
#else
    ep.cursed[0]=ep.cursed[1]=0;
#endif
    // Stack HP is materialized lazily by Episode::health().
}

enum MagicMoment { PLAN_MAGIC, CONTACT_MAGIC, HEAL_MAGIC, MOVE_MAGIC, TERRAIN_MAGIC, ATTACKER_MAGIC };
struct SpellContext {
    int alive=0, largest=0, defenses=0, sources=0, traits=0;
    int wound=0,hurt=0;
    bool rich=false, lethal=false, protected_site=false, contact=false, prepared=false;
    D int root() const {
        return contact+2*int(hurt>0)+4*rich+8*protected_site+16*lethal+
               32*int(alive>=3 || largest>180 || (traits&16))+64*prepared;
    }
    D int leaf(int c,int ground) const {
        int kind=class_kind[c], stock=32*rich;
        if(kind==SPELL_DAMAGE) {
            int blocked=0;
            #pragma unroll
            for(int i=0;i<5;i++) if(defenses&class_elements[c*5+i]) blocked|=bit(i);
            int types=class_types[c];
            return blocked+int(lethal)*bit(types)+(types<5?stock:0)+
                   (types<4?16*int(largest<=50):0);
        }
        if(kind==SPELL_DEBUFF)
            return (traits&15)+16*(alive>1)+stock;
        if(kind==SPELL_SUMMON)
            return bool(defenses&S_WEAPON)+2*(largest>100)+(traits&4)+8*(alive>1)+16*protected_site+stock;
        if(kind==SPELL_WARD) {
            int flags=0;
            for(int i=0;i<cast_width[c];i++)
                if(sources&spell_element[cast_index[8*c+i]]) flags|=bit(i);
            return flags;
        }
        if(kind==SPELL_HEAL)
            return (wound>=30)+2*(wound>=60)+4*(wound>=100)+8*(hurt>1)+16*contact+stock;
        if(kind==SPELL_MOVES) return ground+stock;
        return (hurt>0)+(traits&6)+8*(alive>1)+16*protected_site+stock;
    }
};

// One stochastic action, pi(category) * pi(spell | category). We keep
// the two exact masked row IDs to reproduce the likelihood in every epoch.
template<bool learn>
D int draw_cast(int avail,const SpellContext &ctx,int ground,Agent &agent,Random &r,Episode &ep) {
#ifdef CUDA_PROFILE
    ++ep.m[M_cast_steps];
    int id=agent.step->draw(CAST_ROOT,r,CAST_SPELL,avail|(1u<<31));
    ++ep.moves;
    if(id==31) {++ep.m[M_spell_skips];return -1;}
    return id;
#else // CUDA_PROFILE
    int groups=0;
    #pragma unroll
    for(int c=0;c<CLASS_COUNT;c++) if(avail&cast_group[c]) groups|=bit(c);
    int s=CAST_ROOT+groups+((ctx.root()&(CAST_CONTEXTS-1))<<CLASS_COUNT);
    ++ep.m[M_cast_steps];
    int c=choice<learn>(agent,r,ep,s,-1)-1;
    if(c<0) {++ep.m[M_spell_skips];return -1;}
    int local=0;
    #pragma unroll
    for(int j=0;j<8;j++) if(j<cast_width[c] && (avail&bit(cast_index[8*c+j]))) local|=bit(j);
    int t=cast_base[c]+local+(ctx.leaf(c,ground)<<cast_width[c]);
    int a=(local&(local-1))?agent.act(t,0,r):first(local);
    if(learn) agent.condition(t*9+a);
#ifdef RECORD_MARCH
    if(ep.trace && ep.written>0 && ep.written<MARCH_TRACE_LIMIT) ep.trace[(ep.written-1)*TRACE_WORDS+6]=t*9+a;
#endif
    return cast_index[8*c+a];
#endif // CUDA_PROFILE
}

// Return the unit ID of a requested summon, or zero to resume travel/attack.
// A direct kill returns -1 and the caller resolves the map victory.
template<bool learn>
D int magic_window(Party &p,Agent &agent,Random &r,Episode &ep,int moment,int g,int &mp,int ground=0) {
    constexpr unsigned offense=BOOK_DAMAGE|BOOK_DEBUFF, support=BOOK_BUFF|BOOK_HEALTH|BOOK_WARD;
    int window=moment==PLAN_MAGIC?(BOOK_SUMMON|BOOK_DAMAGE):
               moment==CONTACT_MAGIC?(BOOK_SUMMON|offense|support|BOOK_HEAL):
               moment==HEAL_MAGIC?BOOK_HEAL:moment==MOVE_MAGIC?BOOK_MOVES:ground;
#ifdef MARCH_CAMPAIGN
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
#ifdef LEGIONS_SAGA
    if(moment==PLAN_MAGIC) window|=BOOK_DEBUFF;
    if(moment==HEAL_MAGIC) window|=support;
#endif
    if(g>=0 && !ep.visible(g)) return 0;
    bool protected_site=g>=0 && ep.protected_site(g);
#else
    bool protected_site=g>=0 && fear_protected[g];
#endif
    if(g>=RUIN_FIRST && g<RUIN_FIRST+SALT_RUINS) window&=~BOOK_SUMMON;
#ifdef WILD_MOUNTAINS
    if(moment==ATTACKER_MAGIC) window=offense|BOOK_SUMMON;
#endif
#else
    bool protected_site=g>=CITY_FIRST && !(g==MIZRAEL && !EMPIRE_ARMOR);
#endif
    if(protected_site) window&=~offense;
    if(moment==MOVE_MAGIC && mp>=p.moves()) return 0;
    #pragma unroll 1
    while(!ep.capped()) {
        int avail=ep.learned&window&~(MAGE?ep.twice:ep.once)&~ep.enchantments;
        if(!avail) break;
        avail&=funds(ep,cast_funds);
        if(!avail) break;
        SpellContext ctx;
        ctx.contact=moment==CONTACT_MAGIC;
        ctx.protected_site=protected_site;
        ctx.rich=ep.mana[MAIN_POOL]>=500;
        ctx.prepared=ep.enchantments!=0;
        if(g>=0 || (avail&(support|BOOK_HEAL|BOOK_MOVES|BOOK_TERRAIN))) {
            int living=0;
            #pragma unroll
            for(int j=0;j<6;j++) if(p.life(j)) {
                ++living;
                int missing=p.maximum(j)-p.life(j);
                ctx.hurt+=missing>0;
                ctx.wound=max(ctx.wound,missing);
            }
            if(!living) avail&=~(support|BOOK_HEAL|BOOK_MOVES|BOOK_TERRAIN);
            if(!ctx.hurt) avail&=~BOOK_HEAL;
        }
        u64 hp=0;
        if(g>=0) {
            hp=ep.health(g);
            if(!hp) break;
            int prior=ep.curse(g);
            ctx.prepared|=prior!=0;
            avail&=~prior;
            int living=0;
            #pragma unroll
            for(int j=0;j<6;j++) if(lane(hp,j)) {
                living|=bit(j);
                ctx.largest=max(ctx.largest,lane(hp,j));
            }
            int info=spell_target[64*g+living];
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
            if(ep.mutable_index(g)>=0) {
                int any=0,all=255,src=0,t=0;
                u64 ids=ep.roster(g);
                for(int q=living;q;q&=q-1) {
                    int k=lane(ids,first(q)),blocked=unit_ward[k]|unit_immune[k];
                    any|=blocked; all&=blocked; src|=unit_source[k]|unit_source2[k];
                    t|=int(unit_armor[k]>0)+2*(unit_initiative[k]>=50)+4*(unit_damage[k]>=60)
                        +8*(unit_accuracy[k]>=80)+16*(unit_damage[k]>=80);
                }
                info=any|(all<<8)|(src<<16)|(t<<24);
            }
#endif
            ctx.alive=__popc(living);
            ctx.defenses=info&255;
            ctx.sources=(info>>16)&255;
            ctx.traits=info>>24;
            avail&=~stopped_spells[(info>>8)&255];
            ctx.lethal=avail&~stopped_spells[ctx.defenses]&finishing_spells[min(ctx.largest,SPELL_HP_LIMIT)];
        }
        if(!avail) break;
#ifdef WILD_GUIDE
        agent.moment=moment;
        agent.spell_foe=g;
#endif // WILD_GUIDE
        int i=draw_cast<learn>(avail,ctx,ground!=0?1+int(bool(ground&WATER_SPELLS)):0,agent,r,ep);
        if(i<0) {
#ifdef MIXED_TERRAIN
            if(moment==TERRAIN_MAGIC) ep.declined_terrain|=ground;
#endif
            break;
        }
        int key=bit(i),kind=spell_kind[i],amount=spell_amount[i];
        pay(ep,i,false);
        if(ep.once&key) {ep.twice|=key;++ep.m[M_spell_second_casts];}
        ep.once|=key;
        ++ep.m[M_spell_casts];
        ++ep.m[M_cast_0+i];
        ++ep.m[M_casts_damage+kind];
        int delta=0;
        if(kind==SPELL_DAMAGE) {
            #pragma unroll 1
            for(int j=0;j<6;j++) if(lane(hp,j)) {
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
                int k=lane(ep.roster(g),j);
#else
                int k=lane(enemy_id[g],j);
#endif
                if((unit_immune[k]|unit_ward[k])&spell_element[i]) {
                    ++ep.m[M_spells_blunted];
                    continue;
                }
                int loss=min(lane(hp,j),amount);
                hp=put(hp,j,lane(hp,j)-loss,10);
                delta+=loss;
            }
            ep.m[M_spell_damage]+=delta;
            ep.set_health(g,hp);
        } else if(kind==SPELL_DEBUFF) {
            ep.debuffs[g]=ep.curse(g)|key;
            ep.cursed[g>>6]|=flag64(g&63);
        } else if(kind==SPELL_HEAL) {
            #pragma unroll
            for(int j=0;j<6;j++) if(p.life(j)) {
                int gain=min(amount,p.maximum(j)-p.life(j));
                p.hp.set(j,p.life(j)+gain);
                delta+=gain;
            }
            ep.m[M_spell_healed]+=delta;
        } else if(kind==SPELL_MOVES) {
            delta=min(p.moves()-mp,p.moves()*amount/100);
            mp+=delta;
            ep.m[M_spell_movement]+=delta;
        } else if(kind!=SPELL_SUMMON) {
            ep.enchantments|=key;
        }
        EVENT(38,i,(key&(offense|BOOK_SUMMON))?g:-1,hp);
#ifdef RECORD_MARCH
        if(ep.trace && ep.written && ep.written<MARCH_TRACE_LIMIT) {
            u64 *row=ep.trace+(ep.written-1)*TRACE_WORDS;
            row[22]=delta;
            row[23]=ep.enchantments;
        }
#endif
#ifdef LEGIONS_SAGA
        if(i==SG_PARALYZE) ++ep.m[M_frozen];
        if(g>=0 && sg_area[i]) ep.area_cast(g,i);
#endif
        if(kind==SPELL_SUMMON) return spell_summon[i];
        if(kind==SPELL_DAMAGE && !hp) {++ep.m[M_spell_kills];return -1;}
        if(moment==MOVE_MAGIC || moment==TERRAIN_MAGIC) break;
    }
    return 0;
}

#ifdef MIXED_TERRAIN
D int ground_spell(int dest,const Party &p) {
#ifdef LEGIONS_SAGA
    if(p.alive() && p.flying) return 0;
#else
    if(p.alive() && army[7]) return 0;
#endif
    int type=travel_terrain[dest];
    if(type==T_FOREST && p.forestwalk()) return 0;
#ifdef HERO_EQUIPMENT
    if(p.alive() && p.kit.faster(type)) return 0;
#endif
    return type==T_FOREST?FOREST_SPELLS:type==T_WATER?WATER_SPELLS:0;
}

#endif
#endif
