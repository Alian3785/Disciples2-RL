// Battle-local flags are keyed by actual party slots or compact enemy ids.
// Large units never have an independent second target, HP pool or turn.
D int mitigated(int damage,int armor,bool defending=false) {
    armor=min(90,max(armor,0));
    if(defending) armor=min(90,armor+(100-armor)/2);
    return damage-(damage*armor)/100;
}
D int scaled_hp(int hp,int old_cap,int new_cap) {
    if(!hp) return 0;
    int value=hp*new_cap,whole=value/old_cap,twice=2*(value%old_cap);
    return max(1,whole+int(twice>old_cap || (twice==old_cap && (whole&1))));
}
D bool connects(Random &r,int accuracy) {
    int t=2*accuracy+1;
    int cutoff=t<100?(t+1)*(t+2)/2:10000-max(0,198-t)*max(0,199-t)/2;
    return r.range(10000)<cutoff;
}
D int rolled_hit(int k,int power_in,int bonus) {
    // The limit applies after BAT_DAMAGE and before target armour.
    return power_in>0?min(int(unit_damage_limit[k]),power_in+bonus):0;
}
D int reachable(int actor,int live) {
    int line=col(actor);
    int near=line==1?7:(line==0?3:6);
    int front=(live&7)?(live&7):(live&56);
    int matched=front & (near|(near<<3));
    return matched?matched:front;
}
D int alive_enemies(Six h) {
    int mask=0;
    #pragma unroll
    for(int i=0;i<6;i++) if(lane(h,i)) mask|=bit(i);
    return mask;
}
D bool immune_to(int victim,int source) {
    return unit_immune[victim]&unit_source[source];
}
D int multiplied(int v,int pct,int cap=300) {
    int a=v*pct, n=a/100,m=a%100;
    return min(cap,n+int(m>50 || (m==50 && (n&1))));
}
D int ward_flags(int v) {return unit_ward[v];}
D bool resisted(u64 &wards,int i,int k,int source) {
    if(unit_immune[k]&source) return true;
    if(byte(wards,i)&source) {
        wards&=~(u64(source)<<(8*i));
        return true;
    }
    return false;
}
struct Afflictions {
    u64 amounts[3]={},ages[3]={};
    D void set(int j,int i,int round,int amount) {
        amounts[j]=put(amounts[j],i,min(255,amount),8);
        ages[j]=put(ages[j],i,round,8);
    }
    D int tick(int i,int round,Random &r) {
        int loss=0;
        #pragma unroll
        for(int j=0;j<3;j++) {
            int amount=byte(amounts[j],i);
            if(!amount) continue;
            loss+=amount;
            int age=round-byte(ages[j],i);
            if(r.range(100)<11+10*age) amounts[j]=put(amounts[j],i,0,8);
        }
        return loss;
    }
    D void clean(int i) {
        #pragma unroll
        for(int j=0;j<3;j++) amounts[j]=put(amounts[j],i,0,8);
    }
    D int mask() const {
        int result=0;
        #pragma unroll
        for(int i=0;i<6;i++) if(byte(amounts[0]|amounts[1]|amounts[2],i)) result|=bit(i);
        return result;
    }
};
struct Combat {
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
    u64 native_ids;
#endif
#ifdef MARCH_CAMPAIGN
    int friendly_armor=0;
    bool garrison=false;
#endif
    Six forms,revived_at,fortified;
    // A Doppelganger can copy high ranks. Only natural defenders use 10-bit
    // map lanes. In combat both sides need 16-bit IDs and HP.
    Six foes,ids;
    int routed=0,enemy_escaped=0,feared=0,foe_revived=0;
    u64 departed_hp=0;
    int group,slots,fortification;
    int active, fleeing=0, escaped=0, defending=0, enemy_guard=0;
    int stone=0,imp=0,summoned=0,fresh=0,paralyzed=0,slow=0,weak=0,foe_weak=0;
    u64 changed_at=0,stone_source=0,par_source=0,ally_wards=0,foe_wards=0;
    u64 buff=0,owner=0,broken=0,ally_transformed=0;
    int acted=0, extra=-1, add_turns=0, ally_imp=0,raised=0,killed_before=0;
    Afflictions ally_dot,foe_dot;
    u64 boosts=0,foe_broken=0,conjurer=0;
    int friendly_extra=-1,allied_acted=0,allied_bonus=0,foe_slow=0;
    int revived_once=0,conjured=0;
    int share=0;
#ifdef LEGIONS_SAGA
    int counter_share=0,counted_party=0;
    Six counter_from;
    // One integral split per attack or damage-over-time tick. Only original
    // combatants participate. A resurrection starts a new personal interval.
    D void credit_counter(const Party &p,int before) {
        int killed=before&~active&~counted_party;
        if(!killed || is_summon()) return;
        counted_party|=killed;
        int packet=0;
        #pragma unroll 1
        for(int z=killed;z;z&=z-1) packet+=unit_exp[p.id(first(z))];
        counter_share+=packet/max(1,__popc(alive_enemies(foes)&~summoned));
    }
#endif
#ifdef STRATEGY_VIEW
    bool denied_turn=false;
#endif // STRATEGY_VIEW
    bool claw;
#ifdef HERO_EQUIPMENT
    Worn kit;
#endif
#ifdef BATTLE_TOOLS
    int spent_hands=0;
#endif
    Six replaced_hp;
    int saved_slots=0;
#ifdef CAN_TOOL_DAMAGE_BUFF
    u64 item_boost=0;
#endif
    // Long effects are owned by the target and survive the caster's turn.
    int long_paralysis=0,ally_long=0;
    u64 paralyzed_at=0,ally_long_at=0;
#ifdef GEAR_TRANSFORM
    Six original_ids;
    u64 altered_at=0;
    D void change_enemy(int i,int next,int round) {
        int was=enemy(i);
        if(!next || !lane(foes,i) || lane(original_ids,i) || (imp&bit(i))) return;
        original_ids=put(original_ids,i,was,10);
        altered_at=put(altered_at,i,round,8);
        foes=put(foes,i,scaled_hp(lane(foes,i),unit_hp[was],unit_hp[next]),10);
        ids=put(ids,i,next,10);
        foe_wards=put(foe_wards,i,ward_flags(next),8);
    }
    D void restore_enemy(int i) {
        int k=lane(original_ids,i);
        if(!k) return;
        foes=put(foes,i,scaled_hp(lane(foes,i),unit_hp[enemy(i)],unit_hp[k]),10);
        ids=put(ids,i,k,10);
        original_ids=put(original_ids,i,0,10);
        foe_wards=put(foe_wards,i,ward_flags(k),8);
    }
#endif
    bool master_xp=false;
    int tough_hero=0, skill_wards=0;
    D bool is_hero(int i,const Party &p) const {
#ifdef MARCH_CAMPAIGN
        if(garrison) return false;
#endif
        return i==p.leader && !(conjured&bit(i)) && forms.get(i)==p.id(i);
    }
    D bool tome_xp() const {
#ifdef HERO_EQUIPMENT
        return kit.experience();
#else
        return false;
#endif
    }
#ifdef WORLD_MAGIC
    MapModifiers boon,hex;
    int blessed=0;
    bool summoned_party=false;
    D void prepare_map(Party &p,const Episode &ep,bool is_summon) {
        summoned_party=is_summon;
#ifdef MARCH_CAMPAIGN
        garrison=ep.defending;
        friendly_armor=is_summon?0:ep.defender_armor;
        if(garrison) {
#if defined(WILD_MOUNTAINS) || defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
            hex.read(ep.curse(group));
#endif
            killed_before=(~alive_enemies(foes))&63;
            return;
        }
#endif
        if((BOOK_BUFF|BOOK_HEALTH|BOOK_WARD) && !is_summon && ep.enchantments) {
            blessed=active;
            boon.read(ep.enchantments);
            #pragma unroll
            for(int i=0;i<6;i++) if(blessed&bit(i)) {
                ally_wards|=u64(boon.wards)<<(8*i);
                p.hp.set(i,p.life(i)+boon.health);
            }
        }
        if(BOOK_DEBUFF) hex.read(ep.curse(group));
        killed_before=(~alive_enemies(foes))&63;
    }
#endif
    D int cap(int i,int k) const {
        bool native=k && !(conjured&bit(i));
        int base=potion_hp(k,native && fortified.get(i)==k?P_HIGHFATHER:0,native && k==tough_hero);
#ifdef WORLD_MAGIC
        if(BOOK_HEALTH && (blessed&~conjured&bit(i))) base+=boon.health;
#endif
        return base;
    }
    D int capacity(int i) const {return cap(i,forms.get(i));}
    D bool can_revive(int i,const Party &p) const {
        if(!p.id(i) || p.life(i) || ((active|escaped|conjured)&bit(i))) return false;
        // A temporary combatant can occupy either half of a fallen unit's column.
        int other=i<3?i+3:i-3;
        return !(active&bit(other)) || (unit_size[p.id(i)]!=2 && unit_size[forms.get(other)]!=2);
    }
    D bool is_summon() const {
#ifdef WORLD_MAGIC
        return summoned_party;
#else
        return false;
#endif
    }

    D Combat(int g,const Party &p):Combat(g,p,enemy_id[g],enemy_slot[g],enemy_health[g]) {}
    D Combat(int g,const Party &p,u64 roster,int formation,u64 health):
        forms(p.units),foes(unpack_six(health)),ids(unpack_six(roster)),group(g),slots(formation),
#ifdef MARCH_CAMPAIGN
        fortification(salt_armor[g]),
#else
        fortification(g==MIZRAEL?EMPIRE_ARMOR:((g>=CITY_FIRST && g<RUIN_FIRST)?city_bonus[g-CITY_FIRST]:(g>=CAMPS?city_bonus[g-CAMPS]:0))),
#endif
        active(p.live()),claw(p.claw()) {
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
        native_ids=roster;
#endif
        master_xp=p.alive() && p.knows(SK_WEAPON_MASTER);
        if(p.knows(SK_TOUGHNESS)) tough_hero=p.id(p.leader);
        skill_wards=p.wards(p.leader);
        #pragma unroll
        for(int i=0;i<6;i++) {
            int f=p.buffs(i);
            if(f&P_HIGHFATHER) fortified.set(i,p.id(i));
            ally_wards=put(ally_wards,i,ward_flags(p.id(i))|potion_ward(f)|(i==p.leader?skill_wards:0),8);
            foe_wards=put(foe_wards,i,ward_flags(enemy(i)),8);
        }
#ifdef HERO_EQUIPMENT
        if(p.alive()) {
            kit.read(p.kit);
#ifdef GEAR_WARDS
            ally_wards|=u64(gear_ward[kit.book])<<(8*p.leader);
#endif
        }
#endif
    }
    D int enemy(int i) const {return lane(ids,i);}
    D int slot(int i) const {return (slots>>(4*i))&15;}
    D int role(int i) const {return (imp&bit(i))?0:unit_role[enemy(i)];}
    D int strength(int i) const {
        if(imp&bit(i)) return unit_size[enemy(i)]==2?30:20;
        int base=unit_damage[enemy(i)],limit=unit_damage_limit[enemy(i)];
#ifdef WORLD_MAGIC
        if(!(summoned&bit(i))) base=spell_scale(base,hex.power,limit);
#endif
        return multiplied(base,100+byte(buff,i)-33*bool(foe_weak&bit(i)),limit);
    }
    D int effects(int i,const Party &p) const {
        return !(conjured&bit(i)) && byte(forms,i)==p.id(i)?p.buffs(i):0;
    }
    D bool block(int i,int k,int source,const Party &p,Episode &ep) {
        if(unit_immune[k]&source) return true;
        if(!(byte(ally_wards,i)&source)) return false;
        ally_wards&=~(u64(source)<<(8*i));
        if(potion_ward(effects(i,p))&source) ++ep.m[M_potion_wards];
        if((skill_wards&source) && is_hero(i,p)) {
            skill_wards&=~source;
            ++ep.m[M_skill_ward_blocks];
        }
        return true;
    }
    D int armor(int i,const Party &p) const {
        int f=effects(i,p);
        int value=int(unit_armor[byte(forms,i)])+potion_armor(f);
#ifdef MARCH_CAMPAIGN
        value+=friendly_armor;
#endif
        if(p.knows(SK_NATURAL_ARMOR) && is_hero(i,p)) value+=20;
#ifdef WORLD_MAGIC
        if(blessed&~conjured&bit(i)) value+=boon.armor;
#endif
#ifdef HERO_EQUIPMENT
        if(!((conjured|ally_imp)&bit(i))) value+=kit.armor(i==p.leader);
#endif
        return min(90,max(0,value-byte(broken,i)));
    }
    D int accuracy(int i,const Party &p) const {
        int k=byte(forms,i);
        int f=effects(i,p),value=unit_accuracy[k];
        if(p.knows(SK_ACCURACY) && is_hero(i,p)) value=min(100,(value*120+50)/100);
        if(f&P_FORTUNE) value=min(100,__double2int_rn(value*1.1));
        int mask=bool(f&P_STRIKING)+2*bool(f&P_ACCURACY);
        if(mask) value=min(100,__double2int_rn(value*elixir_accuracy[mask]));
#ifdef WORLD_MAGIC
        if(blessed&~conjured&bit(i)) value=spell_scale(value,boon.accuracy,100);
#endif
#ifdef HERO_EQUIPMENT
        if(!((conjured|ally_imp)&bit(i))) value=kit.accuracy(value);
#endif
        return value;
    }
    D int hero_attack(int i,const Party &p) const {
        int k=byte(forms,i),f=effects(i,p);
        int base=unit_damage[k],limit=unit_damage_limit[k];
        if(p.knows(SK_MIGHT) && is_hero(i,p)) base=multiplied(base,125,limit);
        if(f&P_TITAN) base=__double2int_rn(base*1.1);
        int mask=bool(f&P_VIGOR)+2*bool(f&P_STRENGTH)+4*bool(f&P_MIGHT);
        if(mask) base=__double2int_rn(base*elixir_damage[mask]);
        base=multiplied(base,100+byte(boosts,i)-33*bool(weak&bit(i)),limit);
#ifdef WORLD_MAGIC
        if(blessed&~conjured&bit(i)) base=spell_scale(base,boon.power,limit);
#endif
#ifdef HERO_EQUIPMENT
        if(!((conjured|ally_imp)&bit(i))) base=kit.damage(base,i==p.leader,limit);
#ifdef CAN_TOOL_DAMAGE_BUFF
        if(byte(item_boost,i)) base=multiplied(base,100+byte(item_boost,i),limit);
#endif
        return base;
#else
        return (i==p.leader && claw && !(ally_imp&bit(i)))?min(limit,(base*14+5)/10):base;
#endif
    }
    D int foe_slots(int live) const {
        int mask=0;
        #pragma unroll
        for(int i=0;i<6;i++) if(live&bit(i)) mask|=bit(slot(i));
        return mask;
    }
    D int sword(int who,int live) const {
        if(who>=3 && (active&7)) return 0;
        int available=reachable(who,foe_slots(live)),mask=0;
        #pragma unroll
        for(int i=0;i<6;i++) if((live&bit(i)) && (available&bit(slot(i)))) mask|=bit(i);
        return mask;
    }
    D int targets(int i) const {
        if(role(i)) return active;
        int loc=slot(i);
        if(loc>=3 && (foe_slots(alive_enemies(foes))&7)) return 0;
        return reachable(loc,active);
    }
    D int protected_damage(int i,int power_in) const {
        int ar=(imp&bit(i))?0:unit_armor[enemy(i)];
#ifdef WORLD_MAGIC
        if(!(summoned&bit(i))) ar=max(0,ar+hex.armor);
#endif
        return mitigated(power_in,fortification+ar-byte(foe_broken,i),enemy_guard&bit(i));
    }
    D void wound(int i,int damage,Episode &ep) {
        int absorbed=damage-protected_damage(i,damage);
        ep.m[M_armored_damage_blocked]+=absorbed;
        foes.set(i,max(0,lane(foes,i)-(damage-absorbed)));
    }
    D int native_hp(int i) const {
        int now=foes.get(i);
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
        if(now && enemy(i)!=lane(native_ids,i))
            now=scaled_hp(now,unit_hp[enemy(i)],unit_hp[lane(native_ids,i)]);
#else
        if(now && enemy(i)!=lane(enemy_id[group],i))
            now=scaled_hp(now,unit_hp[enemy(i)],lane(enemy_health[group],i));
#endif
        return now;
    }
    D u64 persistent_hp() const {
        // A routed defender can be alive on the map even if a summon
        // has since occupied its old combat slot.
        u64 h=departed_hp;
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
        u64 native=native_ids;
#else
        u64 native=enemy_id[group];
#endif
        #pragma unroll 1
        for(int i=0;i<6;i++) if(lane(native,i) &&
            !((summoned|enemy_escaped)&bit(i))) h=put(h,i,native_hp(i),10);
        return h;
    }
    D int dismiss(int before) {
        int after=alive_enemies(foes);
        if(summoned && before!=after) {
            #pragma unroll 1
            for(int j=0;j<6;j++) if((summoned&bit(j)) && !(after&bit(byte(owner,j)))) {
                foes.set(j,0);
                after&=~bit(j);
            }
        }
        routed&=after;
        return after;
    }
    D void depart(int i) {
        int before=alive_enemies(foes);
        if(!(summoned&bit(i))) {
            departed_hp=put(departed_hp,i,native_hp(i),10);
            enemy_escaped|=bit(i);
#ifdef LEGIONS_SAGA
            counter_from.set(i,max(1,counter_share-counter_from.get(i)));
#endif
        }
        foes.set(i,0);
        dismiss(before); // No kill, no XP, no resurrection.
    }
    D void credit(int before) {
        int killed=before & ~dismiss(before) & ~summoned & ~killed_before;
        if(!killed) return;
        killed_before|=killed;
        int packet=0;
        #pragma unroll
        for(int i=0;i<6;i++) if(killed&bit(i)) packet+=unit_exp[enemy(i)];
        // The current living, non-escaped units have shared every packet.
        // On escape the personal amount is committed immediately.
        share+=packet/max(1,__popc(active&~conjured));
    }
    D int speed(int who,const Party &p) const {
        int k=byte(forms,who);
        int f=effects(who,p);
        int base=unit_initiative[k];
#ifndef HERO_EQUIPMENT
        if(who==p.leader && claw && !(ally_imp&bit(who))) base=75;
#endif
        if(p.knows(SK_FIRST_STRIKE) && is_hero(who,p)) base=min(150,(base*3+1)/2);
        if(f&P_QUICKSILVER) base=__double2int_rn(base*1.1);
        int mask=bool(f&P_SWIFTNESS)+2*bool(f&P_SPEED)+4*bool(f&P_CELERITY);
        int speed=mask?min(150,__double2int_rn(base*elixir_initiative[mask])):base;
#ifdef WORLD_MAGIC
        if(blessed&~conjured&bit(who)) speed=spell_scale(speed,boon.speed,150);
#endif
#ifdef HERO_EQUIPMENT
        if(!((conjured|ally_imp)&bit(who))) speed=kit.initiative(speed,who==p.leader);
#endif
        return speed;
    }
    D int enemy_speed(int i) const {
        int value=(imp&bit(i))?(unit_size[enemy(i)]==2?50:30):unit_initiative[enemy(i)];
#ifdef WORLD_MAGIC
        if(!(summoned&bit(i))) value=spell_scale(value,hex.speed,150);
#endif
        return value;
    }
};

// The high bits give the usual +0..9 initiative. The remaining random bits
// break ties. Store 12 regular and up to 6 deferred turns separately.
#ifdef RECORD_MARCH
D void chronicle(Episode &ep,const Party &p,const Combat &b,int event,int a=0,int detail=0) {
    if(!ep.trace || ep.written>=MARCH_TRACE_LIMIT) return;
    ep.record(p,event,a,detail,b.foes.lo);
    u64 *x=ep.trace+TRACE_WORDS*(ep.written-1);
    x[11]=b.ids.lo;
    x[27]=b.ids.hi | (u64(b.routed)<<48) | (u64(b.enemy_escaped&~b.summoned)<<56);
    x[28]=b.foes.hi | (u64(b.feared)<<48) | (u64(b.conjured)<<56);
    x[12]=u32(b.slots) | (u64(b.stone|b.long_paralysis)<<32) | (u64(b.imp)<<40) |
          (u64(b.foe_dot.mask())<<48) | (u64(b.enemy_guard)<<56);
    x[13]=b.forms.lo;
    x[14]=b.defending | (u64(b.escaped)<<8) | (u64(b.paralyzed|b.ally_long)<<16) |
          (u64(b.summoned)<<24) | (u64(b.fleeing)<<32) | (u64(b.active)<<40) |
          (u64(b.ally_dot.mask())<<48) | (u64(b.ally_imp)<<56);
    x[15]=b.stone_source;
    x[20]=b.forms.hi | (u64(b.weak)<<48) | (u64(b.foe_weak)<<56);
    x[21]=b.buff;
    x[22]=b.broken;
    x[23]=b.ally_wards;
}
#define LOG(...) chronicle(ep,p,b,__VA_ARGS__)
#else
#define LOG(...) ((void)0)
#endif
struct Turns {
    u64 queue=0;
    u32 deferred=0;
    int count=0,regular=0;
#ifdef CAN_TOOL_SUMMON
    int current=0;
    u64 speed0=0,speed1=0;
    D void insert(int who,int speed,Combat &b) {
        // The dead or escaped previous occupant must not take another turn.
        // 15 marks a cancelled entry. At most two items can be used per fight.
        for(int j=current+1;j<count;j++) if(at(j)==who) {
            if(j<regular) queue|=15ull<<(4*j);
            else deferred|=15u<<(4*(j-regular));
        }
        if(current>=regular) {
            b.friendly_extra=who;
            b.allied_bonus|=bit(who);
            return;
        }
        int j=current+1;
        while(j<regular) {
            int other=at(j);
            if(other<12 && byte(other<6?speed0:speed1,other%6)<speed) break;
            ++j;
        }
        u64 low=(1ull<<(4*j))-1;
        queue=(queue&low)|((queue&~low)<<4)|(u64(who)<<(4*j));
        speed0=put(speed0,who,speed,8);
        ++count;++regular;
    }
#endif
    D void push(int who) {queue|=u64(who)<<(4*count++);}
    D int at(int t) const {return t<regular?int((queue>>(4*t))&15):int((deferred>>(4*(t-regular)))&15);}
    D void start(const Combat &b,const Party &p,Random &r) {
        unsigned key[12];
        int live=b.active|(alive_enemies(b.foes)<<6);
        #pragma unroll
        for(int i=0;i<12;i++) {
            int speed=i<6?b.speed(i,p):b.enemy_speed(i-6);
            key[i]=(u32(speed)<<22)+__umulhi(r.draw(),10u<<22);
            if((i<6 && (b.slow&bit(i))) || (i>=6 && (b.foe_slow&bit(i-6))))
                key[i]-=(key[i]>>23)<<22;
#ifdef CAN_TOOL_SUMMON
            if(i<6) speed0=put(speed0,i,key[i]>>22,8);
            else speed1=put(speed1,i-6,key[i]>>22,8);
#endif
        }
        // Select the largest remaining roll. Keep the queue fixed even
        // when an imp reverts or a combatant dies during this round.
        #pragma unroll 1
        while(live) {
            unsigned top=0;
            int pick=-1;
            #pragma unroll
            for(int i=0;i<12;i++) if((live&bit(i)) && (pick<0 || key[i]>top)) {top=key[i];pick=i;}
            push(pick);
            live^=bit(pick);
        }
        regular=count;
    }
    D void wait(int who){deferred|=u32(who)<<(4*(count-regular));++count;}
};


D void remove_conjured(Combat &b,Party &p,int j) {
    b.conjured&=~bit(j);
    b.active&=~bit(j);
    b.forms.set(j,p.id(j));
    p.hp.set(j,0);
    if(b.saved_slots&bit(j)) {
        p.hp.set(j,b.replaced_hp.get(j));
        b.saved_slots&=~bit(j);
    }
    b.ally_dot.clean(j);
    b.paralyzed&=~bit(j);
    b.ally_long&=~bit(j);
    b.fleeing&=~bit(j);
    b.feared&=~bit(j);
    b.ally_imp&=~bit(j);
}
D void dismiss_conjured(Combat &b,Party &p,int source) {
    if(!b.conjured) return;
    #pragma unroll 1
    for(int j=0;j<6;j++) if((b.conjured&bit(j)) && (source<0 || byte(b.conjurer,j)==source)) {
        remove_conjured(b,p,j);
    }
}

template<bool learn>
D void hurt(Combat &b,Party &p,Agent &agent,Episode &ep,int i,int loss) {
    if(!loss || !p.life(i)) return;
    int h=max(0,p.life(i)-loss);
    p.hp.set(i,h);
    if(!h) {
        b.active&=~bit(i);
        b.fleeing&=~bit(i);
        b.feared&=~bit(i);
        b.defending&=~bit(i);
        b.paralyzed&=~bit(i);
        b.ally_long&=~bit(i);
        b.ally_dot.clean(i);
        b.forms.set(i,p.id(i));
        b.ally_imp&=~bit(i);
        if(b.conjured&bit(i)) {remove_conjured(b,p,i);return;}
        dismiss_conjured(b,p,i);
        if(b.is_summon()) return;
        ++ep.m[M_deaths];
        if(learn) agent.reward(-96);
    }
}

D int worst_friend(const Party &p,const Combat &b,int alive) {
    int best=-1,numer=1,denom=1;
    #pragma unroll
    for(int j=0;j<6;j++) if(alive&bit(j)) {
        int h=p.life(j),cap=b.capacity(j);
        if(h*denom<cap*numer) {best=j;numer=h;denom=cap;}
    }
    return best;
}

D void transform(Combat &b,Party &p,int i,int next) {
    int k=b.forms.get(i);
    if(!next || !p.life(i)) return;
    b.forms.set(i,next);
    p.hp.set(i,scaled_hp(p.life(i),b.cap(i,k),b.cap(i,next)));
    b.ally_wards=put(b.ally_wards,i,ward_flags(next)|(b.is_hero(i,p)?b.skill_wards:0),8);
}
D void surrender_spell(Combat &b,int source) {
    #pragma unroll
    for(int j=0;j<6;j++) if(byte(b.par_source,j)==source) b.paralyzed&=~bit(j);
}
D bool long_recovers(int round,int applied,int roll) {
    return roll<11+10*(round-applied);
}
D void petrify(Combat &b,int i,int who,int applied=-1) {
    if(applied>=0) {
        if(!(b.long_paralysis&bit(i))) b.paralyzed_at=put(b.paralyzed_at,i,applied,8);
        b.long_paralysis|=bit(i);
        return;
    }
    b.stone|=bit(i);
    b.stone_source=put(b.stone_source,i,who,8);
}
D void stun(Combat &b,int j,int source,int applied=-1) {
    if(applied>=0) {
        if(!(b.ally_long&bit(j))) b.ally_long_at=put(b.ally_long_at,j,applied,8);
        b.ally_long|=bit(j);
        return;
    }
    b.paralyzed|=bit(j);
    b.par_source=put(b.par_source,j,source,8);
}

// A unit under fear is still present, targetable, and liable to die until
// its next non-disabled turn. Fort defenders and ruin guards are pinned.
D void fear_enemy(Combat &b,int i,int actor,Episode &ep) {
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
    if(ep.protected_site(b.group)) {
#else
    if(fear_protected[b.group]) {
#endif
        ep.m[M_fear_stuns]+=!(b.stone&bit(i));
        petrify(b,i,actor);
    } else if(!(b.routed&bit(i))) {
        b.routed|=bit(i);
        ++ep.m[M_fear_routes];
    }
}
D void fear_party(Combat &b,int i,Episode &ep) {
#ifdef MARCH_CAMPAIGN
    if(b.garrison) {
        b.paralyzed|=bit(i);
        ++ep.m[M_fear_stuns];
        return;
    }
#endif
    if(b.fleeing&bit(i)) return;
    b.fleeing|=bit(i);
    b.feared|=bit(i);
    ++ep.m[M_fear_party];
}

#include "march_enemy_ai.cuh"
#include "march_gear_battle.cuh"

// Two reserved battle items. The same turn cannot also deal damage or wait.
// Dead permanent allies can be revived with 1 HP. They earn XP from then on.
template<bool learn>
D bool battle_item(Combat &b,Party &p,Agent &agent,Random &r,Episode &ep,int round,Turns &order) {
    if(!p.hands || ep.capped()) return false;
    int injured=0,dead=0,severe=0;
    #pragma unroll
    for(int i=0;i<6;i++) if(p.id(i) || (b.conjured&bit(i))) {
        if(b.can_revive(i,p)) dead|=bit(i);
        else if((b.active&bit(i)) && p.life(i)<b.capacity(i)) {
            injured|=bit(i);
            if(3*p.life(i)<b.capacity(i)) severe|=bit(i);
        }
    }
    int choices=0;
    #pragma unroll
    for(int j=0;j<2;j++) {
        int item=p.hand(j);
#ifdef BATTLE_TOOLS
        if(item>4) {
            if(!(b.spent_hands&bit(j)) && p.kit.left(item-5) && tool_targets(b,p,item-5,dead,injured)) choices|=bit(j);
            continue;
        }
#endif
        if(item && potion_count(p,item)>0 && (item==4?dead:injured)) choices|=bit(j);
    }
    if(!choices) return false;
#ifdef CUDA_PROFILE
    int code=agent.step->item(r,p,choices,dead,injured);
    ++ep.tactics;
    if(!code || ep.capped()) return false;
    int a=code>>6;
#else // CUDA_PROFILE
    int flags=bool(severe)+2*bool(severe&bit(p.leader))+4*bool(dead)+8*(b.group==MIZRAEL)
              +16*bool(injured&bit(p.leader));
    int s=USE_ID+choices+4*p.hand(0)+20*p.hand(1)+100*flags;
#ifdef BATTLE_TOOLS
    if(p.hand(0)>4 || p.hand(1)>4) {
        int pair=hand_class(p.hand(0))+HAND_CODES*hand_class(p.hand(1));
        s=TOOL_USE+(choices-1)+3*(pair+HAND_CODES*HAND_CODES*(flags&15));
        ++ep.m[M_gear_actions];
    }
#endif
    int a=choice<learn>(agent,r,ep,s,-1,true);
    if(a==0 || ep.capped()) return false;
#endif // CUDA_PROFILE
    int hand=a-1,item=p.hand(hand),targets=item==4?dead:injured;
#ifdef BATTLE_TOOLS
    if(item>4) {
        int tool=item-5;
        targets=tool_targets(b,p,tool,dead,injured);
        if(!tool_party[tool] && (targets&(targets-1))) {
            ++ep.m[M_gear_actions];
#ifdef CUDA_PROFILE
            int id=code&63;
#else // CUDA_PROFILE
            int id=choice<learn>(agent,r,ep,TOOL_TARGET+targets+64*tool_class[tool],-2,true);
#endif // CUDA_PROFILE
            targets=bit(id);
        }
        use_tool(b,p,ep,r,hand,tool,targets,round,order);
        return true;
    }
#endif
    int hint=item==4?first(targets):worst_friend(p,b,targets);
#ifdef PROGRESS_VIEW
    if(item==4) hint=p.leader;
#else // PROGRESS_VIEW
    if(item==4) {
        int score=0;
        #pragma unroll
        for(int j=0;j<6;j++) if(dead&bit(j)) {
            int v=unit_level[p.id(j)]+8*priority_ally(p.id(j));
            if(v>score) {score=v;hint=j;}
        }
    }
#endif // PROGRESS_VIEW
#ifdef CUDA_PROFILE
    int i=code&63;
#else // CUDA_PROFILE
    int i=(targets&(targets-1))?choice<learn>(agent,r,ep,SLOT_ID+targets+64*(hint+1+7*(item==4?10:9)),-2,true):first(targets);
#endif // CUDA_PROFILE
    if(!(targets&bit(i)) || !potion_count(p,item)) return false;
    int delta=item==4?1:min(b.capacity(i)-p.life(i),50<<(item-1));
    if(item==4) {
        b.forms.set(i,p.id(i));
        b.active|=bit(i);
        b.raised|=bit(i);
        b.revived_at.set(i,b.share);
    } else {
        ep.m[M_combat_hp]+=delta;
        ep.m[M_potion_healed]+=delta;
        ep.m[M_combat_saves]+=bool(severe&bit(i));
    }
    p.hp.set(i,p.life(i)+delta);
    p.unhand(hand);
    p.consume(item-1);
    ++ep.m[M_potion_50+item-1];
    ++ep.m[M_combat_50+item-1];
    ep.m[M_combat_user]=1;
    LOG(30,hand+(item<<8),i);
    return true;
}

D int summon(Combat &b,Random &r,Episode &ep,int source) {
    // The summon pools are indexed by base type, even for a copied veteran.
    int live=alive_enemies(b.foes),occupied=enemy_occupied(b,live),k=unit_base[b.enemy(source)];
    int made=0,free=63&~occupied;
    if(unit_reach[k]!=1 && free) {
        // The single summon picks a random free front cell first.
        if(free&7) free&=7;
        int n=r.range(__popc(free));
        while(n-->0) free&=free-1;
        free&=-free;
    }
    #pragma unroll 1
    for(int s=0;s<6;s++) {
        if(!(free&bit(s)) || (occupied&bit(s))) continue;
        bool large=s<3 && !(occupied&bit(s+3)) && conjure_count2[k];
        int n=large?conjure_count2[k]:conjure_count1[k];
        if(!n) continue;
        int unit=lane(large?conjure2[k]:conjure1[k],r.range(n));
        // Keep the compact index attached to its formation cell if a
        // dead or routed unit is replaced. Do not lose other corpses.
        int i=-1;
        #pragma unroll 1
        for(int z=63&~live;z;z&=z-1) {
            int j=first(z);
            if(b.enemy(j) && b.slot(j)==s) {i=j;break;}
            if(i<0 || !b.enemy(j)) i=j;
        }
        if(i<0) break;
        int key=bit(i);
        occupied|=bit(s);
        if(large) occupied|=bit(s+3);
        live|=key;
        b.foes=put(b.foes,i,unit_hp[unit],10);
        b.ids=put(b.ids,i,unit,10);
        b.slots=int(put(b.slots,i,s,4));
        b.fresh|=key;
        b.summoned|=key;
        b.routed&=~key;
        b.foe_slow&=~key;
        b.acted&=~key;
        b.add_turns&=~key;
#ifdef GEAR_TRANSFORM
        b.original_ids.set(i,0);
#endif
        b.long_paralysis&=~key;
        b.owner=put(b.owner,i,source,8);
        b.foe_dot.clean(i);
        b.stone&=~key;
        b.imp&=~key;
        b.enemy_guard&=~key;
        b.foe_weak&=~key;
        b.foe_broken=put(b.foe_broken,i,0,8);
        b.buff=put(b.buff,i,0,8);
        b.foe_wards=put(b.foe_wards,i,ward_flags(unit),8);
        ++made;
        ++ep.m[M_summons];
        ep.m[M_large_summons]+=large;
        if(unit_reach[k]!=1) break;
    }
    return made;
}

D int support(int who,Combat &b,Random &r) {
    int k=b.enemy(who),cl=unit_primary[k],num=unit_number[k],live=alive_enemies(b.foes);
    int best=enemy_support_target(b,who,live,r);
    if(best<0) return -1;
    if(cl==19) {
        b.extra=best;b.add_turns|=bit(best);
        return best;
    }
    if(unit_second[k]==14 && !(live&bit(best))) {
        b.foes.set(best,max(1,int(unit_hp[b.enemy(best)])/2));
        b.fresh|=bit(best);
        b.foe_revived|=bit(best);
#ifdef LEGIONS_SAGA
        b.counter_from.set(best,b.counter_share);
#endif
        b.foe_dot.clean(best);
        b.stone&=~bit(best);
        b.imp&=~bit(best);
        b.long_paralysis&=~bit(best);
        return best;
    }
    if(cl==8 && best!=who && (enemy_form(b,best)&AI_HITS))
        b.buff=put(b.buff,best,num==33?25:num==34?50:num==35?75:100,8);
    int cleanse=unit_second[k]==16?live:0;
    int protection=cl==24?(num==8034?S_FIRE:num==8035?S_AIR:S_FIRE|S_AIR|S_WATER|S_EARTH):0;
    #pragma unroll
    for(int i=0;i<6;i++) if((live&bit(i)) && (unit_reach[k]==1 || best==i)) {
        // Cure restores the native HP scale and wards before the heal is applied.
        if(cleanse&bit(i)) {
            b.foe_dot.clean(i);
            b.stone&=~bit(i);
            b.imp&=~bit(i);
#ifdef GEAR_TRANSFORM
            b.restore_enemy(i);
#endif
            b.long_paralysis&=~bit(i);
        }
        if(cl==6 || cl==24)
            b.foes=put(b.foes,i,min(int(unit_hp[b.enemy(i)]),lane(b.foes,i)+
#ifdef WORLD_MAGIC
                       spell_scale(unit_damage[k],b.hex.power,300)
#else
                       unit_damage[k]
#endif
                       ),10);
        if(protection) b.foe_wards|=u64(protection)<<(8*i);
    }
    return best;
}

// Every source gets independent immunity/ward rolls. The secondary hit
// uses the source's native rank even when the primary attack was buffed.
template<bool learn>
D void enemy_turn(int i,int round,Combat &b,Party &p,Agent &agent,Random &r,Episode &ep) {
    int key=bit(i),k=b.enemy(i);
    if(!lane(b.foes,i) || (b.fresh&key)) return;
    b.enemy_guard&=~key;
    b.acted|=key;
    surrender_spell(b,i);
    int dots=b.foe_dot.tick(i,round,r);
    if(dots) {
        int before=alive_enemies(b.foes);
        if(b.group==MIZRAEL) ep.m[M_guardian_dot]+=min(dots,lane(b.foes,i));
        b.foes=put(b.foes,i,max(0,lane(b.foes,i)-dots),10);
        b.credit(before);
        LOG(28,i,dots);
        if(!lane(b.foes,i)) return;
    }
#ifdef GEAR_TRANSFORM
    if(lane(b.original_ids,i) && r.range(100)<11+10*(round-byte(b.altered_at,i))) {
        b.restore_enemy(i);
        k=b.enemy(i);
    }
#endif
    if(b.long_paralysis&key) {
        if(long_recovers(round,byte(b.paralyzed_at,i),r.range(100))) b.long_paralysis&=~key;
        // Even a successful recovery consumes this activation, including any short stun.
        b.stone&=~key;
        ep.m[M_guardian_skips]+=b.group==MIZRAEL;
        LOG(25,i,6);
        return;
    }
    if(b.stone&key) {
#ifdef STRATEGY_VIEW
        b.denied_turn=true;
#endif // STRATEGY_VIEW
        ep.m[M_guardian_skips]+=b.group==MIZRAEL;
        b.stone&=~key;LOG(25,i,byte(b.stone_source,i));return;
    }
    if((b.imp&key) && r.range(100)<11+10*(round-byte(b.changed_at,i))) b.imp&=~key;
    if(b.routed&key) {
        b.depart(i);
        ++ep.m[M_fear_escapes];
        LOG(50,i,0);
        return;
    }
    ++ep.enemy_actions;
    bool natural=!(b.imp&key);
    int cl=natural?unit_primary[k]:1;
    if(cl==17) {
        int count=summon(b,r,ep,i);
        if(!count) {b.enemy_guard|=key;++ep.m[M_ai_guards];}
        LOG(20,i,count);
        return;
    }
    if(cl==20) {
        if(!enemy_copy(b,p,i,r,ep)) {b.enemy_guard|=key;++ep.m[M_ai_guards];LOG(27,i,0);}
        return;
    }
    if(natural && unit_role[k]==3) {
        int j=support(i,b,r);
        if(j<0) {b.enemy_guard|=key;++ep.m[M_ai_guards];}
        LOG(21,i,j);
        return;
    }
    int repeats=1+(natural && unit_twice[k]);
    #pragma unroll 1
    for(int rep=0;rep<repeats && b.active;rep++) {
        int power_in=b.strength(i);
        int targets=enemy_attack_targets(b,p,i,power_in,r);
        if(!targets) {b.enemy_guard|=key;++ep.m[M_ai_guards];LOG(27,i,0);return;}
        ++ep.m[M_ai_attacks];
        int accuracy=natural?unit_accuracy[k]:(unit_size[k]==2?70:80);
#ifdef WORLD_MAGIC
        if(!(b.summoned&key)) accuracy=spell_scale(accuracy,b.hex.accuracy,100);
#endif
        int primary=natural?unit_source[k]:S_WEAPON;
        int target=b.role(i)==2?-1:first(targets),loss=0;
#ifdef LEGIONS_SAGA
        int before_party=b.active&~b.conjured;
#endif
        #pragma unroll 1
        while(targets) {
            int j=first(targets),v=b.forms.get(j),mask=bit(j);
            targets&=targets-1;
            // An earlier hit on the summoner can remove other targets in this attack.
            if(!(b.active&mask)) continue;
            if((cl==3 || cl==9) && (round>=40 ||
               ((unit_long_disable[k]&1?b.ally_long:b.paralyzed)&mask))) continue;
            if(cl==7 && (b.fleeing&mask)) continue;
            if(!connects(r,accuracy)) continue;
#ifdef GEAR_WARDS
            if(j==p.leader && (gear_ward[b.kit.book]&primary&byte(b.ally_wards,j))
               && !(unit_immune[v]&primary)) ++ep.m[M_gear_ward];
#endif
            if(b.block(j,v,primary,p,ep)) continue;
            if(cl==3 || cl==9) {stun(b,j,i,unit_long_disable[k]&1?round:-1);continue;}
            if(cl==7) {fear_party(b,j,ep);continue;}
            if(cl==22) {
                if(!(b.ally_imp&mask)) {
                    b.ally_imp|=mask;
                    b.ally_transformed=put(b.ally_transformed,j,round,8);
                    transform(b,p,j,unit_size[v]==2?U_LARGE_IMP:U_SMALL_IMP);
                }
                continue;
            }
#ifdef SURVIVAL_VIEW
            // Same damage roll and defense in both comparisons. Credit only
            // the first guardian strike where a temporary shield saved a life.
            int hit=rolled_hit(k,power_in,r.range(6));
            int amount=mitigated(hit,b.armor(j,p),b.defending&mask);
            if(learn && b.group==MIZRAEL && ep.m[M_mizrael_fights]==1 && round==0 &&
               (b.effects(j,p)&1) && amount<p.life(j)) {
                int no_dose=int(unit_armor[v])+potion_armor(b.effects(j,p)&~P_INVULNERABILITY)-byte(b.broken,j);
                if(p.knows(SK_NATURAL_ARMOR) && b.is_hero(j,p)) no_dose+=20;
                if(mitigated(hit,no_dose,b.defending&mask)>=p.life(j)) ++ep.saved_by_dose;
            }
#else // SURVIVAL_VIEW
            int amount=mitigated(rolled_hit(k,power_in,r.range(6)),b.armor(j,p),b.defending&mask);
#endif // SURVIVAL_VIEW
            loss+=min(amount,p.life(j));
            if(b.group==MIZRAEL) {
                ++ep.m[M_guardian_hits];
                ep.m[M_guardian_kills]+=amount>=p.life(j);
            }
            hurt<learn>(b,p,agent,ep,j,amount);
            int second=natural?unit_second[k]:0;
            if(second==7 && (b.fleeing&mask)) continue;
            if((second==3 || second==9) && (round>=40 || (b.ally_long&mask))) continue;
            if(!(b.active&mask) || !second || !amount || !connects(r,unit_chance[k])) continue;
            if((second==12 && unit_antitoxin[v]) || b.block(j,v,unit_source2[k],p,ep)) continue;
            if(second==3 || second==9) stun(b,j,i,unit_long_disable[k]&2?round:-1);
            else if(second==7) fear_party(b,j,ep);
            else if(second==10) b.weak|=mask;
            else if(second==11) b.slow|=mask;
            else if(second==18 && unit_lower[v]) {transform(b,p,j,unit_lower[v]);++ep.m[M_degraded];}
            else if(second==25 && !unit_shatterproof[v]) b.broken=put(b.broken,j,min(90,byte(b.broken,j)+unit_secondary[k]),8);
            else if(second==12 || second==13 || second==23)
                b.ally_dot.set(second==12?0:second==13?1:2,j,round,unit_secondary[k]);
        }
#ifdef LEGIONS_SAGA
        b.credit_counter(p,before_party);
#endif
        if(cl==2 || cl==15) {
            int healed=min(int(unit_hp[k])-lane(b.foes,i),loss/2);
            b.foes=put(b.foes,i,lane(b.foes,i)+healed,10);
            if(cl==15) {
                int allies=alive_enemies(b.foes)&~key;
                if(allies) {
                    int per=(loss/2-healed)/__popc(allies);
                    #pragma unroll
                    for(int j=0;j<6;j++) if(allies&bit(j))
                        b.foes=put(b.foes,j,min(int(unit_hp[b.enemy(j)]),lane(b.foes,j)+per),10);
                }
            }
        }
        if(cl==3 || cl==9) {LOG(22,i,b.paralyzed|b.ally_long);}
        else {LOG(12,i,target);}
    }
    if(byte(b.buff,i)<75) b.buff=put(b.buff,i,0,8);
}

template<bool learn>
D bool copy_form(int who,Combat &b,Party &p,Agent &agent,Random &r,Episode &ep) {
#ifdef WILD_GUIDE
    agent.combat=&b;
    agent.team=&p;
    agent.actor=who;
#endif // WILD_GUIDE
    int friends=0,foes=0;
    #pragma unroll
    for(int i=0;i<6;i++) {
        int k=byte(b.forms,i),e=b.enemy(i);
        if(i!=who && (b.active&bit(i)) && unit_primary[k]!=20 && unit_primary[k]!=17 && unit_size[k]==1)
            friends|=bit(i);
        if(lane(b.foes,i) && unit_size[e]==1 && unit_primary[e]!=17 && unit_primary[e]!=20 && e!=U_MIZRAEL && !(b.imp&bit(i)))
            foes|=bit(i);
    }
    int mask=friends+(foes?64:0);
    if(!mask) return false;
    int a=choice<learn>(agent,r,ep,COPY_ID+mask,-2,true);
    if(a<7) {
        int k;
        if(a==6) {
            if(ep.capped()) return true;
            int j=choice<learn>(agent,r,ep,COPY_ID+128+foes,-2,true);
            k=b.enemy(j);
        } else k=byte(b.forms,a);
        transform(b,p,who,k);
    }
    LOG(13,who,a);
    return true;
}

// Support actions use the same six selectable slots as ordinary attacks.
D int aid_targets(int who,const Combat &b,const Party &p,bool post=false) {
    int k=b.forms.get(who),cl=unit_primary[k],mask=0;
    if(cl==17) {
        int base=unit_base[k],free=63&~b.active;
        #pragma unroll
        for(int i=0;i<3;i++) if((b.active&bit(i)) && unit_size[b.forms.get(i)]==2)
            free&=~bit(i+3);
        if(!conjure_count1[base]) return conjure_count2[base]?(free&(free>>3)):0;
        return free;
    }
    #pragma unroll 1
    for(int i=0;i<6;i++) {
        int f=bit(i),v=b.forms.get(i);
        if(!(b.active&f)) {
            if(unit_second[k]==14 && !(b.revived_once&f) && b.can_revive(i,p)) mask|=f;
            continue;
        }
        if(post) {mask|=f;continue;}
        bool cleanse=unit_second[k]==16 && ((b.ally_dot.mask()|b.paralyzed|b.ally_long|b.ally_imp)&f);
        if(cl==8 || cl==19) {
            bool hitter=i!=who && unit_damage[v] && unit_role[v]!=3;
            if(cl==8 && ((hitter && !byte(b.boosts,i)) || cleanse)) mask|=f;
            if(cl==19 && hitter && (b.allied_acted&f) && !(b.allied_bonus&f)) mask|=f;
        } else if(p.life(i)<b.capacity(i) || cleanse || cl==24) mask|=f;
    }
    return mask;
}
D int aid_hint(int who,const Combat &b,const Party &p,int targets) {
    if(!targets) return 0;
    int k=b.forms.get(who),cl=unit_primary[k];
    if(cl==17) return 1+first(targets);
    int best=first(targets),score=-1;
    #pragma unroll 1
    for(int j=0;j<6;j++) if(targets&bit(j)) {
        int v=b.forms.get(j);
        int value=cl==8 || cl==19 ?
            unit_damage[v]*(1+int(unit_twice[v]))+50*(j==p.leader && b.claw) :
            1000-1000*p.life(j)/max(1,b.capacity(j));
        if(value>score) {score=value;best=j;}
    }
    return best+1;
}
D void aid(int who,int a,Combat &b,Party &p,Episode &ep,Random &r) {
    int k=b.forms.get(who),cl=unit_primary[k],num=unit_number[k];
    if(cl==17) {
        int base=unit_base[k];
        int free=aid_targets(who,b,p);
        int chosen=unit_reach[k]==1?free:(free&bit(a));
        #pragma unroll 1
        for(int z=chosen;z;z&=z-1) {
            int s=first(z),key=bit(s);
            if(!(free&key)) continue;
            bool large=s<3 && (free&bit(s+3) || !conjure_count1[base]) && conjure_count2[base];
            int n=large?conjure_count2[base]:conjure_count1[base];
            if(!n) continue;
            int v=lane(large?conjure2[base]:conjure1[base],r.range(n));
            if(large) free&=~bit(s+3);
            // The original unit may have fled. Preserve its campaign HP.
            b.replaced_hp.set(s,p.life(s));
            b.saved_slots|=key;
            b.forms.set(s,v);
            p.hp.set(s,unit_hp[v]);
            b.ally_wards=put(b.ally_wards,s,ward_flags(v),8);
            b.conjurer=put(b.conjurer,s,who,8);
            b.ally_dot.clean(s);
            b.active|=key;
            b.conjured|=key;
            b.raised|=key;
            b.fleeing&=~key;
            b.feared&=~key;
            b.paralyzed&=~key;
            b.ally_long&=~key;
            b.defending&=~key;
            b.ally_imp&=~key;
            b.weak&=~key;
            b.slow&=~key;
            b.allied_acted&=~key;
            b.allied_bonus&=~key;
            b.boosts=put(b.boosts,s,0,8);
            b.broken=put(b.broken,s,0,8);
#ifdef CAN_TOOL_DAMAGE_BUFF
            b.item_boost=put(b.item_boost,s,0,8);
#endif
            ++ep.m[M_allied_summons];
        }
        return;
    }
    if(cl==19) {
        b.friendly_extra=a;
        b.allied_bonus|=bit(a);
        ++ep.m[M_alchemist_turns];
        return;
    }
    if(unit_second[k]==14 && !p.life(a)) {
        b.forms.set(a,p.id(a));
        p.hp.set(a,max(1,b.capacity(a)/2));
        b.active|=bit(a);b.raised|=bit(a);b.revived_once|=bit(a);
        b.revived_at.set(a,b.share);
        ++ep.m[M_patriarch_revives];
        return;
    }
    int amount=b.hero_attack(who,p);
    #pragma unroll 1
    for(int i=0;i<6;i++) if((b.active&bit(i)) && (unit_reach[k]==1 || a==i)) {
        if(unit_second[k]==16) {
            b.ally_dot.clean(i);b.paralyzed&=~bit(i);b.ally_long&=~bit(i);
            if((b.ally_imp&bit(i)) && p.id(i)) {
                transform(b,p,i,p.id(i));
                b.ally_imp&=~bit(i);
            }
        }
        int v=b.forms.get(i);
        if(cl==8) {
            if(unit_damage[v] && unit_role[v]!=3 && !byte(b.boosts,i)) {
                b.boosts=put(b.boosts,i,num==33?25:num==34?50:num==35?75:100,8);
                ++ep.m[M_allied_damage_boosts];
            }
        } else {
            int restored=min(b.capacity(i)-p.life(i),amount);
            p.hp.set(i,p.life(i)+restored);
            ep.m[M_healed_by_units]+=restored;
#ifdef SUSTAIN_VIEW
            if(b.group==MIZRAEL) ep.m[M_guardian_restored]+=restored;
#endif // SUSTAIN_VIEW
        }
        if(cl==24) b.ally_wards|=u64(num==8034?S_FIRE:num==8035?S_AIR:S_FIRE|S_AIR|S_WATER|S_EARTH)<<(8*i);
    }
}

D int tactical_id(int who,const Combat &b,const Party &p,int targets,bool area,bool delayed) {
    int k=byte(b.forms,who), damage=b.hero_attack(who,p);
    int h=p.life(who);
#ifdef MARCH_CAMPAIGN
    if(b.garrison) {
        int flags=delayed+2*(2*h<=b.capacity(who))+4*(k==SALT_GUARD)+8*area+16*(unit_role[k]==3);
        return LANDMARK_ID+64*flags+(area?1:targets);
    }
#endif
#ifdef SUSTAIN_VIEW
    // Same attacks, support targets, defend, wait and retreat as the field
    // policy. In the guardian fight, distinguish healing from dealing damage.
#ifdef ATTRITION_XP_VIEW
    // distinguish a source of periodic damage and an active status.
    // The target and wait masks are identical to the field battle rules.
    if(b.group==MIZRAEL)
        return GUARD_TURN_ID+targets+64*int(delayed)+128*bool(b.foe_dot.mask())+
               256*int(persistent_damage(k));
#else // ATTRITION_XP_VIEW
    if(b.group==MIZRAEL)
        return GUARD_TURN_ID+targets+64*int(delayed)+128*(2*h<=b.capacity(who))+
               256*int(unit_role[k]==3 || unit_primary[k]==17);
#endif // ATTRITION_XP_VIEW
#endif // SUSTAIN_VIEW
    int flags=delayed | ((2*h<=b.capacity(who))<<1) | ((who==p.leader)<<2) | (area<<3);
    if(unit_role[k]==3 || unit_primary[k]==17)
        return NAV+448*flags+64*aid_hint(who,b,p,targets)+targets;
    int hint=0,best=-100000;
    #pragma unroll
    for(int j=0;j<6;j++) if(targets&bit(j)) {
        int e=b.enemy(j);
#ifdef BEAST_MAP
        bool immune=immune_to(e,k) && !(b.imp&bit(j));
#else // BEAST_MAP
        bool immune=(immune_to(e,k) && !(b.imp&bit(j))) || (e==U_MIZRAEL && unit_primary[k]==22);
#endif // BEAST_MAP
        if(immune) flags|=16;
#ifdef PROGRESS_VIEW
        // The lowest remaining HP and the presence of immunities are
        // observable. Do not rank named opponents or compute lethal moves.
        int score=-lane(b.foes,j);
#else // PROGRESS_VIEW
        int score=10000*int(!immune)+5000*int(e==U_OCCULTMASTER)
                 +2000*int(lane(b.foes,j)<=b.protected_damage(j,damage))-lane(b.foes,j);
#endif // PROGRESS_VIEW
        if(score>best) {best=score;hint=j+1;}
    }
    if(area) {targets=1;hint=1;}
    return NAV+448*flags+64*hint+targets;
}


D void attack(int who,int a,int round,Combat &b,Party &p,Random &r,Episode &ep) {
    int k=b.forms.get(who),damage=b.hero_attack(who,p),cl=unit_primary[k];
    if(unit_role[k]==3 || cl==17) {aid(who,a,b,p,ep,r);return;}
    int live=alive_enemies(b.foes),accuracy=b.accuracy(who,p),loss=0;
    int selected=unit_role[k]==2?live:bit(a);
#ifdef GEAR_PROCS
    int primary=selected,connected=0;
#endif
#ifdef GEAR_DRAIN
    int recovered=0;
#endif
    #pragma unroll 1
    while(selected) {
        int i=first(selected),e=b.enemy(i),key=bit(i);
        selected&=selected-1;
#ifdef BEAST_MAP
        // The Beast has its own Mind immunity, no capital guardian rules.
#else // BEAST_MAP
        if(e==U_MIZRAEL && cl==22) continue;
#endif // BEAST_MAP
        if((cl==3 || cl==9) && (round>=40 ||
           ((unit_long_disable[k]&1?b.long_paralysis:b.stone)&key))) continue;
        if(cl==7 && (b.routed&key)) continue;
        if(!connects(r,accuracy)) continue;
#ifdef GEAR_PROCS
        connected|=key;
#endif
        if(!(b.imp&key) && resisted(b.foe_wards,i,e,unit_source[k])) continue;
        if(cl==3 || cl==9) {petrify(b,i,who,unit_long_disable[k]&1?round:-1);continue;}
        if(cl==7) {fear_enemy(b,i,who,ep);continue;}
        if(cl==22) {b.imp|=key;b.changed_at=put(b.changed_at,i,round,8);continue;}
        int before=lane(b.foes,i);
        b.wound(i,rolled_hit(k,damage,r.range(6)),ep);
        // Rise of the Elves adds 5% of the pre-armour attack on a hit.
        // Neither the 0..5 roll nor damage already absorbed changes this bonus.
        if(p.knows(SK_CRITICAL_HIT) && b.is_hero(who,p)) {
            int extra=min(b.foes.get(i),damage/20);
            b.foes.set(i,b.foes.get(i)-extra);
            ep.m[M_skill_critical_damage]+=extra;
        }
        int dealt=before-lane(b.foes,i);
        loss+=dealt;
#ifdef GEAR_DRAIN
        recovered+=dealt/4;
#endif
        if(who==p.leader && b.claw) ++ep.m[M_artifact_hits];
        if(unit_size[e]==2) ++ep.m[M_big_hits];
        int second=unit_second[k];
        if(second==7 && (b.routed&key)) continue;
        if((second==3 || second==9) && (round>=40 || (b.long_paralysis&key))) continue;
        if(!second || !dealt || !lane(b.foes,i) || (second!=25 && !connects(r,unit_chance[k]))) continue;
        if(!(b.imp&key) && ((second==12 && unit_antitoxin[e]) || resisted(b.foe_wards,i,e,unit_source2[k]))) continue;
        if(second==12 || second==13 || second==23)
            b.foe_dot.set(second==12?0:second==13?1:2,i,round,unit_secondary[k]);
        if(second==3 || second==9) petrify(b,i,who,unit_long_disable[k]&2?round:-1);
        if(second==7) fear_enemy(b,i,who,ep);
        if(second==10) b.foe_weak|=key;
        if(second==11) b.foe_slow|=key;
        if(second==25 && !unit_shatterproof[e])
            b.foe_broken=put(b.foe_broken,i,min(90,byte(b.foe_broken,i)+unit_secondary[k]),8);
        if(second==18 && unit_lower[e] && !(b.imp&key)) {
            int v=unit_lower[e];
            b.foes=put(b.foes,i,scaled_hp(lane(b.foes,i),unit_hp[e],unit_hp[v]),10);
            b.ids=put(b.ids,i,v,10);
            b.foe_wards=put(b.foe_wards,i,ward_flags(v),8);
        }
    }
#ifdef GEAR_DRAIN
    if(who==p.leader && !(b.ally_imp&bit(who)) && recovered && b.kit.special(LIFE_DRAIN)) {
        int add=min(b.capacity(who)-p.life(who),recovered);
        p.hp.set(who,p.life(who)+add);
        ep.m[M_gear_drained]+=add;
        ep.m[M_gear_healing]+=add;
    }
#endif
#ifdef GEAR_PROCS
    if(who==p.leader && !(b.ally_imp&bit(who)) && connected && b.kit.artifacts())
        artifact_strikes(b,p,r,ep,round,connected,primary,k);
#endif
    ep.m[M_damage_done]+=loss;
    if(cl==2 || cl==15) {
        int healed=min(b.capacity(who)-p.life(who),loss/2);
        p.hp.set(who,p.life(who)+healed);
        ep.m[M_healed_by_units]+=healed;
        int others=b.active&~bit(who);
        if(cl==15 && others) {
            int per=(loss/2-healed)/__popc(others);
            #pragma unroll 1
            for(int j=0;j<6;j++) if(others&bit(j)) {
                int add=min(b.capacity(j)-p.life(j),per);
                p.hp.set(j,p.life(j)+add);
                ep.m[M_healed_by_units]+=add;
            }
        }
    }
    int dead=live&~alive_enemies(b.foes);
    if(dead) {
        #pragma unroll
        for(int i=0;i<6;i++) if((dead&bit(i)) && unit_size[b.enemy(i)]==2) ++ep.m[M_big_kills];
        b.credit(live);
    }
}

D void leave(Combat &b,Party &p,int who,Episode &ep) {
    b.active&=~bit(who);
    if(b.feared&bit(who)) {
        ++ep.m[M_fear_party_exits];
        b.feared&=~bit(who);
    }
    b.fleeing&=~bit(who);
    if(b.conjured&bit(who)) {
        remove_conjured(b,p,who);
        return;
    }
    dismiss_conjured(b,p,who);
    b.escaped|=bit(who);
    if(b.is_summon()) {LOG(14,who);return;}
    grant_xp(p,ep,who,b.share-b.revived_at.get(who),true,b.tome_xp(),b.master_xp);
#ifdef LEGIONS_SAGA
    b.revived_at.set(who,max(1,b.share-b.revived_at.get(who)));
#endif
    ++ep.m[M_escaped];
    LOG(14,who);
}

template<bool learn>
D void turn(int who,bool delayed,int round,Turns &order,Combat &b,
            Party &p,Agent &agent,Random &r,Episode &ep) {
#ifdef CUDA_PROFILE
    if(agent.step) {
        agent.step->actor=who;
        agent.step->round=round;
        agent.step->order=&order;
    }
#endif // CUDA_PROFILE
#ifdef WILD_GUIDE
    agent.combat=&b;
    agent.team=&p;
    agent.actor=who;
    agent.round=round;
#endif // WILD_GUIDE
    int self=bit(who);
    if(!(b.active&self) || (b.raised&self)) return;
    if(b.stone) {
        #pragma unroll
        for(int i=0;i<6;i++) if(byte(b.stone_source,i)==who) b.stone&=~bit(i);
    }
    if(!delayed) {
        int dot=b.ally_dot.tick(who,round,r);
        if(dot) {
#ifdef LEGIONS_SAGA
            int before_party=b.active&~b.conjured;
#endif
            hurt<learn>(b,p,agent,ep,who,dot);
#ifdef LEGIONS_SAGA
            b.credit_counter(p,before_party);
#endif
            LOG(32,who,dot);
            // A dead summon may restore an escaped unit's HP without returning it to battle.
            if(!(b.active&self)) return;
        }
    }
    if((b.ally_long|b.paralyzed)&self) {
        if((b.ally_long&self) && long_recovers(round,byte(b.ally_long_at,who),r.range(100)))
            b.ally_long&=~self;
        b.paralyzed&=~self;LOG(26,who);return;
    }
    if(b.fleeing&self) {leave(b,p,who,ep);return;}
    b.defending&=~self;
    if(round>=75) {b.fleeing|=self;return;}
    if((b.ally_imp&self) && r.range(100)<11+10*(round-byte(b.ally_transformed,who))) {
        transform(b,p,who,p.id(who));
        b.ally_imp&=~self;
        LOG(34,who);
    }
    int k=b.forms.get(who);
    if(who==p.leader && !(b.ally_imp&self) && p.alive() && p.hands) {
        if(battle_item<learn>(b,p,agent,r,ep,round,order) || ep.capped()) return;
    }
    if(unit_primary[k]==20 && copy_form<learn>(who,b,p,agent,r,ep)) return;
    if(unit_number[k]==164) {
        int form=choice<learn>(agent,r,ep,COPY_ID+128+3,-2,true);
        if(form) {transform(b,p,who,U_FENRIR);LOG(35,who,U_FENRIR);return;}
        if(ep.capped()) return;
    }
    int repetitions=1+int(!delayed && unit_twice[k]);
    #pragma unroll 1
    for(int repeat=0;repeat<repetitions && b.foes && !ep.capped();repeat++) {
        int live=alive_enemies(b.foes);
        int targets=unit_role[k]==0?b.sword(who,live):live;
        if(unit_role[k]==3 || unit_primary[k]==17) targets=aid_targets(who,b,p);
        if(!targets && unit_role[k]==0) ++ep.m[M_sword_blocked];
        int a;
#ifdef LEGIONS_SAGA
        // The script chooses the lowest legal bit. Target hints, HP flags
        // and wait availability only affect the PPO observation or bits 7+.
        if(ep.scripted_combat()) {
            bool area=unit_role[k]==2 && (b.garrison || unit_primary[k]!=17);
            a=area?0:first(targets|64);
        } else
#endif
        {
            int s=tactical_id(who,b,p,targets,unit_role[k]==2,delayed||repeat||bool(b.allied_bonus&self));
#ifdef CUDA_PROFILE
            a=agent.step->draw(s,r,TACTIC,legal[s]);
            ++ep.tactics;
#else // CUDA_PROFILE
            a=choice<learn>(agent,r,ep,s,-2,true);
#endif // CUDA_PROFILE
        }
#ifdef ATTRITION_XP_VIEW
        if(b.group==MIZRAEL && persistent_damage(k)) {
            ep.m[M_dot_attacks]+=a<6;
            ep.m[M_dot_guards]+=a==6;
            ep.m[M_dot_active_guards]+=a==6 && b.foe_dot.mask();
        }
#endif // ATTRITION_XP_VIEW
        if(a==6) {b.defending|=self;++ep.guards;}
        else if(a==7) {order.wait(who);++ep.m[M_waits];}
        else if(a==8) {
            ++ep.m[M_retreat_orders];
#ifdef GEAR_ESCAPE
            if(who==p.leader && b.kit.special(FLEE_NOW)) {
                ++ep.m[M_gear_fast_retreat];
                leave(b,p,who,ep);
            } else
#endif
            b.fleeing|=self;
        }
        else {
            attack(who,a,round,b,p,r,ep);
            b.allied_acted|=self;
            if(byte(b.boosts,who)<75) b.boosts=put(b.boosts,who,0,8);
        }
        LOG(11,who,a);
        if(a>=6) break;
    }
}

// Native healing and healing with a ward cover the JAX post_healers roster.
// Snapshot the queue once: a healer raised by a Patriarch may be healed by
// the next actor, but cannot take a turn of their own in this phase.
D bool post_healer(int k) {
    return unit_primary[k]==6 || unit_primary[k]==24;
}

template<bool learn>
D bool victory_aid(Combat &b,Party &p,Agent &agent,Random &r,Episode &ep) {
    int pending=0;
    #pragma unroll 1
    for(int z=b.active&~(b.escaped|b.conjured);z;z&=z-1) {
        int i=first(z);
        if(post_healer(p.id(i))) pending|=bit(i);
    }
    #pragma unroll 1
    for(;pending;pending&=pending-1) {
        if(ep.capped()) return false;
        int who=first(pending);
#ifdef WILD_GUIDE
        agent.combat=&b;
        agent.team=&p;
        agent.actor=who;
#endif // WILD_GUIDE
        int targets=aid_targets(who,b,p,true);
        int a;
#ifdef LEGIONS_SAGA
        if(ep.scripted_combat()) a=first(targets|128);
        else
#endif
        {
            int hint=aid_hint(who,b,p,targets)-1;
            a=choice<learn>(agent,r,ep,POST_HEAL_ID+64*hint+targets,-2,true);
        }
        if(a<6) aid(who,a,b,p,ep,r);
        LOG(11,who,a);
    }
    return true;
}

// Enemy indices are compact, unlike the party's formation slots. Restore
// curses first and visit the original healers in actual formation order.
D void enemy_victory_aid(Combat &b,const Party &p,Random &r,Episode &ep) {
    b.imp=0;
    int pending=0;
    #pragma unroll 1
    for(int i=0;i<6;i++) {
#ifdef GEAR_TRANSFORM
        b.restore_enemy(i);
#endif
        if(b.foes.get(i) && !((b.summoned|b.enemy_escaped|enemy_copiers[b.group])&bit(i))
           && post_healer(b.enemy(i))) pending|=(i+1)<<(4*b.slot(i));
    }
    #pragma unroll 1
    for(;pending;pending>>=4) if(pending&15) {
        int who=(pending&15)-1;
        int target=support(who,b,r);
        ++ep.enemy_actions;
        LOG(21,who,target);
    }
}


#ifdef LEGIONS_SAGA
// Only direct, single attacks and single-target native healing. Other
// classes, gear, map spells and recorded battles use the regular engine.
// The two ordinary combatants can always reach one another. Keep their
// immutable stats in registers instead of building a 12-slot queue every
// round. The shared aftermath still handles experience, healing and loot.
D bool sg_simple_duelist(int k) {
    if(unit_twice[k] || unit_second[k] || unit_number[k]==164 ||
       unit_base[k]==16 || unit_size[k]!=1 || unit_immune[k] || unit_ward[k]) return false;
    return (unit_role[k]<2 && unit_primary[k]==1 && unit_source[k]==S_WEAPON) ||
           (unit_role[k]==3 && unit_primary[k]==6 && unit_reach[k]!=1);
}
SG_FN int sg_duel_rounds(Combat &b,Party &p,Random &r,Episode &ep) {
    int enemies=alive_enemies(b.foes);
    if(__popc(b.active)!=1 || __popc(enemies)!=1 || b.group==MIZRAEL ||
       b.is_summon() || b.garrison || b.blessed || ep.curse(b.group) ||
       p.skills || p.hands || b.claw || (enemy_copiers[b.group]&enemies)) return 0;
#ifdef RECORD_MARCH
    if(ep.trace) return 0;
#endif
    int i=first(b.active),j=first(enemies);
    int k=b.forms.get(i),v=b.enemy(j);
    if(k!=p.id(i) || v!=lane(b.native_ids,j) ||
       !sg_simple_duelist(k) || !sg_simple_duelist(v)) return 0;
    bool heal=unit_role[k]==3,other_heal=unit_role[v]==3;
    int hp=p.life(i),other=b.foes.get(j),cap=b.capacity(i),other_cap=unit_hp[v];
    if(hp>cap || other>other_cap || b.effects(i,p) || p.kit.data) return 0;
    int power=b.hero_attack(i,p),other_power=b.strength(j);
    int accuracy=b.accuracy(i,p),other_accuracy=spell_scale(unit_accuracy[v],b.hex.accuracy,100);
    int armor=b.armor(i,p),other_armor=b.fortification+unit_armor[v];
    int speed=b.speed(i,p),other_speed=b.enemy_speed(j);
    bool guard=false,other_guard=false;
    // Let fight() handle forced withdrawal on rounds 75 and 76 and all
    // post-battle actions. The script does not add policy decisions or XP.
    int round=0;
    #pragma unroll 1
    for(;round<75 && hp && other;round++) {
        u32 a=0,d=0;
        // Consume all twelve initiative draws, including the ten empty slots.
        #pragma unroll
        for(int s=0;s<12;s++) {
            u32 u=r.draw();
            if(s==i) a=u;
            if(s==6+j) d=u;
        }
        bool first_side=((u32(speed)<<22)+__umulhi(a,10u<<22))>=
                        ((u32(other_speed)<<22)+__umulhi(d,10u<<22));
        #pragma unroll
        for(int t=0;t<2;t++) if(hp && other) {
            if(first_side!=bool(t)) {
                guard=false;
                if(heal) {
                    if(hp==cap) {guard=true;++ep.guards;}
                    else {
                        int restore=min(cap-hp,power);
                        hp+=restore;ep.m[M_healed_by_units]+=restore;
                    }
                } else if(connects(r,accuracy)) {
                    int hit=rolled_hit(k,power,r.range(6)),loss=mitigated(hit,other_armor,other_guard);
                    ep.m[M_armored_damage_blocked]+=hit-loss;
                    ep.m[M_damage_done]+=min(other,loss);
                    other=max(0,other-loss);
                }
            } else {
                ++ep.enemy_actions;
                other_guard=false;
                if(other_heal) {
                    r.draw(); // enemy_support_target draws even without a wounded target
                    if(other==other_cap) {other_guard=true;++ep.m[M_ai_guards];}
                    else other=min(other_cap,other+other_power);
                } else {
                    ++ep.m[M_ai_attacks];
                    if(connects(r,other_accuracy))
                        hp=max(0,hp-mitigated(rolled_hit(v,other_power,r.range(6)),armor,guard));
                }
            }
        }
    }
    ep.init_rounds+=round;
    p.hp.set(i,hp);b.foes.set(j,other);
    b.defending=guard?bit(i):0;b.enemy_guard=other_guard?bit(j):0;
    if(!hp) {b.active=0;++ep.m[M_deaths];b.credit_counter(p,bit(i));}
    if(!other) b.credit(bit(j));
    return round;
}
#endif
// 1 victory, 0 at least one survivor escaped, -1 party wiped, -2 episode limit.
template<bool learn>
D int fight(Combat &b,Party &p,Agent &agent,Random &r,Episode &ep) {
    int g=b.group;
    ++ep.m[M_battle_count];
    if(g==DRAGONS) ++ep.m[M_dragon_encounters];
    if(g>=DRAGONS && g<MASTER && __popc(b.active)>=4 && p.level()>=4) ++ep.m[M_boss_ready];
    LOG(9,g,ep.entry_hurt);
    #pragma unroll 1
    for(int i=0;i<6 && !ep.capped();i++) if((b.active&bit(i)) && unit_base[p.id(i)]==16)
        copy_form<learn>(i,b,p,agent,r,ep);
    #pragma unroll 1
    for(int z=enemy_copiers[g]&alive_enemies(b.foes);z;z&=z-1)
        enemy_copy(b,p,first(z),r,ep);
    bool timed_out=false;
    int initial_round=0;
#ifdef LEGIONS_SAGA
    if(!learn && ep.automatic && !ep.capped()) initial_round=sg_duel_rounds(b,p,r,ep);
#endif
    #pragma unroll 1
    for(int round=initial_round;round<77 && b.active && b.foes && !ep.capped();round++) {
        if(round==75) {
#ifdef MARCH_CAMPAIGN
            if(b.garrison) {++ep.m[M_forced];timed_out=true;break;}
#endif
            if(b.is_summon()) {timed_out=true;break;}
            if(learn) agent.reward(-256);
            ++ep.m[M_forced];
        }
        b.fresh=b.acted=b.add_turns=b.raised=0;
        b.allied_acted=b.allied_bonus=0;
        Turns order;
        order.start(b,p,r);
        b.slow=b.foe_slow=0;
        ++ep.init_rounds;
        LOG(10,round,0);
        #pragma unroll 1
        for(int t=0;t<order.count && b.active && b.foes && !ep.capped();t++) {
            int who=order.at(t);
#ifdef CAN_TOOL_SUMMON
            order.current=t;
            if(who>=12) continue;
#endif
            if(who<6) {
                bool bonus=false;
                #pragma unroll 1
                do {
                    turn<learn>(who,t>=order.regular && !bonus,round,order,b,p,agent,r,ep);
                    who=b.friendly_extra;
                    b.friendly_extra=-1;
                    bonus=true;
                } while(who>=0 && b.foes && b.active && !ep.capped());
            }
            else {
                enemy_turn<learn>(who-6,round,b,p,agent,r,ep);
                if(b.extra>=0 && b.active && b.foes) {
                    int j=b.extra;b.extra=-1;
                    enemy_turn<learn>(j,round,b,p,agent,r,ep);
                    b.extra=-1;
                }
            }
        }
    }
#ifdef CUDA_PROFILE
    if(agent.step) agent.step->order=nullptr;
#endif // CUDA_PROFILE
    if(b.foes && (!b.active || timed_out)) enemy_victory_aid(b,p,r,ep);
    if(timed_out) return b.is_summon()?0:-1;
    if(b.is_summon()) return !b.foes?1:(!p.hp.any()?-1:0);
    dismiss_conjured(b,p,-1);
    // Restore native capacities before the extra healing action and XP.
    #pragma unroll
    for(int i=0;i<6;i++) if(p.id(i)!=byte(b.forms,i))
        p.hp=put(p.hp,i,scaled_hp(p.life(i),b.capacity(i),b.cap(i,p.id(i))),10);
    if(!b.foes) {
        b.forms=p.units;
        b.ally_imp=0;
        if(!victory_aid<learn>(b,p,agent,r,ep)) return -2;
#ifdef STRATEGY_VIEW
        // A single bonus for a victory in which an enemy missed a turn.
        // Repeated stalls, retreats and losses cannot collect it.
        if(learn && b.denied_turn && g!=MIZRAEL) agent.reward(112);
#endif // STRATEGY_VIEW
#ifdef ATTRITION_XP_VIEW
        // A single share earned by a living student. Exclude excess XP lost
        // on promotion and XP that cannot be used without a building.
        if(!ep.m[M_mizrael_episodes]) {
            int best=0;
            for(int i=0;i<6;i++) if((b.active&bit(i)) && large_student(p.id(i))) {
                int k=p.id(i),earned=max(1,b.share-b.revived_at.get(i));
                int room=unit_threshold[k]-p.exp(i)-int(!promotion(p,k));
                best=max(best,min(earned,room));
            }
            ep.m[M_personal_xp]+=best;
#ifdef FOCUSED_XP_VIEW
            // Before victory() increments the field total. Count every
            // recruit, including casualties, so losing a unit gains nothing.
            if(ep.victories<40) {
                int members=1+ep.m[M_hires];
                if(best>0 && members>1) ep.m[M_company_credit]+=400/(members*members);
                ep.m[M_armor_reserve]+=min(3,potion_count(p,5));
            }
#endif // FOCUSED_XP_VIEW
        }
#endif // ATTRITION_XP_VIEW
        #pragma unroll
        for(int i=0;i<6;i++) if(b.active&bit(i)) grant_xp(p,ep,i,b.share-b.revived_at.get(i),false,b.tome_xp(),b.master_xp);
        return 1;
    }
    if(!p.hp.any()) return -1;
    if(b.active) return -2;
    ++ep.m[M_retreats];
    return 0;
}

#ifdef SUSTAIN_VIEW
D void arrival(const Combat &b,const Party &p,Episode &ep,int i);
#endif // SUSTAIN_VIEW

#ifdef LEGIONS_SAGA
SG_FN void sg_reward_battle(Episode &ep,const Combat &b,const Party &p,int result);
#endif
template<bool learn>
D int battle(int g,Party &p,Agent &agent,Random &r,Episode &ep,int summoned_unit=0) {
#ifdef WORLD_MAGIC
    Party saved;
    if(summoned_unit) {
        saved=p;
        p=Party{};
        p.units=p.hp=Six{};
        p.skills=0;
        p.inv=p.more=p.hands=p.carried=0;
        int slot=unit_size[summoned_unit]==2 || unit_source[summoned_unit]==S_WEAPON?0:3;
        p.place(slot,summoned_unit,unit_hp[summoned_unit]);
        p.leader=slot;
        EVENT(39,g,summoned_unit);
    }
#if defined(BROKEN_SEAL) || defined(LEGIONS_SAGA)
    Combat b(g,p,ep.roster(g),ep.formation(g),ep.health(g));
    b.fortification=ep.defense(g);
#else
    Combat b(g,p,enemy_id[g],enemy_slot[g],ep.health(g));
#endif
    b.prepare_map(p,ep,summoned_unit!=0);
#ifdef BROKEN_SEAL
    int mover=salt_mobile_index[g];
    if(mover>=0 && ep.promises[mover]) {
        int spell=ep.promises[mover]-1;
        if(spell==0) b.hex.armor+=10;
        if(spell==2) b.hex.power*=1.1f;
        if(spell==5) b.hex.speed*=1.15f;
        if(spell==10 && !summoned_unit) {b.blessed=b.active;b.boon.accuracy*=.9f;}
    }
#endif
    Six original=p.units;
#else
    Combat b(g,p);
    if(g==RUIN_FIRST) b.foes=unpack_six(ep.ruin_hp0);
    if(g==RUIN_FIRST+1) b.foes=unpack_six(ep.ruin_hp1);
#endif
#ifdef SUSTAIN_VIEW
    // Use the combat snapshot after gear and map spells, before the first turn.
    if(!summoned_unit && g==MIZRAEL && ep.m[M_mizrael_fights]==1) {
        #pragma unroll
        for(int i=0;i<6;i++) if(b.active&bit(i)) arrival(b,p,ep,i);
        ep.m[M_first_regenerating]=ep.m[M_first_safe_heal_power]>=mitigated(b.strength(0)+5,50);
    }
#endif // SUSTAIN_VIEW
#ifndef MARCH_CAMPAIGN
    int rounds=ep.init_rounds;
#endif
#ifdef HERO_EQUIPMENT
    if(!summoned_unit && p.alive() && (p.kit.data&0xffffffffffull)) ep.m[M_gear_begin]=1;
#endif
#ifdef LEGIONS_SAGA
    if(ep.automatic && ep.curse(p.identity)) {
        b.blessed=b.active;
        b.boon.read(ep.curse(p.identity));
    }
    if(!ep.automatic && !ep.defending && !summoned_unit && ep.ai_spell>0) {
        b.blessed=b.active;
        if(ep.ai_spell==1) b.boon.accuracy*=.9f;
        else if(ep.ai_spell==2) b.hex.power*=1.1f;
        else if(ep.ai_spell==3) b.hex.armor+=10;
        else b.hex.speed*=1.15f;
    }
#endif
#ifdef CUDA_PROFILE
    if(agent.step) {
        auto &q=*agent.step;
        q.combat=&b;q.fighters=&p;q.actor=-1;q.round=0;
        q.encounter(b);
    }
#endif // CUDA_PROFILE
    int result=fight<learn>(b,p,agent,r,ep);
#ifdef CUDA_PROFILE
    if(agent.step) {
        auto &q=*agent.step;
        q.resolve(result,b,p);
        q.combat=nullptr;q.fighters=nullptr;q.order=nullptr;q.actor=-1;q.round=0;
    }
#endif // CUDA_PROFILE
#ifdef WORLD_MAGIC
    if(result!=1) {
        ep.set_health(g,b.persistent_hp());
    }
#ifdef LEGIONS_SAGA
    if(!summoned_unit) sg_reward_battle(ep,b,p,result);
#endif
    if(summoned_unit) {
        p=saved;
        ++ep.m[result>0?M_summon_wins:result<0?M_summon_losses:M_summon_retreats];
        EVENT(40,g,result,b.foes.lo);
        return result;
    }
    if(BOOK_HEALTH && b.boon.health) {
        #pragma unroll
        for(int i=0;i<6;i++) if((b.blessed&bit(i)) && p.life(i) && p.id(i)==original.get(i)) {
            int hp=max(0,p.life(i)-b.boon.health);
            p.hp.set(i,hp);
            ep.m[M_deaths]+=hp==0;
        }
        if(!p.hp.any() && result==0) result=-1;
    }
#endif
    if(!p.alive()) p.hands=0;
#ifndef WORLD_MAGIC
    if(result==0 && g>=RUIN_FIRST && g<MIZRAEL) {
        if(g==RUIN_FIRST) ep.ruin_hp0=b.persistent_hp();
        else ep.ruin_hp1=b.persistent_hp();
    }
#endif
#ifndef MARCH_CAMPAIGN
    if(g==MIZRAEL) {
        int damage=unit_hp[U_MIZRAEL]-lane(b.foes,0);
        ep.m[M_mizrael_rounds]+=ep.init_rounds-rounds;
#ifdef ATTRITION_XP_VIEW
        int span=ep.init_rounds-rounds;
        ep.m[M_max_guardian_hit_rounds]=max(ep.m[M_max_guardian_hit_rounds],(damage<<8)+span);
        ep.m[M_max_guardian_rounds]=max(ep.m[M_max_guardian_rounds],span);
#endif // ATTRITION_XP_VIEW
#ifdef HEALER_GROWTH_VIEW
        int span=ep.init_rounds-rounds;
        ep.m[M_max_guardian_hit_rounds]=max(ep.m[M_max_guardian_hit_rounds],(damage<<8)+span);
        ep.m[M_max_guardian_rounds]=max(ep.m[M_max_guardian_rounds],span);
#endif // HEALER_GROWTH_VIEW
        ep.m[M_mizrael_retreats]+=result==0;
        if(ep.m[M_mizrael_fights]==1) ep.m[M_mizrael_first_damage]=damage;
        ep.m[M_mizrael_peak_damage]=max(ep.m[M_mizrael_peak_damage],damage);
        ep.m[M_mizrael_half]|=2*damage>=unit_hp[U_MIZRAEL];
    }
#endif
    return result;
}
