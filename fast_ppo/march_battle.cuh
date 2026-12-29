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
D int strike(Random &r,int power_in,int accuracy) {
    if(accuracy==80) return r.hit(power_in);
    return connects(r,accuracy) ? power_in+r.range(6):0;
}
D int reachable(int actor,int live) {
    int line=col(actor);
    int near=line==1?7:(line==0?3:6);
    int front=(live&7)?(live&7):(live&56);
    int matched=front & (near|(near<<3));
    return matched?matched:front;
}
D int alive_enemies(u64 h) {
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
    Six forms,revived_at;
    u64 foes,ids;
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
#ifdef STRATEGY_VIEW
    bool denied_turn=false;
#endif // STRATEGY_VIEW
    bool claw;

    D Combat(int g,const Party &p):Combat(g,p,enemy_id[g],enemy_slot[g],enemy_health[g]) {}
    D Combat(int g,const Party &p,u64 roster,int formation,u64 health):
        forms(p.units),foes(health),ids(roster),group(g),slots(formation),
        fortification(g==MIZRAEL?EMPIRE_ARMOR:((g>=CITY_FIRST && g<RUIN_FIRST)?city_bonus[g-CITY_FIRST]:(g>=CAMPS?city_bonus[g-CAMPS]:0))),
        active(p.live()),claw(p.claw()) {
        #pragma unroll
        for(int i=0;i<6;i++) {
            ally_wards=put(ally_wards,i,ward_flags(p.id(i)),8);
            foe_wards=put(foe_wards,i,ward_flags(enemy(i)),8);
        }
    }
    D int enemy(int i) const {return lane(ids,i);}
    D int slot(int i) const {return (slots>>(4*i))&15;}
    D int role(int i) const {return (imp&bit(i))?0:unit_role[enemy(i)];}
    D int strength(int i) const {
        if(imp&bit(i)) return unit_size[enemy(i)]==2?30:20;
        return multiplied(unit_damage[enemy(i)],100+byte(buff,i)-33*bool(foe_weak&bit(i)));
    }
    D int effects(int i,const Party &p) const {
        return byte(forms,i)==p.id(i)?p.buffs(i):0;
    }
    D int armor(int i,const Party &p) const {
        int f=effects(i,p);
        return min(90,max(0,int(unit_armor[byte(forms,i)])+50*(f&1)+10*int(bool(f&64))-byte(broken,i)));
    }
    D int accuracy(int i,const Party &p) const {
        int k=byte(forms,i);
        return multiplied(unit_accuracy[k],(effects(i,p)&2)?130:100,100);
    }
    D int hero_attack(int i,const Party &p) const {
        int k=byte(forms,i),f=effects(i,p);
        int base=multiplied(unit_damage[k],100+byte(boosts,i)+30*bool(f&4)+15*bool(f&32)-33*bool(weak&bit(i)));
        return (i==p.leader && claw && !(ally_imp&bit(i)))?min(300,(base*14+5)/10):base;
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
        return mitigated(power_in,fortification+((imp&bit(i))?0:unit_armor[enemy(i)])-byte(foe_broken,i),enemy_guard&bit(i));
    }
    D void wound(int i,int damage,Episode &ep) {
        int absorbed=damage-protected_damage(i,damage);
        ep.m[M_armored_damage_blocked]+=absorbed;
        foes-=u64(min(lane(foes,i),damage-absorbed))<<(10*i);
    }
    D void credit(int before) {
        // Summons vanish with their own caster, even in a mixed patrol.
        int after=alive_enemies(foes);
        if(summoned && before!=after) {
            #pragma unroll
            for(int j=0;j<6;j++) if((summoned&bit(j)) && !(after&bit(byte(owner,j)))) foes=put(foes,j,0,10);
        }
        int killed=before & ~alive_enemies(foes) & ~summoned & ~killed_before;
        if(!killed) return;
        killed_before|=killed;
        int packet=0;
        #pragma unroll
        for(int i=0;i<6;i++) if(killed&bit(i)) packet+=unit_exp[enemy(i)];
        // The current living, non-escaped units have shared every packet.
        // On escape the personal amount is committed immediately.
        share+=packet/max(1,__popc(active&~conjured));
    }
    D int priority(const Party &p,int targets_here,int power_in,bool ranged) const {
        int best=-1,score=-100000;
        #pragma unroll
        for(int i=0;i<6;i++) if(targets_here&bit(i)) {
            int k=byte(forms,i), hp=p.life(i);
            int ar=armor(i,p);
            if(defending&bit(i)) ar=min(90,ar+(100-ar)/2);
            int eff=hp+hp*ar/100;
            bool kill=eff<=power_in;
            int value=(unit_role[k] && unit_size[k]==1)?
                unit_exp[k]*(unit_primary[k]==22?9:(unit_primary[k]==9?8:1)):(kill?eff:-eff);
            int priority_here=kill?(10000+value):(ranged?value:-eff);
            if(priority_here>score) {best=i;score=priority_here;}
        }
        return best;
    }
    D int speed(int who,const Party &p) const {
        int k=byte(forms,who);
        int f=effects(who,p);
        int base=who==p.leader && claw && !(ally_imp&bit(who))?75:int(unit_initiative[k]);
        return multiplied(base,100+30*bool(f&8)+15*bool(f&16),150);
    }
    D int enemy_speed(int i) const {
        return (imp&bit(i))?(unit_size[enemy(i)]==2?50:30):unit_initiative[enemy(i)];
    }
};

// The high bits give the usual +0..9 initiative. The remaining random bits
// break ties. Store 12 regular and up to 6 deferred turns separately.
#ifdef RECORD_MARCH
D void chronicle(Episode &ep,const Party &p,const Combat &b,int event,int a=0,int detail=0,u64 foes=0) {
    if(!ep.trace || ep.written>=32768) return;
    ep.record(p,event,a,detail,b.foes);
    u64 *x=ep.trace+24*(ep.written-1);
    x[11]=b.ids;
    x[12]=u32(b.slots) | (u64(b.stone)<<32) | (u64(b.imp)<<40) |
          (u64(b.foe_dot.mask())<<48) | (u64(b.enemy_guard)<<56);
    x[13]=b.forms.lo;
    x[14]=b.defending | (u64(b.escaped)<<8) | (u64(b.paralyzed)<<16) |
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


D void dismiss_conjured(Combat &b,Party &p,int source) {
    if(!b.conjured) return;
    #pragma unroll 1
    for(int j=0;j<6;j++) if((b.conjured&bit(j)) && (source<0 || byte(b.conjurer,j)==source)) {
        b.conjured&=~bit(j);
        b.active&=~bit(j);
        p.hp.set(j,0);
        b.forms.set(j,0);
        b.ally_dot.clean(j);
        b.paralyzed&=~bit(j);
        b.fleeing&=~bit(j);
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
        b.defending&=~bit(i);
        b.paralyzed&=~bit(i);
        b.ally_dot.clean(i);
        b.forms.set(i,p.id(i));
        b.ally_imp&=~bit(i);
        if(b.conjured&bit(i)) {b.conjured&=~bit(i);return;}
        dismiss_conjured(b,p,i);
        ++ep.m[M_deaths];
        if(learn) agent.reward(-96);
    }
}

D int worst_ally(u64 health,u64 ids,int alive) {
    int best=-1,numer=1,denom=1;
    #pragma unroll
    for(int j=0;j<6;j++) if(alive&bit(j)) {
        int h=lane(health,j),cap=unit_hp[lane(ids,j)];
        if(h*denom<cap*numer) {best=j;numer=h;denom=cap;}
    }
    return best;
}
D int worst_friend(const Party &p,const Combat &b,int alive) {
    int best=-1,numer=1,denom=1;
    #pragma unroll
    for(int j=0;j<6;j++) if(alive&bit(j)) {
        int h=p.life(j),cap=unit_hp[b.forms.get(j)];
        if(h*denom<cap*numer) {best=j;numer=h;denom=cap;}
    }
    return best;
}

D int wight_target(const Combat &b,int targets) {
    int best=-1,score=-1;
    #pragma unroll
    for(int j=0;j<6;j++) if(targets&bit(j)) {
        int k=b.forms.get(j);
        if(!unit_lower[k]) continue;
        int v=10000*unit_level[k]+unit_exp[k]+100000*!(b.fleeing&bit(j));
        if(v>score) {best=j;score=v;}
    }
    return best;
}
D void transform(Combat &b,Party &p,int i,int next) {
    int k=b.forms.get(i);
    if(!next || !p.life(i)) return;
    b.forms.set(i,next);
    p.hp.set(i,scaled_hp(p.life(i),unit_hp[k],unit_hp[next]));
    b.ally_wards=put(b.ally_wards,i,ward_flags(next),8);
}
D void surrender_spell(Combat &b,int source) {
    #pragma unroll
    for(int j=0;j<6;j++) if(byte(b.par_source,j)==source) b.paralyzed&=~bit(j);
}
D void petrify(Combat &b,int i,int who) {
    b.stone|=bit(i);
    b.stone_source=put(b.stone_source,i,who,8);
}
D void stun(Combat &b,int j,int source) {
    b.paralyzed|=bit(j);
    b.par_source=put(b.par_source,j,source,8);
}

// Two reserved battle items. The same turn cannot also deal damage or wait.
// Dead permanent allies can be revived with 1 HP. They earn XP from then on.
template<bool learn>
D bool battle_item(Combat &b,Party &p,Agent &agent,Random &r,Episode &ep) {
    if(!p.hands || ep.capped()) return false;
    int injured=0,dead=0,severe=0;
    #pragma unroll
    for(int i=0;i<6;i++) if(p.id(i)) {
        if(!p.life(i) && !(b.escaped&bit(i))) dead|=bit(i);
        else if((b.active&bit(i)) && p.life(i)<unit_hp[b.forms.get(i)]) {
            injured|=bit(i);
            if(3*p.life(i)<unit_hp[b.forms.get(i)]) severe|=bit(i);
        }
    }
    int choices=0;
    #pragma unroll
    for(int j=0;j<2;j++) {
        int item=p.hand(j);
        if(item && potion_count(p,item)>0 && (item==4?dead:injured)) choices|=bit(j);
    }
    if(!choices) return false;
    int flags=bool(severe)+2*bool(severe&bit(p.leader))+4*bool(dead)+8*(b.group==MIZRAEL)
              +16*bool(injured&bit(p.leader));
    int s=USE_ID+choices+4*p.hand(0)+20*p.hand(1)+100*flags;
    int a=choice<learn>(agent,r,ep,s,-1,true);
    if(a==0 || ep.capped()) return false;
    int hand=a-1,item=p.hand(hand),targets=item==4?dead:injured;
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
    int i=(targets&(targets-1))?choice<learn>(agent,r,ep,SLOT_ID+targets+64*(hint+1+7*(item==4?10:9)),-2,true):first(targets);
    if(!(targets&bit(i)) || !potion_count(p,item)) return false;
    int delta=item==4?1:min(int(unit_hp[b.forms.get(i)])-p.life(i),50<<(item-1));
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
    p.hands&=~(15<<(4*hand));
    p.inv-=flag64(4*(item-1));
    ++ep.m[M_potion_50+item-1];
    ++ep.m[M_combat_50+item-1];
    ep.m[M_combat_user]=1;
    LOG(30,hand+(item<<8),i);
    return true;
}

D int summon(Combat &b,Random &r,Episode &ep,int source) {
    int live=alive_enemies(b.foes),occupied=b.foe_slots(live),k=b.enemy(source);
    #pragma unroll
    for(int i=0;i<6;i++) if((live&bit(i)) && unit_size[b.enemy(i)]==2) occupied|=bit(b.slot(i)+3);
    int made=0;
    #pragma unroll 1
    for(int s=0;s<6;s++) {
        if(occupied&bit(s)) continue;
        bool large=s<3 && !(occupied&bit(s+3)) && conjure_count2[k];
        int n=large?conjure_count2[k]:conjure_count1[k];
        if(!n) continue;
        int unit=lane(large?conjure2[k]:conjure1[k],r.range(n));
        int i=first(63&~live),key=bit(i);
        occupied|=bit(s);
        if(large) occupied|=bit(s+3);
        live|=key;
        b.foes=put(b.foes,i,unit_hp[unit],10);
        b.ids=put(b.ids,i,unit,10);
        b.slots=int(put(b.slots,i,s,4));
        b.fresh|=key;
        b.summoned|=key;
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

D int support(int who,Combat &b,Episode &ep) {
    int k=b.enemy(who),cl=unit_primary[k],num=unit_number[k],live=alive_enemies(b.foes);
    int best=-1,priority=-1;
    if(cl==8 || cl==19) {
        #pragma unroll
        for(int i=0;i<6;i++) if((live&bit(i)) && i!=who && unit_damage[b.enemy(i)]
                             && unit_role[b.enemy(i)]!=3 && !(b.imp&bit(i))) {
            if(cl==19 && (!(b.acted&bit(i)) || b.add_turns&bit(i))) continue;
            if(cl==8 && byte(b.buff,i)) continue;
            int value=unit_exp[b.enemy(i)];
            if(value>priority) {best=i;priority=value;}
        }
        if(best>=0) {
            if(cl==8) b.buff=put(b.buff,best,num==33?25:num==34?50:num==35?75:100,8);
            else {b.extra=best;b.add_turns|=bit(best);}
            return best;
        }
    }
    if(cl==6 || cl==24) best=worst_ally(b.foes,b.ids,live);
    if(unit_second[k]==14) {
        // Only permanent dead fighters. Restoring one does not issue XP twice.
        #pragma unroll
        for(int i=0;i<6;i++) if(b.enemy(i) && !(live&bit(i)) && !(b.summoned&bit(i))
                              && unit_exp[b.enemy(i)]>priority) {
            best=i;priority=unit_exp[b.enemy(i)];
        }
        if(priority>=0) {
            b.foes=put(b.foes,best,max(1,int(unit_hp[b.enemy(best)])/2),10);
            b.fresh|=bit(best);
            return best;
        }
    }
    int cleanse=unit_second[k]==16?(b.foe_dot.mask()|b.stone|b.imp)&live:0;
    if(best<0 && cleanse) best=first(cleanse);
    int protection=cl==24?(num==8034?S_FIRE:num==8035?S_AIR:S_FIRE|S_AIR|S_WATER|S_EARTH):0;
    if(protection && best<0) {
        #pragma unroll
        for(int i=0;i<6;i++) if((live&bit(i)) && (byte(b.foe_wards,i)&protection)!=protection) best=i;
    }
    if(best<0) return -1;
    #pragma unroll
    for(int i=0;i<6;i++) if((live&bit(i)) && (unit_reach[k]==1 || best==i)) {
        if(cl==6 || cl==24)
            b.foes=put(b.foes,i,min(int(unit_hp[b.enemy(i)]),lane(b.foes,i)+unit_damage[k]),10);
        if(protection) b.foe_wards|=u64(protection)<<(8*i);
        if(cleanse&bit(i)) {
            b.foe_dot.clean(i);
            b.stone&=~bit(i);
            b.imp&=~bit(i);
        }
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
    if(b.stone&key) {
#ifdef STRATEGY_VIEW
        b.denied_turn=true;
#endif // STRATEGY_VIEW
        ep.m[M_guardian_skips]+=b.group==MIZRAEL;
        b.stone&=~key;LOG(25,i,byte(b.stone_source,i));return;
    }
    if((b.imp&key) && r.range(100)<11+10*(round-byte(b.changed_at,i))) b.imp&=~key;
    ++ep.enemy_actions;
    bool natural=!(b.imp&key);
    int cl=natural?unit_primary[k]:1;
    if(cl==17) {
        int count=summon(b,r,ep,i);
        if(!count) b.enemy_guard|=key;
        LOG(20,i,count);
        return;
    }
    if(cl==20) {
        // Copy a living single-cell hitter. Preserve the unit's health fraction.
        int best=0;
        #pragma unroll
        for(int j=0;j<6;j++) if((b.active&bit(j)) && unit_size[b.forms.get(j)]==1) {
            int z=unit_base[b.forms.get(j)];
            if(unit_primary[z]==1 && unit_damage[z]>unit_damage[best]) best=z;
        }
        if(best) {
            b.foes=put(b.foes,i,scaled_hp(lane(b.foes,i),unit_hp[k],unit_hp[best]),10);
            b.ids=put(b.ids,i,best,10);
            b.foe_wards=put(b.foe_wards,i,unit_ward[best],8);
        } else b.enemy_guard|=key;
        LOG(33,i,best);
        return;
    }
    if(natural && unit_role[k]==3) {
        int j=support(i,b,ep);
        if(j<0) b.enemy_guard|=key;
        LOG(21,i,j);
        return;
    }
    int repeats=1+(natural && unit_twice[k]);
    #pragma unroll 1
    for(int rep=0;rep<repeats && b.active;rep++) {
        int targets=b.targets(i);
        if(!targets) {b.enemy_guard|=key;LOG(27,i,0);return;}
        int power_in=b.strength(i);
        int accuracy=natural?unit_accuracy[k]:(unit_size[k]==2?70:80);
        int primary=natural?unit_source[k]:S_WEAPON;
        int target=-1,loss=0;
        if(b.role(i)!=2) {
            if(natural && unit_second[k]==18) target=wight_target(b,targets);
            if(target<0) target=b.priority(p,targets,power_in,b.role(i)==1);
            targets=bit(target);
        }
        #pragma unroll 1
        while(targets) {
            int j=first(targets),v=b.forms.get(j),mask=bit(j);
            targets&=targets-1;
            if((cl==3 || cl==9) && round>=40) continue;
            if(!connects(r,accuracy) || resisted(b.ally_wards,j,v,primary)) continue;
            if(cl==3 || cl==9) {stun(b,j,i);continue;}
            if(cl==7) {b.fleeing|=mask;continue;}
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
            int hit=power_in+r.range(6);
            int amount=mitigated(hit,b.armor(j,p),b.defending&mask);
            if(learn && b.group==MIZRAEL && ep.m[M_mizrael_fights]==1 && round==0 &&
               (b.effects(j,p)&1) && amount<p.life(j)) {
                int no_dose=int(unit_armor[v])+10*int(bool(b.effects(j,p)&64))-byte(b.broken,j);
                if(mitigated(hit,no_dose,b.defending&mask)>=p.life(j)) ++ep.saved_by_dose;
            }
#else // SURVIVAL_VIEW
            int amount=mitigated(power_in+r.range(6),b.armor(j,p),b.defending&mask);
#endif // SURVIVAL_VIEW
            loss+=min(amount,p.life(j));
            if(b.group==MIZRAEL) {
                ++ep.m[M_guardian_hits];
                ep.m[M_guardian_kills]+=amount>=p.life(j);
            }
            hurt<learn>(b,p,agent,ep,j,amount);
            int second=natural?unit_second[k]:0;
            if(!p.life(j) || !second || !amount || !connects(r,unit_chance[k])) continue;
            if((second==3 || second==9) && round>=40) continue;
            if((second==12 && unit_antitoxin[v]) || resisted(b.ally_wards,j,v,unit_source2[k])) continue;
            if(second==3 || second==9) stun(b,j,i);
            else if(second==7) b.fleeing|=mask;
            else if(second==10) b.weak|=mask;
            else if(second==11) b.slow|=mask;
            else if(second==18 && unit_lower[v]) {transform(b,p,j,unit_lower[v]);++ep.m[M_degraded];}
            else if(second==25 && !unit_shatterproof[v]) b.broken=put(b.broken,j,min(90,byte(b.broken,j)+unit_secondary[k]),8);
            else if(second==12 || second==13 || second==23)
                b.ally_dot.set(second==12?0:second==13?1:2,j,round,unit_secondary[k]);
        }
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
        if(cl==3 || cl==9) {LOG(22,i,b.paralyzed);}
        else {LOG(12,i,target);}
    }
    if(byte(b.buff,i)<75) b.buff=put(b.buff,i,0,8);
}

template<bool learn>
D bool copy_form(int who,Combat &b,Party &p,Agent &agent,Random &r,Episode &ep) {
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
    LOG(13,who,a,b.foes);
    return true;
}

// Support actions use the same six selectable slots as ordinary attacks.
D int aid_targets(int who,const Combat &b,const Party &p) {
    int k=b.forms.get(who),cl=unit_primary[k],mask=0;
    if(cl==17) return 63&~(p.occupied()|(p.large()<<3)|b.conjured);
    #pragma unroll 1
    for(int i=0;i<6;i++) {
        int f=bit(i),v=b.forms.get(i);
        if(!(b.active&f)) {
            if(unit_second[k]==14 && p.id(i) && !p.life(i) &&
               !(b.revived_once&f) && !(b.escaped&f)) mask|=f;
            continue;
        }
        bool cleanse=unit_second[k]==16 && ((b.ally_dot.mask()|b.paralyzed|b.ally_imp)&f);
        if(cl==8 || cl==19) {
            bool hitter=i!=who && unit_damage[v] && unit_role[v]!=3;
            if(cl==8 && ((hitter && !byte(b.boosts,i)) || cleanse)) mask|=f;
            if(cl==19 && hitter && (b.allied_acted&f) && !(b.allied_bonus&f)) mask|=f;
        } else if(p.life(i)<unit_hp[v] || cleanse || cl==24) mask|=f;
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
            1000-1000*p.life(j)/max(1,int(unit_hp[v]));
        if(value>score) {score=value;best=j;}
    }
    return best+1;
}
D void aid(int who,int a,Combat &b,Party &p,Episode &ep) {
    int k=b.forms.get(who),cl=unit_primary[k],num=unit_number[k];
    if(cl==17) {
        // The Imperial Elementalist summons one temporary air elemental.
        int v=U_AIR_ELEMENTAL;
        b.forms.set(a,v);p.hp.set(a,unit_hp[v]);
        b.ally_wards=put(b.ally_wards,a,ward_flags(v),8);
        b.conjurer=put(b.conjurer,a,who,8);
        b.conjured|=bit(a);
        b.active|=bit(a);
        b.raised|=bit(a);
        ++ep.m[M_allied_summons];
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
        p.hp.set(a,max(1,int(unit_hp[p.id(a)])/2));
        b.active|=bit(a);b.raised|=bit(a);b.revived_once|=bit(a);
        b.revived_at.set(a,b.share);
        ++ep.m[M_patriarch_revives];
        return;
    }
    int amount=b.hero_attack(who,p);
    #pragma unroll 1
    for(int i=0;i<6;i++) if((b.active&bit(i)) && (unit_reach[k]==1 || a==i)) {
        int v=b.forms.get(i);
        if(cl==8) {
            if(unit_damage[v] && unit_role[v]!=3 && !byte(b.boosts,i)) {
                b.boosts=put(b.boosts,i,num==33?25:num==34?50:num==35?75:100,8);
                ++ep.m[M_allied_damage_boosts];
            }
        } else {
            int restored=min(int(unit_hp[v])-p.life(i),amount);
            p.hp.set(i,p.life(i)+restored);
            ep.m[M_healed_by_units]+=restored;
        }
        if(unit_second[k]==16) {
            b.ally_dot.clean(i);b.paralyzed&=~bit(i);
            if((b.ally_imp&bit(i)) && p.id(i)) {
                transform(b,p,i,p.id(i));
                b.ally_imp&=~bit(i);
            }
        }
        if(cl==24) b.ally_wards|=u64(num==8034?S_FIRE:num==8035?S_AIR:S_FIRE|S_AIR|S_WATER|S_EARTH)<<(8*i);
    }
}

D int tactical_id(int who,const Combat &b,const Party &p,int targets,bool area,bool delayed) {
    int k=byte(b.forms,who), damage=b.hero_attack(who,p);
    int h=p.life(who);
    int flags=delayed | ((2*h<=unit_hp[k])<<1) | ((who==p.leader)<<2) | (area<<3);
    if(unit_role[k]==3 || unit_primary[k]==17)
        return NAV+448*flags+64*aid_hint(who,b,p,targets)+targets;
    int hint=0,best=-100000;
    #pragma unroll
    for(int j=0;j<6;j++) if(targets&bit(j)) {
        int e=b.enemy(j);
        bool immune=(immune_to(e,k) && !(b.imp&bit(j))) || (e==U_MIZRAEL && unit_primary[k]==22);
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
    if(unit_role[k]==3 || cl==17) {aid(who,a,b,p,ep);return;}
    int live=alive_enemies(b.foes),accuracy=b.accuracy(who,p),loss=0;
    int selected=unit_role[k]==2?live:bit(a);
    #pragma unroll 1
    while(selected) {
        int i=first(selected),e=b.enemy(i),key=bit(i);
        selected&=selected-1;
        if(e==U_MIZRAEL && cl==22) continue;
        if((cl==3 || cl==9) && round>=40) continue;
        if(!connects(r,accuracy) || (!(b.imp&key) && resisted(b.foe_wards,i,e,unit_source[k]))) continue;
        if(cl==3 || cl==9 || cl==7) {petrify(b,i,who);continue;}
        if(cl==22) {b.imp|=key;b.changed_at=put(b.changed_at,i,round,8);continue;}
        int before=lane(b.foes,i);
        b.wound(i,damage+r.range(6),ep);
        int dealt=before-lane(b.foes,i);
        loss+=dealt;
        if(who==p.leader && b.claw) ++ep.m[M_artifact_hits];
        if(unit_size[e]==2) ++ep.m[M_big_hits];
        int second=unit_second[k];
        if(!second || !dealt || !lane(b.foes,i) || (second!=25 && !connects(r,unit_chance[k]))) continue;
        if(!(b.imp&key) && ((second==12 && unit_antitoxin[e]) || resisted(b.foe_wards,i,e,unit_source2[k]))) continue;
        if(second==12 || second==13 || second==23)
            b.foe_dot.set(second==12?0:second==13?1:2,i,round,unit_secondary[k]);
        if((second==3 || second==9) && round<40) petrify(b,i,who);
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
    ep.m[M_damage_done]+=loss;
    if(cl==2 || cl==15) {
        int healed=min(int(unit_hp[k])-p.life(who),loss/2);
        p.hp.set(who,p.life(who)+healed);
        ep.m[M_healed_by_units]+=healed;
        int others=b.active&~bit(who);
        if(cl==15 && others) {
            int per=(loss/2-healed)/__popc(others);
            #pragma unroll 1
            for(int j=0;j<6;j++) if(others&bit(j)) {
                int add=min(int(unit_hp[b.forms.get(j)])-p.life(j),per);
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
    if(b.conjured&bit(who)) {
        b.conjured&=~bit(who);
        b.forms.set(who,0);p.hp.set(who,0);
        return;
    }
    dismiss_conjured(b,p,who);
    b.escaped|=bit(who);
    grant_xp(p,ep,who,b.share-b.revived_at.get(who),true);
    ++ep.m[M_escaped];
    LOG(14,who);
}

template<bool learn>
D void turn(int who,bool delayed,int round,Turns &order,Combat &b,
            Party &p,Agent &agent,Random &r,Episode &ep) {
    int self=bit(who);
    if(!(b.active&self) || (b.raised&self)) return;
    if(b.stone) {
        #pragma unroll
        for(int i=0;i<6;i++) if(byte(b.stone_source,i)==who) b.stone&=~bit(i);
    }
    if(!delayed) {
        int dot=b.ally_dot.tick(who,round,r);
        if(dot) {
            hurt<learn>(b,p,agent,ep,who,dot);
            LOG(32,who,dot);
            if(!p.life(who)) return;
        }
    }
    if(b.paralyzed&self) {b.paralyzed&=~self;LOG(26,who);return;}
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
        if(battle_item<learn>(b,p,agent,r,ep) || ep.capped()) return;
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
        int s=tactical_id(who,b,p,targets,unit_role[k]==2,delayed||repeat||bool(b.allied_bonus&self));
        int a=choice<learn>(agent,r,ep,s,-2,true);
        if(a==6) {b.defending|=self;++ep.guards;}
        else if(a==7) {order.wait(who);++ep.m[M_waits];}
        else if(a==8) {b.fleeing|=self;++ep.m[M_retreat_orders];}
        else {
            attack(who,a,round,b,p,r,ep);
            b.allied_acted|=self;
            if(byte(b.boosts,who)<75) b.boosts=put(b.boosts,who,0,8);
        }
        LOG(11,who,a);
        if(a>=6) break;
    }
}

// 1 victory, 0 at least one survivor escaped, -1 party wiped, -2 episode limit.
template<bool learn>
D int fight(Combat &b,Party &p,Agent &agent,Random &r,Episode &ep) {
    int g=b.group;
    ++ep.m[M_battle_count];
    if(g==DRAGONS) ++ep.m[M_dragon_encounters];
    if(g>=DRAGONS && g<MASTER && __popc(b.active)>=4 && p.level()>=4) ++ep.m[M_boss_ready];
    LOG(9,g,0,b.foes);
    #pragma unroll 1
    for(int i=0;i<6 && !ep.capped();i++) if((b.active&bit(i)) && unit_base[p.id(i)]==16)
        copy_form<learn>(i,b,p,agent,r,ep);
    #pragma unroll 1
    for(int round=0;round<77 && b.active && b.foes && !ep.capped();round++) {
        if(round==75) {
            if(learn) agent.reward(-256);
            ++ep.m[M_forced];
        }
        b.fresh=b.acted=b.add_turns=b.raised=0;
        b.allied_acted=b.allied_bonus=0;
        Turns order;
        order.start(b,p,r);
        b.slow=b.foe_slow=0;
        ++ep.init_rounds;
        LOG(10,round,0,b.foes);
        #pragma unroll 1
        for(int t=0;t<order.count && b.active && b.foes && !ep.capped();t++) {
            int who=order.at(t);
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
    dismiss_conjured(b,p,-1);
    // Copy and Wight transformations expire before any promoted form is applied.
    #pragma unroll
    for(int i=0;i<6;i++) if(p.id(i)!=byte(b.forms,i))
        p.hp=put(p.hp,i,scaled_hp(p.life(i),unit_hp[byte(b.forms,i)],unit_hp[p.id(i)]),10);
    if(!b.foes) {
#ifdef STRATEGY_VIEW
        // A single bonus for a victory in which an enemy missed a turn.
        // Repeated stalls, retreats and losses cannot collect it.
        if(learn && b.denied_turn && g!=MIZRAEL) agent.reward(112);
#endif // STRATEGY_VIEW
        #pragma unroll
        for(int i=0;i<6;i++) if(b.active&bit(i)) grant_xp(p,ep,i,b.share-b.revived_at.get(i),false);
        return 1;
    }
    if(!p.hp.any()) return -1;
    if(b.active) return -2;
    ++ep.m[M_retreats];
    return 0;
}

template<bool learn>
D int battle(int g,Party &p,Agent &agent,Random &r,Episode &ep) {
    Combat b(g,p);
    if(g==RUIN_FIRST) b.foes=ep.ruin_hp0;
    if(g==RUIN_FIRST+1) b.foes=ep.ruin_hp1;
    int rounds=ep.init_rounds;
    int result=fight<learn>(b,p,agent,r,ep);
    if(!p.alive()) p.hands=0;
    if(result==0 && g>=RUIN_FIRST && g<MIZRAEL) {
        if(g==RUIN_FIRST) ep.ruin_hp0=b.foes;
        else ep.ruin_hp1=b.foes;
    }
    if(g==MIZRAEL) {
        int damage=unit_hp[U_MIZRAEL]-lane(b.foes,0);
        ep.m[M_mizrael_rounds]+=ep.init_rounds-rounds;
        ep.m[M_mizrael_retreats]+=result==0;
        if(ep.m[M_mizrael_fights]==1) ep.m[M_mizrael_first_damage]=damage;
        ep.m[M_mizrael_peak_damage]=max(ep.m[M_mizrael_peak_damage],damage);
        ep.m[M_mizrael_half]|=2*damage>=unit_hp[U_MIZRAEL];
    }
    return result;
}
