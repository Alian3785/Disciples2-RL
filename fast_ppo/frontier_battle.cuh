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
    return (unit_fire[source] && unit_fire_immune[victim]) ||
           (unit_weapon[source] && unit_immune_weapon[victim]) ||
           (unit_death[source] && unit_immune_death[victim]);
}

struct Combat {
    u64 forms,foes,ids;
    int group,slots,fortification;
    int active, fleeing=0, escaped=0, defending=0, ward=0, ward_mind=0, enemy_guard=0;
    int stone=0,imp=0,poisoned=0,summoned=0,fresh=0,paralyzed=0,shield_mind=0;
    u64 changed_at=0,poison_at=0,stone_source=0;
    int share=0;
    bool claw;

    D Combat(int g,const Party &p):Combat(g,p,enemy_id[g],enemy_slot[g],enemy_health[g]) {}
    D Combat(int g,const Party &p,u64 roster,int formation,u64 health):
        forms(p.units),foes(health),ids(roster),group(g),slots(formation),
        fortification(g==MIZRAEL?EMPIRE_ARMOR:(g<CITY_FIRST?0:city_bonus[(g-CITY_FIRST)%2])),
        active(p.live()),claw(p.claw()) {
        #pragma unroll
        for(int i=0;i<6;i++) {
            if(unit_fire_ward[p.id(i)]) ward|=bit(i);
            if(unit_mind_ward[p.id(i)]) shield_mind|=bit(i);
            if(unit_mind_ward[enemy(i)]) ward_mind|=bit(i);
        }
    }
    D int enemy(int i) const {return byte(ids,i);}
    D int slot(int i) const {return (slots>>(4*i))&15;}
    D int role(int i) const {return (imp&bit(i))?0:unit_role[enemy(i)];}
    D int strength(int i) const {
        return imp&bit(i)?(unit_size[enemy(i)]==2?30:20):unit_damage[enemy(i)];
    }
    D int effects(int i,const Party &p) const {
        return byte(forms,i)==p.id(i)?p.buffs(i):0;
    }
    D int armor(int i,const Party &p) const {
        return min(90,unit_armor[byte(forms,i)]+50*(effects(i,p)&1));
    }
    D int accuracy(int i,const Party &p) const {
        int k=byte(forms,i);
        return (effects(i,p)&2)?min(100,boost_accuracy[k]):unit_accuracy[k];
    }
    D int hero_attack(int i,const Party &p) const {
        int k=byte(forms,i);
        int base=(effects(i,p)&4)?boost_damage[k]:unit_damage[k];
        return (i==p.leader && claw)?(base*14+5)/10:base;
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
        return mitigated(power_in,fortification+((imp&bit(i))?0:unit_armor[enemy(i)]),enemy_guard&bit(i));
    }
    D void wound(int i,int damage,Episode &ep) {
        int absorbed=damage-protected_damage(i,damage);
        ep.m[M_armored_damage_blocked]+=absorbed;
        foes-=u64(min(lane(foes,i),damage-absorbed))<<(10*i);
    }
    D void credit(int before) {
        // The master's slot is the sole permanent member. Summons never
        // yield XP and disappear at once, even if they had a deferred turn.
        if(group==MASTER && !lane(foes,0)) foes=0;
        int killed=before & ~alive_enemies(foes) & ~summoned;
        if(!killed) return;
        int packet=0;
        #pragma unroll
        for(int i=0;i<6;i++) if(killed&bit(i)) packet+=unit_exp[enemy(i)];
        // The current living, non-escaped units have shared every packet.
        // On escape the personal amount is committed immediately.
        share+=packet/__popc(active);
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
                unit_exp[k]*(k==14 || k==17 || k==20?9:(k==19?8:1)):(kill?eff:-eff);
            int priority_here=kill?(10000+value):(ranged?value:-eff);
            if(priority_here>score) {best=i;score=priority_here;}
        }
        return best;
    }
    D int speed(int who,const Party &p) const {
        int k=byte(forms,who);
        if(who==p.leader && claw) return (effects(who,p)&8)?98:75;
        return (effects(who,p)&8)?min(150,boost_initiative[k]):unit_initiative[k];
    }
    D int enemy_speed(int i) const {
        return (imp&bit(i))?(unit_size[enemy(i)]==2?50:30):unit_initiative[enemy(i)];
    }
};

// The high bits give the usual +0..9 initiative. The remaining random bits
// break ties. Store 12 regular and up to 6 deferred turns separately.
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
        }
        // Select the largest remaining roll. Keep the queue fixed even
        // when an imp reverts or a combatant dies during this round.
        #pragma unroll 1
        while(live) {
            unsigned top=0;
            int pick=-1;
            #pragma unroll
            for(int i=0;i<12;i++) if((live&bit(i)) && key[i]>top) {top=key[i];pick=i;}
            push(pick);
            live^=bit(pick);
        }
        regular=count;
    }
    D void wait(int who){deferred|=u32(who)<<(4*(count-regular));++count;}
};

template<bool learn>
D void hit(Combat &b,Party &p,Agent &agent,Episode &ep,int i,int damage,bool fire,int source=0) {
    int k=byte(b.forms,i);
    if(fire && damage && (b.ward&bit(i))) {
        b.ward&=~bit(i);
        damage=0;
    }
    if((fire && unit_fire_immune[k]) || immune_to(k,source)) damage=0;
    int h=max(0,p.life(i)-mitigated(damage,b.armor(i,p),b.defending&bit(i)));
    p.hp=put(p.hp,i,h,10);
    if(!h) {
        b.active&=~bit(i);
        ++ep.m[M_deaths];
        if(learn) agent.reward(-96);
    }
}

// Free columns take a large creature. An unpaired free cell takes a small
// creature. Compact indices are recycled only after death. 'fresh' prevents
// the replacement from acting under its predecessor's initiative roll.
D int summon(Combat &b,Random &r,Episode &ep) {
    int live=alive_enemies(b.foes),occupied=b.foe_slots(live);
    #pragma unroll
    for(int i=0;i<6;i++) if((live&bit(i)) && unit_size[b.enemy(i)]==2) occupied|=bit(b.slot(i)+3);
    int made=0;
    #pragma unroll 1
    for(int s=0;s<6;s++) {
        if(occupied&bit(s)) continue;
        bool large=s<3 && !(occupied&bit(s+3));
        int unit=large?pool_large[r.range(N_LARGE)]:pool_small[r.range(N_SMALL)];
        int i=first(63&~live),key=bit(i);
        occupied|=bit(s);
        if(large) occupied|=bit(s+3);
        live|=key;
        b.foes=put(b.foes,i,unit_hp[unit],10);
        b.ids=put(b.ids,i,unit,8);
        b.slots=put(b.slots,i,s,4);
        b.fresh|=key;
        b.summoned|=key;
        b.poisoned&=~key;
        b.stone&=~key;
        b.imp&=~key;
        b.enemy_guard&=~key;
        b.ward_mind=(b.ward_mind&~key)|(unit_mind_ward[unit]?key:0);
        ++made;
        ++ep.m[M_summons];
        ep.m[M_large_summons]+=large;
    }
    return made;
}

D int worst_ally(u64 health,u64 ids,int alive) {
    int best=-1,numer=1,denom=1;
    #pragma unroll
    for(int j=0;j<6;j++) if(alive&bit(j)) {
        int h=lane(health,j),cap=unit_hp[byte(ids,j)];
        if(h*denom<cap*numer) {best=j;numer=h;denom=cap;}
    }
    return best;
}
D int wight_target(const Combat &b,int targets) {
    int best=-1,score=-1;
    #pragma unroll
    for(int j=0;j<6;j++) if(targets&bit(j)) {
        int k=byte(b.forms,j);
        if(!unit_lower[k]) continue;
        int v=10000*unit_level[k]+unit_exp[k]+100000*!(b.fleeing&bit(j));
        if(v>score) {best=j;score=v;}
    }
    return best;
}
D void lower_form(Combat &b,Party &p,int i) {
    int k=byte(b.forms,i),next=unit_lower[k];
    if(!next || !p.life(i)) return;
    b.forms=put(b.forms,i,next,8);
    p.hp=put(p.hp,i,scaled_hp(p.life(i),unit_hp[k],unit_hp[next]),10);
    b.ward=(b.ward&~bit(i))|(unit_fire_ward[next]?bit(i):0);
    b.shield_mind=(b.shield_mind&~bit(i))|(unit_mind_ward[next]?bit(i):0);
}

template<bool learn>
D void enemy_turn(int i,int round,Combat &b,Party &p,Agent &agent,Random &r,Episode &ep) {
    int key=bit(i),k=b.enemy(i);
    if(!lane(b.foes,i) || (b.fresh&key)) return;
    b.enemy_guard&=~key;
    if(b.poisoned&key) {
        int age=round-byte(b.poison_at,i);
        int before=alive_enemies(b.foes);
        b.foes-=u64(min(15,lane(b.foes,i)))<<(10*i);
        b.credit(before);
        if(r.range(100)<11+10*age) b.poisoned&=~key;
        if(!lane(b.foes,i)) return;
    }
    if(b.stone&key) {b.stone&=~key;return;}
    if((b.imp&key) && r.range(100)<11+10*(round-byte(b.changed_at,i))) b.imp&=~key;
    ++ep.enemy_actions;
    bool natural=!(b.imp&key);
    if(natural && k==U_OCCULTMASTER) {
        int count=summon(b,r,ep);
        if(!count) b.enemy_guard|=key;
        EVENT(20,i,count,b.foes);
        return;
    }
    if(natural && k==U_ACOLYTE) {
        int j=worst_ally(b.foes,b.ids,alive_enemies(b.foes));
        if(j>=0) b.foes=put(b.foes,j,min(unit_hp[b.enemy(j)],lane(b.foes,j)+unit_damage[k]),10);
        else b.enemy_guard|=key;
        EVENT(21,i,j,b.foes);
        return;
    }
    if(natural && k==U_SHADOW) {
        // A lone master has at most one single-cell summons. Short paralysis
        // expires at the victim's next action or this shadow's next activation.
        b.paralyzed=0;
        if(round>=40) {b.enemy_guard|=key;return;}
        #pragma unroll
        for(int j=0;j<6;j++) if((b.active&bit(j)) && !unit_immune_mind[byte(b.forms,j)]
                                 && connects(r,unit_accuracy[k])) {
            if(b.shield_mind&bit(j)) b.shield_mind&=~bit(j);
            else b.paralyzed|=bit(j);
        }
        EVENT(22,i,b.paralyzed,b.foes);
        return;
    }
    int targets=b.targets(i);
    if(!targets) {b.enemy_guard|=key;return;}
    int power_in=b.strength(i);
    int accuracy=natural?unit_accuracy[k]:(unit_size[k]==2?70:80);
    bool fire=natural && unit_fire[k];
    int target=-1;
    if(b.role(i)==2) {
        int loss=0;
        #pragma unroll 1
        for(int j=0;j<6;j++) if(b.active&bit(j)) {
            int before=p.life(j);
            hit<learn>(b,p,agent,ep,j,strike(r,power_in,accuracy),fire,k);
            loss+=before-p.life(j);
        }
        if(k==U_VAMPIRE) b.foes=put(b.foes,i,min(unit_hp[k],lane(b.foes,i)+loss/2),10);
    } else {
        if(natural && k==U_WIGHT) target=wight_target(b,targets);
        if(target<0) target=b.priority(p,targets,power_in,b.role(i)==1);
        int h=p.life(target);
        hit<learn>(b,p,agent,ep,target,strike(r,power_in,accuracy),fire,natural?k:0);
        if(natural && k==U_WIGHT && p.life(target) && p.life(target)<h && connects(r,80))
            lower_form(b,p,target);
    }
    EVENT(12,i,target,b.foes);
}

template<bool learn>
D bool copy_form(int who,Combat &b,Party &p,Agent &agent,Random &r,Episode &ep) {
    int friends=0,foes=0;
    #pragma unroll
    for(int i=0;i<6;i++) {
        int k=byte(b.forms,i),e=b.enemy(i);
        if(i!=who && (b.active&bit(i)) && k!=16 && k!=U_OCCULTMASTER && unit_size[k]==1)
            friends|=bit(i);
        if(lane(b.foes,i) && unit_size[e]==1 && e!=U_OCCULTMASTER && e!=U_MIZRAEL && !(b.imp&bit(i)))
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
        b.forms=put(b.forms,who,k,8);
        p.hp=put(p.hp,who,scaled_hp(p.life(who),120,unit_hp[k]),10);
        if(unit_fire_ward[k]) b.ward|=bit(who);
        if(unit_mind_ward[k]) b.shield_mind|=bit(who);
    }
    EVENT(13,who,a,b.foes);
    return true;
}

D int tactical_id(int who,const Combat &b,const Party &p,int targets,bool area,bool delayed) {
    int k=byte(b.forms,who), damage=b.hero_attack(who,p);
    int h=p.life(who);
    int flags=delayed | ((2*h<=unit_hp[k])<<1) | ((who==p.leader)<<2) | (area<<3);
    int hint=0,best=-100000;
    #pragma unroll
    for(int j=0;j<6;j++) if(targets&bit(j)) {
        int e=b.enemy(j);
        bool immune=immune_to(e,k) && !(b.imp&bit(j));
        if(immune) flags|=16;
        int score=10000*int(!immune)+5000*int(e==U_OCCULTMASTER)
                 +2000*int(lane(b.foes,j)<=b.protected_damage(j,damage))-lane(b.foes,j);
        if(score>best) {best=score;hint=j+1;}
    }
    if(k==U_ACOLYTE) hint=1+worst_ally(p.hp,b.forms,targets);
    if(area) {targets=1;hint=1;}
    return NAV+448*flags+64*hint+targets;
}

D void attack(int who,int a,int round,Combat &b,Party &p,Random &r,Episode &ep) {
    int k=byte(b.forms,who),damage=b.hero_attack(who,p);
    if(k==U_ACOLYTE) {
        p.hp=put(p.hp,a,min(unit_hp[byte(b.forms,a)],p.life(a)+damage),10);
        return;
    }
    int live=alive_enemies(b.foes),accuracy=b.accuracy(who,p),loss=0;
    bool witch=k==14||k==17;
    bool aoe=unit_role[k]==2;
    int selected=aoe?live:bit(a);
    #pragma unroll 1
    while(selected) {
        int i=first(selected), e=b.enemy(i), key=bit(i);
        selected&=selected-1;
        if(witch || k==19 || k==20 || k==U_SHADOW) {
            // The guardian cannot be transformed into an imp. Petrification
            // and paralysis still use their ordinary hit and duration rules.
            if(e==U_MIZRAEL && (witch || k==20)) continue;
            if((k==19 || k==U_SHADOW) && round>=40) continue;
            if(!connects(r,accuracy)) continue;
            if(!(b.imp&key) && (k==19?unit_immune_earth[e]:unit_immune_mind[e])) continue;
            if(k!=19 && (b.ward_mind&key)) {b.ward_mind&=~key;continue;}
            if(k==19 || k==U_SHADOW) {
                b.stone|=key;
                b.stone_source=put(b.stone_source,i,who,8);
            }
            else {b.imp|=key;b.changed_at=put(b.changed_at,i,round,8);}
            continue;
        }
        if(immune_to(e,k) && !(b.imp&key)) continue;
        int amount=strike(r,damage,accuracy);
        if(amount) {
            int before=lane(b.foes,i);
            b.wound(i,amount,ep);
            loss+=before-lane(b.foes,i);
            if(who==p.leader && b.claw) ++ep.m[M_artifact_hits];
            if(unit_size[e]==2) ++ep.m[M_big_hits];
            if(k==29 && lane(b.foes,i) && !unit_immune_poison[e] && connects(r,40)) {
                b.poison_at=put(b.poison_at,i,round,8);
                b.poisoned|=key;
            }
        }
    }
    if(k==U_VAMPIRE) p.hp=put(p.hp,who,min(unit_hp[k],p.life(who)+loss/2),10);
    int dead=live&~alive_enemies(b.foes);
    if(dead) {
        #pragma unroll
        for(int i=0;i<6;i++) if((dead&bit(i)) && unit_size[b.enemy(i)]==2) ++ep.m[M_big_kills];
        b.credit(live);
    }
}

D void leave(Combat &b,Party &p,int who,Episode &ep) {
    b.active&=~bit(who);
    b.escaped|=bit(who);
    grant_xp(p,ep,who,b.share,true);
    ++ep.m[M_escaped];
    EVENT(14,who,0,b.foes);
}

template<bool learn>
D void turn(int who,bool delayed,int round,Turns &order,Combat &b,
            Party &p,Agent &agent,Random &r,Episode &ep) {
    int self=bit(who);
    if(!(b.active&self)) return;
    if(b.stone) {
        #pragma unroll
        for(int i=0;i<6;i++) if(byte(b.stone_source,i)==who) b.stone&=~bit(i);
    }
    if(b.paralyzed&self) {b.paralyzed&=~self;return;}
    if(b.fleeing&self) {leave(b,p,who,ep);return;}
    b.defending&=~self;
    // The limit starts a normal two-activation escape. It never teleports a survivor.
    if(round>=75) {b.fleeing|=self;return;}
    int k=byte(b.forms,who);
    if(k==16 && copy_form<learn>(who,b,p,agent,r,ep)) return;
    int live=alive_enemies(b.foes);
    int targets=unit_role[k]==0?b.sword(who,live):live;
    if(k==U_ACOLYTE) {
        targets=0;
        #pragma unroll
        for(int i=0;i<6;i++) if((b.active&bit(i)) && p.life(i)<unit_hp[byte(b.forms,i)]) targets|=bit(i);
    }
    if(!targets && unit_role[k]==0) ++ep.m[M_sword_blocked];
    int s=tactical_id(who,b,p,targets,unit_role[k]==2,delayed);
    int a=choice<learn>(agent,r,ep,s,-2,true);
    if(a==6) {
        b.defending|=self;
        ++ep.guards;
    } else if(a==7) {
        order.wait(who);
        ++ep.m[M_waits];
    } else if(a==8) {
        b.fleeing|=self;
        ++ep.m[M_retreat_orders];
    } else {
        attack(who,a,round,b,p,r,ep);
    }
    EVENT(11,who,a,b.foes);
}

// 1 victory, 0 at least one survivor escaped, -1 party wiped, -2 episode limit.
template<bool learn>
D int fight(Combat &b,Party &p,Agent &agent,Random &r,Episode &ep) {
    int g=b.group;
    ++ep.m[M_battle_count];
    if(g==DRAGONS) ++ep.m[M_dragon_encounters];
    if(g>=DRAGONS && g<MASTER && __popc(b.active)>=4 && p.level()>=4) ++ep.m[M_boss_ready];
    EVENT(9,g,0,b.foes);
    #pragma unroll 1
    for(int i=0;i<6 && !ep.capped();i++) if((b.active&bit(i)) && p.id(i)==16)
        copy_form<learn>(i,b,p,agent,r,ep);
    #pragma unroll 1
    for(int round=0;round<77 && b.active && b.foes && !ep.capped();round++) {
        if(round==75) {
            if(learn) agent.reward(-256);
            ++ep.m[M_forced];
        }
        b.fresh=0;
        Turns order;
        order.start(b,p,r);
        ++ep.init_rounds;
        EVENT(10,round,0,b.foes);
        #pragma unroll 1
        for(int t=0;t<order.count && b.active && b.foes && !ep.capped();t++) {
            int who=order.at(t);
            if(who<6) turn<learn>(who,t>=order.regular,round,order,b,p,agent,r,ep);
            else enemy_turn<learn>(who-6,round,b,p,agent,r,ep);
        }
    }
    // Copy and Wight transformations expire before any promoted form is applied.
    #pragma unroll
    for(int i=0;i<6;i++) if(p.id(i)!=byte(b.forms,i))
        p.hp=put(p.hp,i,scaled_hp(p.life(i),unit_hp[byte(b.forms,i)],unit_hp[p.id(i)]),10);
    if(!b.foes) {
        #pragma unroll
        for(int i=0;i<6;i++) if(b.active&bit(i)) grant_xp(p,ep,i,b.share,false);
        return 1;
    }
    if(!p.hp) return -1;
    if(b.active) return -2;
    ++ep.m[M_retreats];
    return 0;
}

template<bool learn>
D int battle(int g,Party &p,Agent &agent,Random &r,Episode &ep) {
    Combat b(g,p);
    int rounds=ep.init_rounds;
    int result=fight<learn>(b,p,agent,r,ep);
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
