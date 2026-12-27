// Expedition: packed unit data, 25 camp bits. Every action is drawn from
// the same PPO actor. The only scripted actions here belong to enemies.
constexpr unsigned ALL_CAMPS=(1u<<25)-1;
constexpr unsigned FIRST_SEVEN=(1u<<7)-1;
constexpr unsigned ORDINARY=(1u<<22)-1;

D int part(u64 x,int i) {return (x>>(16*i))&65535u;}
D u64 put(u64 x,int i,int value) {
    return (x & ~(65535ull<<(16*i))) | (u64(value)<<(16*i));
}
D int byte(u32 x,int i) {return (x>>(8*i))&255;}
D int rank(u32 levels,int i) {return byte(levels,i);}
D int hpe(u32 x,int i) {return (x>>(10*i))&1023;}
D int live_foes(u32 x) {
    return int(hpe(x,0)>0) | (int(hpe(x,1)>0)<<1) | (int(hpe(x,2)>0)<<2);
}
D int player_mask(u64 x) {
    return int(part(x,0)>0) | (int(part(x,1)>0)<<1) |
           (int(part(x,2)>0)<<2) | (int(part(x,3)>0)<<3);
}
D int all_third(u32 levels) {
    return rank(levels,0)>=2 && rank(levels,1)>=2 && rank(levels,2)>=2 && rank(levels,3)>=2;
}

struct Party {
    u64 hp=120ull | (150ull<<16) | (120ull<<32) | (45ull<<48);
    u64 xp=0;
    u32 levels=0; // zero based
    int gold=START_GOLD,melee=0,caster=0,form=0;
    bool built=false;
    D int key(int i) const {return 5*i+rank(levels,i);}
    D int cap(int i) const {return i==3 ? int(form_cap[form]) : int(hp_limit[key(i)]);}
    D int attack(int i) const {return i==3 ? int(form_strength[form]) : int(power[key(i)]);}
    D int armor(int i) const {return (i==1 && rank(levels,1)>=3)?20:0;}
    D int moves() const {return 20+(part(hp,1)>0 ? rank(levels,1) : 0);}
    D int price() const {return part(hp,1)>0?2:4;}
    D bool wounded() const {
        bool hurt=false;
        #pragma unroll
        for(int i=0;i<4;i++) {
            int value=part(hp,i);
            int cap=this->cap(i);
            int percent=i==3 ? CAST_HP : REST_HP;
            hurt |= value && value*100<percent*cap;
        }
        return hurt;
    }
    D int stage() const {
        int idx=part(hp,0)>0?0:(part(hp,2)>0?2:1);
        return min(rank(levels,idx),2);
    }
    D void heal() {
        #pragma unroll
        for(int i=0;i<4;i++) {
            int value=part(hp,i);
            int cap=this->cap(i);
            // Warrior ruler +15%, natural regeneration +5% (Infernal Knight +20%).
            int rate=(i%2==0 && rank(levels,i)==3)?35:20;
            if(value) hp=put(hp,i,min(cap,value+(cap*rate+99)/100));
        }
    }
};

struct Episode : BasicCounters {
    int earned=0, upgrades=0, dragon_started=0, dragon_party=0;
    int dragon_at_third=0, dragon_damage=0, dragon_before_all=0, battle_limit=0;
    u32 remaining=ALL_CAMPS, levels=0, alive=0;
    int houses=0,spent=0,waste=0,build_decisions=0,build_mask=0,final_form=0;
};

D void collect(u64 *out,const Episode &ep) {
    collect_common(out,ep);
    sum(out+12,ep.earned);
    sum(out+13,ep.upgrades);
    sum(out+14,all_third(ep.levels));
    sum(out+15,all_third(ep.levels) && ep.alive==15);
    sum(out+16,(ep.alive>>1)&1);
    sum(out+17,ep.dragon_started);
    sum(out+18,1-((ep.remaining>>24)&1));
    sum(out+19,1-((ep.remaining>>22)&1));
    sum(out+20,1-((ep.remaining>>23)&1));
    sum(out+21,ep.dragon_party);
    sum(out+22,ep.dragon_at_third);
    sum(out+23,ep.dragon_damage);
    sum(out+24,ep.dragon_before_all);
    sum(out+25,ep.battle_limit);
    sum(out+26,7-__popc(ep.remaining&FIRST_SEVEN));
    sum(out+27,15-__popc(ep.remaining&(ORDINARY^FIRST_SEVEN)));
    #pragma unroll
    for(int k=0;k<4;k++) {
        sum(out+28+k,rank(ep.levels,k)+1);
        sum(out+32+k,rank(ep.levels,k)>=2);
        sum(out+36+k,(ep.alive>>k)&1);
    }
    sum(out+40,ep.houses);
    sum(out+41,ep.spent);
    sum(out+42,ep.waste);
    sum(out+43,ep.build_decisions);
    #pragma unroll
    for(int k=0;k<12;k++) sum(out+44+k,(ep.build_mask>>k)&1);
    #pragma unroll
    for(int k=0;k<10;k++) sum(out+56+k,ep.final_form==k);
}

// One bearing per strength band. The agent can travel in any legal direction,
// including directly toward the strongest enemies from day one.
template<int begin,int end>
D int direction(int pos,u32 mask) {
    if(!(mask&(((1u<<end)-1)^((1u<<begin)-1)))) return 0;
    #pragma unroll 1
    for(int i=begin;i<end;i++) {
        int code=bearing[25*pos+i];
        if(mask&(1u<<(code&31))) return code>>5;
    }
    return 0;
}

D int world_id(int pos,int health,int stage,u32 mask) {
    int a=direction<0,7>(pos,mask);
    int b=direction<7,22>(pos,mask);
    int c=direction<22,25>(pos,mask);
    return (((stage*2+health)*729+a+9*b+81*c)*CELLS)+edge_id[pos];
}

D int reachable(int who,int active,int front) {
    if(who==3) return 1;
    int first=active&front;
    if(!first) first=active;
    int near=first&(who==0 ? 3 : (who==2 ? 6 : 7));
    return near ? near : first;
}
D int legal_fight(int state) {
    if(state>=BUILD_ID) return build_legal[state-BUILD_ID];
    if(state>=WITCH_ID) return 8|live_foes(
        u32((state-WITCH_ID)%3!=0) | (u32((state-WITCH_ID)/3%3!=0)<<10) |
        (u32((state-WITCH_ID)%27>=9)<<20));
    int code=(state-NAV)%27, kind=(state-NAV)/108;
    int live=(code%3!=0) | ((code/3%3!=0)<<1) | ((code>=9)<<2);
    return 8|reachable(kind&3,live,front_mask[kind/4]);
}
D int bucket(int x,int damage) {return (x!=0)+(x>damage);}
D int fight_id(int group,int who,const Party &p,u32 foes,int damage) {
    int own=part(p.hp,who);
    bool focus=(part(p.hp,0)-1u>=own-1u)&&(part(p.hp,1)-1u>=own-1u)&&(part(p.hp,2)-1u>=own-1u);
    int hp=bucket(hpe(foes,0),damage)+3*bucket(hpe(foes,1),damage)+9*bucket(hpe(foes,2),damage);
    int health=(own*2<=p.cap(who))+2*int(focus);
    return NAV+((group*4+who)*4+health)*27+hp;
}

// With no summons, retreat or resurrection, everyone who is alive at the
// end participated in each kill. This permits one scalar sum of personal
// shares. Shares are still divided at the time of EACH attack, not at victory.
D void award(Party &p,int share,Episode &ep) {
    #pragma unroll
    for(int i=0;i<4;i++) {
        if(!part(p.hp,i) || rank(p.levels,i)>=max_rank[i]) continue;
        int credit=max(share,1);
        ep.earned+=credit;
        int xp=part(p.xp,i)+credit;
        int threshold=i==3 ? form_threshold[p.form] : xp_next[p.key(i)];
        if(xp>=threshold) {
            int target=(branch[p.caster]>>(4*(rank(p.levels,i)+1)))&15;
            bool available=i==1 || (i==3 ? target!=0 : rank(p.levels,i)<p.melee);
            if(available) {
                if(i==3) p.form=target;
                p.levels+=1u<<(8*i);
                p.hp=put(p.hp,i,p.cap(i));
                xp=0; // One promotion per battle, no carry.
                ep.upgrades++;
            } else {
                ep.waste+=xp-threshold+1;
                xp=threshold-1;
            }
        }
        p.xp=put(p.xp,i,xp);
    }
}

// Hit probability for this roster. Two independent 0..99 rolls with
// floor((a+b)/2) <= accuracy. All base accuracies in this map are >= 75.
D int strike(Random &r,int strength,int accuracy) {
    if(accuracy==80) return r.hit(strength);
    int n=max(0,197-2*accuracy);
    int cutoff=10000-n*(n+1)/2;
    bool success=r.range(10000)<cutoff;
    int damage=strength+r.range(6);
    return success?damage:0;
}
D int effective_armor(const Party &p,int i,int guard) {
    int a=p.armor(i);
    return (guard&(1<<i)) ? a+(100-a)/2 : a;
}
D int foe_target(int actor,int front,const Party &p,int guard,int power_in) {
    bool archer=!(front&(1<<actor));
    int live=player_mask(p.hp);
    int targets=archer ? live : reachable(actor,live,7);
    int best=-1,score=-100000;
    #pragma unroll
    for(int i=0;i<4;i++) {
        int hp=part(p.hp,i);
        int eff=hp+hp*effective_armor(p,i,guard)/100;
        int interesting=i==3?2000:0;
        bool lethal=eff<=power_in;
        int value=lethal ? 10000+interesting+eff : (archer?interesting:0)-eff;
        if((targets&(1<<i)) && value>score) {best=i;score=value;}
    }
    return best;
}
template<bool learn>
D void hit_player(Party &p,int target,int guard,int amount,Agent &agent) {
    int was=part(p.hp,target);
    int hit=amount-(amount*effective_armor(p,target,guard))/100;
    int now=max(0,was-hit);
    p.hp=put(p.hp,target,now);
    if(learn && was && !now) agent.reward(-96);
}
D u32 hit_foe(u32 hp,int i,int amount) {
    return hp-(u32(min(hpe(hp,i),amount))<<(10*i));
}

// Buildings are purchased once per day before travelling. Income is the
// only source of new gold. A skip action keeps all the gold for later.
template<bool learn>
D void construct(Party &p,Agent &agent,Random &r,Episode &ep) {
    p.built=true;
    int live=player_mask(p.hp);
    int flags=((live&5)!=0)+2*((live&8)!=0);
    int id=((flags*4+p.melee)*10+p.caster)*31+min(30,p.gold);
    int mask=build_legal[id];
    if(mask==8) return;
    int action=agent.act(BUILD_ID+id,mask,r);
    ep.moves++;
    ep.build_decisions++;
    if(learn) agent.append(BUILD_ID+id,action,action==3?-1:12);
    if(action==3) return;
    int cost=0,building=0;
    if(action==0) {
        ++p.melee;
        cost=m_cost[p.melee];
        building=p.melee-1;
    } else {
        p.caster=option[p.caster*2+action-1];
        cost=c_cost[p.caster];
        building=p.caster+2;
    }
    p.gold-=cost;
    ep.spent+=cost*100;
    ep.houses++;
    ep.build_mask|=1<<building;
}

D bool connects(Random &r,int accuracy) {
    int t=2*accuracy+1;
    int cutoff=t<100?(t+1)*(t+2)/2:10000-max(0,198-t)*max(0,199-t)/2;
    return r.range(10000)<cutoff;
}

D int speed_code(int speed) {
    return speed==40?0:(speed==20?1:(speed==30?2:(speed==50?3:4)));
}
D int scaled(int hp,int old_cap,int new_cap) {
    return hp?max(1,(hp*new_cap+old_cap/2)/old_cap):0;
}
struct Copy {
    int cap=120,damage=30,speed=80;
    bool active=false,archer=false;
};
template<bool learn>
D bool choose_copy(Party &p,Agent &agent,Random &r,Episode &ep,int group,u32 foes,Copy &copy) {
    int eligible=(player_mask(p.hp)&7) | ((live_foes(foes)&~large_mask[group])<<3);
    if(!eligible) return false;
    int state=GRID+64*group+eligible;
    int a=agent.act(state,64|eligible,r);
    ep.tactics++;
    if(learn) agent.append(state,a,-2);
    if(a<6) {
        copy.active=true;
        if(a<3) {
            copy.cap=p.cap(a);
            copy.damage=p.attack(a);
            copy.speed=50;
        } else {
            int k=a-3;
            copy.cap=hpe(foe_hp[group],k);
            copy.damage=byte(foe_damage[group],k);
            copy.speed=byte(base_init[group],k);
            copy.archer=!(front_mask[group]&(1<<k));
        }
        p.hp=put(p.hp,3,scaled(part(p.hp,3),120,copy.cap));
    }
    return true;
}

template<bool learn>
D bool battle(int group,Party &p,Agent &agent,Random &r,Episode &ep) {
    u32 foes=foe_hp[group];
    int front=front_mask[group], big=large_mask[group];
    int guard=0,imp=0,stone=0;
    u32 since=0;
    int share=0;
    bool ward=p.form==9;
    Copy copy;
    if(p.form==4 && part(p.hp,3)) choose_copy<learn>(p,agent,r,ep,group,foes,copy);
    if(group==24) {
        ep.dragon_started=1;
        ep.dragon_party=__popc(player_mask(p.hp));
        ep.dragon_at_third=all_third(p.levels) && ep.dragon_party==4;
        ep.dragon_before_all=ep.victories<24;
    }

    #pragma unroll 1
    for(int round=0;round<ROUNDS && p.hp && foes;round++) {
        int speed=copy.active?copy.speed:form_speed[p.form];
        int sched=schedule[(25*speed_code(speed)+group)*8+imp];
        u32 order=turns[order_base[sched]+r.range(norders[sched])];
        ep.init_rounds++;
        #pragma unroll 1
        for(int turn=0;turn<7;turn++,order>>=3) {
            int who=order&7;
            if(who<4) {
                if(!part(p.hp,who)) continue;
                guard&=~(1<<who);
                bool rear=who==3;
                if(rear) stone=0;
                bool double_unit=rear && p.form==4;
                if(double_unit && !copy.active && choose_copy<learn>(p,agent,r,ep,group,foes,copy))
                    continue;
                if(double_unit && !copy.archer && (player_mask(p.hp)&7)) {
                    // A rear melee copy has no reachable targets while the front is alive.
                    guard|=1<<3;
                    continue;
                }
                int damage=double_unit ? copy.damage : p.attack(who);
                int accuracy=who==1 ? 80+rank(p.levels,1) : (rear?int(form_acc[p.form]):80);
                if(copy.active && rear) accuracy=80;
                int live=live_foes(foes);
                bool witch=rear && (p.form==2 || p.form==5);
                int state=fight_id(group,who,p,foes,damage);
                int mask=8|reachable(who,live,front);
                if(witch || double_unit) {
                    state=WITCH_ID+54*group+27*int(double_unit)+(state-NAV)%27;
                    mask=8|live;
                }
                int a=agent.act(state,mask,r);
                ep.tactics++;
                if(learn) agent.append(state,a,-2);
                if(a==3) {
                    guard|=1<<who;
                    ep.guards++;
                    continue;
                }
                if(!rear || double_unit) {
                    foes=hit_foe(foes,a,strike(r,damage,accuracy));
                } else if(witch || p.form==8 || p.form==7) {
                    // Witches select one unit, Succubus and Incubus affect the group.
                    #pragma unroll
                    for(int i=0;i<3;i++) {
                        if(!(live&(1<<i)) || (witch && a!=i)) continue;
                        if(!connects(r,accuracy)) continue;
                        if(p.form==7) stone|=1<<i;
                        else {
                            imp|=1<<i;
                            since=(since&~(255u<<(8*i)))|(unsigned(round)<<(8*i));
                        }
                    }
                } else if(group!=24 || (imp&2)) {
                    // Fire cannot injure a green dragon in its natural form.
                    #pragma unroll
                    for(int i=0;i<3;i++) {
                        if(live&(1<<i)) foes=hit_foe(foes,i,r.hit(damage));
                    }
                }
                int dead=live^live_foes(foes);
                if(dead) {
                    int packet=0;
                    #pragma unroll
                    for(int i=0;i<3;i++) if(dead&(1<<i)) packet+=foe_xp[3*group+i];
                    share+=packet/__popc(player_mask(p.hp));
                    if(!foes) break;
                }
            } else {
                int i=who-4,bit=1<<i;
                if(!hpe(foes,i)) continue;
                if(stone&bit) {stone^=bit;continue;}
                bool changed=imp&bit;
                if(changed && r.range(100)<11+10*(round-byte(since,i))) {
                    imp^=bit;
                    changed=false;
                }
                ep.enemy_actions++;
                if(group==24 && !changed) {
                    #pragma unroll
                    for(int j=0;j<4;j++) if(part(p.hp,j)) {
                        int hit=strike(r,60,75);
                        if(j==3 && hit && ward) {hit=0;ward=false;}
                        hit_player<learn>(p,j,guard,hit,agent);
                    }
                } else {
                    int damage=changed ? ((big&bit)?30:20) : byte(foe_damage[group],i);
                    int accuracy=changed && (big&bit)?70:80;
                    if(changed && !(front&bit) && (front&live_foes(foes))) continue;
                    int target=foe_target(i,changed?7:front,p,guard,damage);
                    hit_player<learn>(p,target,guard,strike(r,damage,accuracy),agent);
                }
                if(!p.hp) break;
            }
        }
    }
    if(copy.active) p.hp=put(p.hp,3,scaled(part(p.hp,3),copy.cap,120));
    if(group==24) ep.dragon_damage=600-hpe(foes,1);
    if(foes) {
        ep.battle_limit=int(bool(p.hp));
        return false;
    }
    award(p,share,ep);
    return true;
}

template<bool learn>
D void sleep_day(Party &p,int &mp,Agent &agent,Episode &ep) {
    ep.nights++;
    p.gold++;
    p.built=false;
    mp=p.moves();
    p.heal();
    if(learn) agent.reward(-4-(ep.nights==DAYS?512:0));
}

template<bool learn>
D Episode play(Agent &agent,Random &r) {
    Party p;
    Episode ep;
    int pos=starts[r.range(4)],mp=p.moves();
    #pragma unroll 1
    for(int encounter=0;encounter<25;encounter++) {
        int contact=0;
        if(!ep.lost && ep.nights<DAYS) {
            int stage=p.stage();
            int hurt=p.wounded();
            #pragma unroll 1
            for(;;) {
                if(!p.built) construct<learn>(p,agent,r,ep);
                int s=world_id(pos,hurt&&(ep.nights+__popc(ep.remaining)<DAYS),stage,ep.remaining);
                int a=agent.act(s,0,r);
                ep.moves++;
                if(learn) agent.append(s,a,-1);
                if(a==8) {
                    mp=0;
                    ep.rests++;
                } else {
                    pos+=delta[a];
                    mp-=p.price();
                    contact=zone[pos]&ep.remaining;
                }
                if(contact) break;
                if(mp<p.price()) {
                    sleep_day<learn>(p,mp,agent,ep);
                    if(ep.nights==DAYS) break;
                    hurt=p.wounded();
                }
            }
        }
        if(!__any_sync(0xffffffffu,contact)) break;
        if(contact) {
            mp=max(0,mp-(p.moves()+1)/2);
            int before=ep.upgrades;
            if(battle<learn>(__ffs(contact)-1,p,agent,r,ep)) {
                ep.victories++;
                ep.remaining^=contact;
                ep.clear=!ep.remaining;
                if(learn) agent.reward(256+ep.clear*1152+(ep.upgrades-before)*64);
                if(mp<p.price() && ep.remaining) sleep_day<learn>(p,mp,agent,ep);
            } else {
                ep.lost=1;
                if(learn) agent.reward(-256);
            }
        }
        __syncwarp();
    }
    ep.levels=p.levels;
    ep.alive=player_mask(p.hp);
    ep.final_form=p.form;
    ep.survivors=__popc(ep.alive);
    ep.hp_left=part(p.hp,0)+part(p.hp,1)+part(p.hp,2)+part(p.hp,3);
    return ep;
}
