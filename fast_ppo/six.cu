// Small scenario with byte-packed HP and six groups.
using Episode = BasicCounters;
D void collect(u64 *out,const Episode &ep) {collect_common(out,ep);}

D int byte(u32 x, int slot) { return (x>>(slot*8))&255; }
D int alive(u32 x) {
    return (byte(x,0)>0) | ((byte(x,1)>0)<<1) | ((byte(x,2)>0)<<2) | ((byte(x,3)>0)<<3);
}
D int total(u32 x) { return __dp4a(x,0x01010101u,0u); }
D u32 harm(u32 hp, int slot, int damage) {
    return hp-(u32(min(byte(hp,slot),damage))<<(8*slot));
}
D u32 rest(u32 hp) {
    // Warrior lord (+15) plus native (+5), no land, no resurrection.
    u32 out=0;
    #pragma unroll
    for (int i=0;i<4;i++) {
        int x=byte(hp,i), cap=byte(PARTY,i);
        out|=u32(x ? min(cap,x+cap/5) : 0)<<(8*i);
    }
    return out;
}
D int hurt(u32 hp) {
    return ((byte(hp,0)-1u < REST_HP-1u) | (byte(hp,1)<REST_HP+20) |
            (byte(hp,2)-1u < REST_HP-1u) | (byte(hp,3)-1u < CAST_HP-1u));
}

D int world_id(int mask,int pos,u32 hp,int nights) {
    return (2*mask+(hurt(hp) & (nights+__popc(mask)<DAYS)))*CELLS + pos;
}
D int attack_power(int who) { return who==1 ? 50 : (who==3 ? 15 : 25); }
D int category(int x,int power) { return (x!=0)+(x>power); }
D int fight_id(int foe,int who,u32 hp,u32 foes) {
    int p=attack_power(who);
    int code=category(byte(foes,0),p)+3*category(byte(foes,1),p)+9*category(byte(foes,2),p);
    int own=byte(hp,who);
    bool focus=(byte(hp,0)-1u >= own-1u) && (byte(hp,1)>=own) && (byte(hp,2)-1u >= own-1u);
    return NAV+((foe*4+who)*4+2*int(focus)+(own<=byte(PARTY,who)/2))*27+code;
}
D int reachable(int who, int live, int front) {
    if (who==3) return 1; // area attack
    int near=who==0 ? 3 : (who==2 ? 6 : 7);
    int group=live&front;
    if (!group) group=live;
    return group&near ? group&near : group;
}
D int legal_fight(int state) {
    int code=(state-NAV)%27, kind=(state-NAV)/108;
    int live=(code%3!=0) | ((code/3%3!=0)<<1) | ((code>=9)<<2);
    return 8|reachable(kind&3,live,front_mask[kind/4]);
}
D int foe_target(int idx,int front,u32 hp,int defended) {
    int live=alive(hp);
    int targets=(front&(1<<idx)) ? reachable(idx,live,7) : live;
    int best=0,best_cost=10000;
    #pragma unroll
    for(int i=0;i<4;++i) {
        int cost=byte(hp,i)<<((defended>>i)&1);
        if ((targets&(1<<i)) && cost<best_cost) {
            best=i; best_cost=cost;
        }
    }
    return best;
}

// A battle advances one activated unit at a time. Enemy actions never
// contribute to the numerator of training throughput.
template<bool learn>
D bool fight(int group, u32 &hp, Agent &agent,Random &r,Episode &ep) {
    u32 foes=foe_hp[group];
    int front=front_mask[group];
    u32 powers=foe_damage[group];
    int guard=0;
    int count=norders[group], base=order_base[group];
    for(int round=0; round<ROUNDS; round++) {
        u32 order=orders[base+r.range(count)];
        ep.init_rounds++;
        #pragma unroll 1
        for(int turn=0;turn<7;turn++,order>>=3) {
            int who=order&7;
            if(who<4) {
                if (!byte(hp,who)) continue;
                guard &= ~(1<<who);
                int s=fight_id(group,who,hp,foes);
                int mask=8|reachable(who,alive(foes),front);
                int action=agent.act(s,mask,r);
                ep.tactics++;
                if(action==3) {
                    guard|=1<<who;
                    ep.guards++;
                } else if (who==3) {
                    #pragma unroll
                    for(int i=0;i<3;i++) foes=harm(foes,i,r.hit(15));
                } else {
                    foes=harm(foes,action,r.hit(attack_power(who)));
                }
                if(learn) agent.append(s,action,-2);
                if(!foes) {
                    return true;
                }
            } else {
                int i=who-4;
                if (!byte(foes,i)) continue;
                int target=foe_target(i,front,hp,guard);
                int amount=r.hit(byte(powers,i));
                if(guard & (1<<target)) amount=(amount+1)>>1;
                ep.enemy_actions++;
                int damage=min(byte(hp,target),amount);
                hp-=u32(damage)<<(8*target);
                // Opponent acts between decisions. Charge the action that preceded it.
                if(learn && !byte(hp,target)) agent.reward(-45);
                if (!byte(hp,1)) {
                    return false;
                }
            }
        }
    }
    return false;
}

// Regroup lanes at encounter boundaries instead of interleaving one entire
// battle with each step taken by a different lane. Each thread still controls
// its own path, random stream and action distribution.
template<bool learn>
D Episode play(Agent &agent, Random &r) {
    Episode ep;
    int pos=start_pos[r.range(4)], mp=10, mask=63;
    u32 hp=PARTY;
    #pragma unroll 1
    for (int encounter=0;encounter<6;encounter++) {
        int contact=0;
        if(!ep.lost && ep.nights<DAYS) {
            #pragma unroll 1
            for(;;) {
                int s=world_id(mask,pos,hp,ep.nights);
                int a=agent.act(s,0,r);
                ep.moves++;
                if (a==8) {
                    mp=0;
                    ep.rests++;
                } else {
                    pos+=delta[a];
                    mp--;
                    contact=zone[pos]&mask;
                }
                int reward=-2;
                if(!contact && !mp) {
                    mp=10;
                    ep.nights++;
                    hp=rest(hp);
                    reward-=8+(ep.nights==DAYS?640:0);
                }
                if(learn) agent.append(s,a,reward);
                if(contact || ep.nights==DAYS) break;
            }
        }
        if (!__any_sync(0xffffffffu,contact)) break;
        if(contact) {
            int reward=0;
            mp-=5;
            if(fight<learn>(__ffs(contact)-1,hp,agent,r,ep)) {
                ep.victories++;
                mask^=contact;
                ep.clear=!mask;
                reward+=300+ep.clear*1500;
                if(mp<=0 && mask) {
                    ep.nights++;
                    mp=10;
                    hp=rest(hp);
                    reward-=8+(ep.nights==DAYS?640:0);
                }
            } else {
                reward-=256;
                ep.lost=1;
            }
            if(learn) agent.reward(reward);
        }
        __syncwarp();
    }
    ep.survivors=__popc(alive(hp));
    ep.hp_left=total(hp);
    return ep;
}
