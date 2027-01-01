// The categorical head starts with NumberGrid.action_names, with additional
// names for native-only commands. No navigation macro, target hint or value
// of a cached policy row is given to either network.
D int family(int s) {
    if(s<GOAL_ID) return s<2048?0:(s<4096?1:2);
    if(s<FIELD_ID) return 3;
    if(s<SLOT_ID) return 4;
    if(s<HIRE_ID) return 5;
    if(s<TONIC_ID) return 6;
    if(s<SHOP_ID) return 7;
    if(s<CIVIC_ID) return 8;
    if(s<TOWN_ID) return 9;
    if(s<TRAINER_ID) return 10;
    if(s<BUILD_ID) return 11;
    if(s<COPY_ID) return 12;
    if(s<CAPITAL_ID) return 13;
    if(s<NAV) return 14;
    if(s<EQUIP_ID) return 15;
    if(s<USE_ID) return 16;
    if(s<SPECIAL_ID) return 17;
    return 18;
}

D int policy_index(const ProfileStep &q,int kind,int s,int a) {
    if(kind==TRAVEL_ONE) return profile_dirs[a];
    if(kind==TACTIC) {
        if(a>=6) return 8+a; // defend, wait, retreat
        const Combat &b=*q.combat;
        int k=b.forms.get(q.actor);
        if(unit_role[k]==3 || unit_primary[k]==17) return 8+a;
        int target=unit_role[k]==2?first(alive_enemies(b.foes)):a;
        return 8+b.slot(target);
    }
    if(kind==ABILITY) return A_SKILL+a;
    if(kind==CAST_SPELL) return a==31?17:profile_cast[a];
    if(kind==LEARN_SPELL) return a==31?17:profile_study[a];
    if(kind==CITY_UPGRADE) return a?profile_town[s]:17;
    if(kind==EQUIPMENT) return profile_equip[a];
    if(kind==MARKET) return a?profile_market[s+a-1]:17;
    int group=family(s);
#ifdef LEGIONS_SAGA
    if(s>=5120 && s<5632) return a?profile_garrison_hire[a-1]:17;
    if(s>=5632 && s<6144) return a?profile_take[a-1]:17;
#endif
    if(group==13) {
        if(s==COPY_ID+128+3 && q.actor>=0 && q.combat &&
           unit_number[q.combat->forms.get(q.actor)]==164) return a?56:17;
        if(s<COPY_ID+128 && a<6) return 57+a;
    }
    if(group==15 && a<6) return 8+a;
    return A_MENU+a;
}

__device__ __noinline__ int ProfileStep::draw(int s,Random &r,int kind,unsigned bits) {
    if(kind==NORMAL_MENU) {
        if(unsigned(s)>=STATES) profile_error(metrics,2);
        bits=legal[s];
    }
    if(cursor<state->used) {
        int a=replay(r);
        if(a>31 || !(bits&(1u<<a))) profile_error(metrics,3);
        return a;
    }
    if(!bits) profile_error(metrics,4);
    for(unsigned b=bits;b;b&=b-1) {
        int a=first(b);
        offer(policy_index(*this,kind,s,a),a);
    }
    yield(s,kind);
    return 0;
}

// Native Services checks the same inventory, access, affordability, legal
// formation changes and targets as March. Collapse the menu tree into one
// command, e.g. potion type + slot. Replay only re-applies that one command.
__device__ __noinline__ bool ProfileStep::services(Random &r,Party &p,const Services &menu) {
    auto &ep=*world;
    if(cursor==state->used) {
        if(merge_travel) {
            int direction=-1,entrance=-1;
            int moves=travel_options(p,direction,entrance)|256;
            for(int q=moves;q;q&=q-1) offer(profile_dirs[first(q)],31*64+first(q));
        } else offer(17,0);
        for(int t=1;t<=6;t++) {
            if(t<=4 && !(menu.mask&bit(t))) continue;
            int targets=t==6?menu.raise:(t==5?menu.paid:(t==4?menu.dead:menu.wounded));
            for(int q=targets;q;q&=q-1) {
                int i=first(q);
                offer(t<=4?profile_potions[(t-1)*6+i]:44+6*(t-5)+i,t*64+i);
            }
        }
        for(int q=menu.tonics;q;q&=q-1) {
            int k=first(q);
            for(int z=buff_targets(p,k);z;z&=z-1) {
                int i=first(z);
                offer(profile_potions[(k+4)*6+i],(7+k)*64+i);
            }
        }
        if(menu.lessons) {
            for(int q=menu.lessons&63;q;q&=q-1) offer(profile_train[first(q)],27*64+first(q));
        } else if(menu.trade) {
            for(int q=menu.trade;q;q&=q-1) offer(profile_buy[first(q)],28*64+first(q));
        } else {
            for(int q=menu.hires;q;q&=q-1) offer(profile_hire[first(q)],29*64+first(q));
        }
        if(menu.mask&256) {
            int large=p.large(),occ=p.occupied();
            for(int i=0;i<5;i++) for(int j=i+1;j<6;j++)
                if(swap_legal(p,i,j,large,occ)) offer(profile_swap[6*i+j],30*64+i*6+j);
        }
        yield(FIELD_ID,SERVICE);
    }
    int code=replay(r),t=code>>6,i=code&63;
    if(t==31) {planned=i;return false;}
    ++ep.moves;++ep.m[M_field_orders];
    if(!code || ep.capped()) return false;
    bool ok;
    if(t==30) {
        ok=swap_pair(p,ep,i/6,i%6);
        if(ok) ++ep.m[M_swaps];
    } else if(t==29) ok=enlist(p,ep,i);
    else if(t==28) ok=buy(p,ep,i);
    else if(t==27) ok=lesson(p,ep,i);
    else if(t>=7) {
        ok=drink(p,ep,t-7,i);
        if(ok && live() && !(P_PERMANENT&bit(t-7))) {
            state->score.pending=true;
            ++state->score.drinks;
        }
    } else {
        bool revive=(t==4 || t==6) && i==p.leader && !p.alive();
        ok=treat(p,ep,t,i);
        if(revive && p.alive()) {
            ++ep.m[M_gear_recovered];
            int bonus=p.kit.increased_move(army[2]);
            *mp=min(p.moves(),*mp+bonus);
            ep.m[M_gear_boot_mp]+=bonus;
        }
    }
    if(!ok) profile_error(metrics,5);
    return true;
}

__device__ int ProfileStep::travel_options(const Party &p,int &direction,int &entrance) {
    auto &ep=*world;
#ifdef LEGIONS_SAGA
    int moves=sg_direct(ep,p,*mp);
    // Keep an attack on a ruin accessible from its regular approach square.
    // The entrance is the only blocked tile this command may target.
    for(int j=0;j<SALT_RUINS;j++) {
        int enc=RUIN_FIRST+j;
        if(!ep.dist(SG_VAULT+j,ep.pos) && ep.visible(enc) && ep.hostile(enc,1)) {
            for(int k=0;k<8;k++) if(ep.pos+delta[k]==sg_entrance[j]) {
                entrance=enc;direction=k;moves|=bit(k);
            }
        }
    }
    return moves;
#else
    return salt_directions(p,ep);
#endif
}

__device__ __noinline__ int ProfileStep::construction(Random &r,const Party &p) {
    auto &ep=*world;
    int civic=int(!ep.temple && p.gold>=TEMPLE_PRICE);
    if(!ep.tower && p.gold>=TOWER_PRICE && CAN_STUDY) civic|=2;
    bool legion=faction()==F_LEGIONS;
    int choices=0;
    if(legion) choices=building_mask(p);
    else for(int i=0;i<5;i++) choices|=branch_mask(p,parent_house(p,i))<<(i*2);
    if(!civic && !choices) return 0;
    if(cursor==state->used) {
        offer(17,0);
        if(civic&1) offer(profile_civic[1],1);
        if(civic&2) offer(profile_civic[2],2);
        for(int q=choices;q;q&=q-1) {
            int a=first(q);
            int n=legion?house(p,a+1):branch_links[2*parent_house(p,a/2)+a%2]-1;
            offer(profile_build[n],3+a);
        }
        yield(BUILD_ID,HOUSE);
    }
    ++ep.moves;
    return replay(r);
}

#ifndef LEGIONS_SAGA
__device__ __noinline__ int ProfileStep::garrison(Random &r,int hires,int treats,int store,
                                                  int take,int shift) {
    auto &def=world->reserve;
    if(cursor==state->used) {
        offer(17,0);
        for(int k=1;k<=4;k++) {
            for(int q=k==1?hires:k==2?treats:k==3?store:take;q;q&=q-1) {
                int i=first(q);
                int action=k==1?profile_garrison_hire[i]:
                           k==2?profile_restore[i+6*int(!def.life(i))]:
                           k==3?profile_store[i]:profile_take[i];
                offer(action,64*k+8*i);
            }
        }
        for(int q=shift;q;q&=q-1) {
            int i=first(q);
            for(int t=salt_swap_targets(def,i);t;t&=t-1) {
                int j=first(t);
                if(i<j || !def.id(j))
                    offer(profile_garrison_swap[min(i,j)*6+max(i,j)],5*64+i*8+j);
            }
        }
        yield(LANDMARK_ID,GARRISON);
    }
    return replay(r);
}
#endif

__device__ __noinline__ int ProfileStep::item(Random &r,const Party &p,unsigned choices,
                                             int dead,int injured) {
    if(cursor==state->used) {
        offer(17,0);
        for(unsigned q=choices;q;q&=q-1) {
            int hand=first(q),id=p.hand(hand);
            bool enemy=false;
            int bits=id==4?dead:injured;
#ifdef BATTLE_TOOLS
            if(id>4) {
                int k=id-5;
                enemy=tool_enemy[k];
                bits=tool_targets(*combat,p,k,dead,injured);
                if(tool_party[k]) bits&=-bits;
            }
#endif
            for(int t=bits;t;t&=t-1) {
                int i=first(t),target=enemy?combat->slot(i):i;
                offer(profile_item[12*int(enemy)+6*hand+target],(hand+1)*64+i);
            }
        }
        yield(USE_ID,ITEM_TARGET);
    }
    return replay(r);
}
