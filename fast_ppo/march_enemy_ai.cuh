// Scripted opponent, following stoix/envs/number_grid_enemy_ai.py.
// Party indices are formation slots. Enemy indices are compact: always
// convert through slot() before applying the original cell ordering.
struct AiPick {
    int index=-1,score=-1,tie=-1;
    D void offer(int i,int group,int value,int rank,bool flip,u32 coins) {
        value=min(AI_SPAN/2-1,max(1-AI_SPAN/2,value));
        int key=(AI_GROUPS-group)*AI_SPAN+value+AI_SPAN/2;
        // The last successful coin replaces all earlier equal candidates.
        // If no coin wins (or this is a strict rule), keep the first cell.
        int order=(flip && (coins&bit(rank))) ? 16+rank : 15-rank;
        if(key>score || (key==score && order>tie)) {
            index=i;score=key;tie=order;
        }
    }
};

D int enemy_form(const Combat &b,int i) {
    return (b.imp&bit(i))?AI_IMP:unit_ai[b.enemy(i)];
}
D int party_type(const Combat &b,const Party &p,int j) {
    int k=b.forms.get(j);
    return ((b.ally_imp&bit(j)) || (k==U_FENRIR && unit_number[p.id(j)]==164))?p.id(j):k;
}
D int ai_source(int k) {return unit_source[k]?unit_source[k]:S_WEAPON;}
D bool can_affect_party(const Combat &b,int targets,int source) {
    #pragma unroll 1
    for(int z=targets;z;z&=z-1)
        if(!(unit_immune[b.forms.get(first(z))]&source)) return true;
    return false;
}
D bool enemy_able(const Combat &b,int i) {
    if(!b.foes.get(i) || (b.routed&bit(i))) return false;
    int source=(b.imp&bit(i))?S_WEAPON:ai_source(b.enemy(i));
    return b.role(i)==3 || can_affect_party(b,b.targets(i),source);
}
D bool party_able(const Combat &b,int j,int live) {
    if(!(b.active&bit(j)) || (b.fleeing&bit(j))) return false;
    int k=b.forms.get(j),role=unit_role[k];
    if(role==3) return true;
    int targets=role?live:b.sword(j,live),source=ai_source(k);
    #pragma unroll 1
    for(int z=targets;z;z&=z-1)
        if((b.imp&bit(first(z))) || !(unit_immune[b.enemy(first(z))]&source)) return true;
    return false;
}
D bool enemy_can_harm(const Combat &b,int live) {
    #pragma unroll 1
    for(int z=live;z;z&=z-1) {
        int i=first(z);
        if((enemy_form(b,i)&AI_HARMS) && enemy_able(b,i)) return true;
    }
    return false;
}

// Return a mask so the caller can handle area attacks without an arbitrary
// target. An empty mask is a real DEFEND, including against full immunity.
D int enemy_attack_targets(const Combat &b,const Party &p,int i,int damage,Random &r) {
    int role=b.role(i),targets=b.targets(i);
    if(!targets) return 0;
    int own=enemy_form(b,i),cl=own&31,second=(own&AI_HITS)?(own>>5)&31:0;
    int source=(b.imp&bit(i))?S_WEAPON:ai_source(b.enemy(i));
    bool ghost=cl==3 || cl==9,scare=cl==7,witch=cl==22;
    bool use_stun=ghost || second==3 || second==9;
    int live=(use_stun || scare || second==7)?alive_enemies(b.foes):0;
    bool viable=use_stun && enemy_can_harm(b,live);
    if(ghost && !viable) return 0;
    if(role==2) {
        #pragma unroll 1
        for(int z=targets;z;z&=z-1) {
            int j=first(z);
            if(!(unit_immune[b.forms.get(j)]&source) &&
               !(unit_class_immune[party_type(b,p,j)]&(1u<<cl))) return targets;
        }
        return 0;
    }

    bool melee=role==0,control=ghost || scare || witch;
    if(control) targets=b.active;
    int highest=1;
    if(second==18) {
        #pragma unroll 1
        for(int z=targets;z;z&=z-1)
            highest=max(highest,int(unit_level[party_type(b,p,first(z))]));
    }
    bool periodic=second==12 || second==13 || second==23;
    u64 carried=second==12?b.ally_dot.amounts[0]:second==13?b.ally_dot.amounts[1]:b.ally_dot.amounts[2];
    int summoned=b.is_summon()?63:b.conjured;
    u32 coins=(control || (melee && summoned) || second==18 || second==25 ||
               second==7 || viable)?r.draw():0;
    AiPick pick;
    #pragma unroll 1
    for(int z=targets;z;z&=z-1) {
        int j=first(z),key=bit(j),rank=ai_cell[j];
        int k=b.forms.get(j),id=party_type(b,p,j),xp=unit_exp[id];
        bool leaving=b.fleeing&key,disabled=b.paralyzed&key,temporary=summoned&key;
        int hp=p.life(j),ar=b.armor(j,p);
        int armor=(b.defending&key)?min(90,ar+(100-ar)/2):ar;
        int effective=hp+hp*armor/100;
        int form=(b.ally_imp&key)?AI_IMP:unit_ai[k];
        int score=10000+((form&AI_PLAIN)?(effective<=damage?effective:-effective):
                         xp*((form>>AI_WEIGHT)&15));
        if(byte(b.ally_wards,j)&source) score=int(score*AI_WARD_FACTOR);
        bool exposed=!(unit_immune[k]&source);

        // A lethal blow to a permanent unit overrides secondary effects.
        // The original single-target control rules can choose an immune
        // target. The actual attack still checks immunity and unused wards.
        if(!control && exposed && !temporary && effective<=damage && damage>0)
            pick.offer(j,0,score,rank,false,coins);
        else if(witch) {
            if(!(b.ally_imp&key) && !(EMPIRE_ARMOR && p.id(j)==U_MIZRAEL))
                pick.offer(j,hp*5>b.capacity(j) && !leaving?1:2,xp,rank,true,coins);
        } else if(viable && !disabled) {
            bool able=party_able(b,j,live);
            pick.offer(j,leaving?3:able?1:2,leaving?rank:xp,rank,!leaving&&!able,coins);
        } else if((scare || second==7) && !leaving) {
            pick.offer(j,party_able(b,j,live)?1:2,xp,rank,true,coins);
        } else if(second==18 && highest>1 && unit_level[id]==highest)
            pick.offer(j,leaving?2:1,xp,rank,true,coins);
        else if(second==25 && !leaving && !disabled)
            pick.offer(j,hp*4>=b.capacity(j)?1:2,ar,rank,true,coins);
        else if(!control && exposed) {
            if(periodic && !byte(carried,j))
                pick.offer(j,1,score,rank,false,coins);
            else
                pick.offer(j,melee&&temporary?5:4,melee?-effective:score,rank,melee&&temporary,coins);
        }
    }
    return pick.index<0?0:bit(pick.index);
}

D int enemy_occupied(const Combat &b,int live) {
    int cells=b.foe_slots(live);
    #pragma unroll 1
    for(int z=live;z;z&=z-1) {
        int j=first(z);
        if(unit_size[b.enemy(j)]==2) cells|=bit(col(b.slot(j))+3);
    }
    return cells;
}
D int enemy_disabled(const Combat &b) {
    int disabled=b.stone;
#ifdef CAN_TOOL_PARALYSIS
    disabled|=b.long_paralysis;
#endif
    return disabled;
}
D int enemy_ailment(const Combat &b,int j,int disabled) {
    int key=bit(j);
    if(b.imp&key) return 1;
#ifdef GEAR_TRANSFORM
    if(b.original_ids.get(j)) return 1;
#endif
    if(disabled&key) return 2;
    if(byte(b.foe_dot.amounts[0],j)) return 3;
    if(byte(b.foe_dot.amounts[1],j)) return 4;
    if(byte(b.foe_dot.amounts[2],j)) return 5;
    return 9;
}

// A party spell only needs an indication that there is work. For a
// single heal, rank HP fractions by cross products so equal ratios tie.
D int enemy_support_target(const Combat &b,int who,int live,Random &r) {
    int k=b.enemy(who),cl=unit_primary[k],secondary=unit_second[k];
    int disabled=enemy_disabled(b);
    if(unit_reach[k]==1 && (cl==6 || cl==24)) {
        if(cl==24) return who;
        #pragma unroll 1
        for(int z=live;z;z&=z-1) {
            int j=first(z);
            if(b.foes.get(j)<unit_hp[b.enemy(j)] ||
               ((unit_ai[k]&AI_MASS_CURE) && enemy_ailment(b,j,disabled)<9)) return who;
        }
        return -1;
    }
    u32 coins=r.draw();
    AiPick pick;
    if(secondary==14) {
        int occupied=enemy_occupied(b,live);
        #pragma unroll 1
        for(int z=63&~(live|b.summoned|b.enemy_escaped|b.foe_revived);z;z&=z-1) {
            int j=first(z),v=b.enemy(j),slot=b.slot(j);
            if(!v || (occupied&bit(slot)) || (unit_size[v]==2 && (occupied&bit(col(slot)+3)))) continue;
            pick.offer(j,0,0,ai_cell[slot],true,coins);
        }
        if(pick.index>=0) return pick.index;
    }
    int best_hp=0,best_cap=1,best_group=3;
    #pragma unroll 1
    for(int z=live;z;z&=z-1) {
        int j=first(z),v=b.enemy(j),key=bit(j),rank=ai_cell[b.slot(j)];
        int hp=b.foes.get(j),cap=unit_hp[v],xp=unit_exp[v];
        bool aside=(b.routed|b.summoned)&key,steady=!((disabled|b.routed)&key);
        bool hitter=enemy_form(b,j)&AI_HITS;
        if(cl==19) {
            if(j!=who && steady && (b.acted&key) && !((b.add_turns|b.fresh)&key) &&
               (enemy_form(b,j)&31)!=19 && b.strength(j)>0 && enemy_able(b,j))
                pick.offer(j,hitter?1:2,xp,rank,true,coins);
        } else if(cl==8 || cl==24) {
            if(steady && (cl==24 || (hitter && j!=who)))
                pick.offer(j,4*hp>=cap?1:2,xp,rank,true,coins);
            else if(cl==8 && secondary==16) {
                int ailment=enemy_ailment(b,j,disabled);
                if(ailment<9) pick.offer(j,aside?4:3,(5-ailment)*20000+min(19999,xp),rank,true,coins);
            }
        } else if(hp<cap) {
            int group=aside?2:1,compare=hp*best_cap-best_hp*cap;
            if(group<best_group || (group==best_group && compare<0)) {
                pick=AiPick{};
                best_hp=hp;best_cap=cap;best_group=group;
            } else if(group>best_group || compare>0) continue;
            pick.offer(j,group,0,rank,true,coins);
        }
    }
    return pick.index;
}

// Before initiative, look on both sides. Prefer a useful attack matching
// the copier's row. Compare base XP, but inherit the actual current rank.
D int enemy_copy(Combat &b,const Party &p,int who,Random &r,Episode &ep) {
    int live=alive_enemies(b.foes),mine=b.enemy(who);
    bool front=b.slot(who)<3;
    u32 coins=r.draw();
    AiPick pick;
    #pragma unroll 1
    for(int z=b.active|((live&~bit(who))<<6);z;z&=z-1) {
        int t=first(z),j=t%6;
        bool own=t>=6;
        int id=own?b.enemy(j):party_type(b,p,j);
        if(unit_size[id]!=1 || unit_copy_forbidden[id] || unit_primary[id]==20) continue;
        bool imp=(own?b.imp:b.ally_imp)&bit(j);
        int k=imp?U_SMALL_IMP:own?id:b.forms.get(j),form=imp?AI_IMP:unit_ai[k];
        bool useful=(form&AI_HARMS) && ((form&31)==17 || can_affect_party(b,b.active,ai_source(k)));
        int rank=own?5-ai_cell[b.slot(j)]:6+ai_cell[j];
        int group=!useful?3:bool(form&AI_CLOSE)==front?1:2;
        pick.offer(t,group,unit_exp[unit_base[id]],rank,true,coins);
    }
    if(pick.index<0) return 0;
    int j=pick.index%6;
    bool own=pick.index>=6;
    int k=own?((b.imp&bit(j))?U_SMALL_IMP:b.enemy(j)):b.forms.get(j);
    int hp=own?b.foes.get(j):p.life(j);
    b.foes.set(who,min(int(unit_hp[k]),scaled_hp(b.foes.get(who),unit_hp[mine],hp)));
    b.ids.set(who,k);
    b.foe_wards=put(b.foe_wards,who,ward_flags(k),8);
    b.foe_broken=put(b.foe_broken,who,0,8);
    b.foe_slow&=~bit(who);
    b.foe_weak&=~bit(who);
    b.buff=put(b.buff,who,0,8);
    ++ep.m[M_ai_copies];
    LOG(33,who,k);
    return k;
}
