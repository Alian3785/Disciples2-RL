// March's equipment shares the existing hit roll, wards, formation and XP.
// Each physical talisman keeps its own charges and one use per encounter.
#ifdef GEAR_PROCS
D void artifact_strikes(Combat &b,const Party &p,Random &r,Episode &ep,
                        int round,int connected,int primary,int attacker) {
    int targets=connected&alive_enemies(b.foes);
    int checked=__popc(primary);
    #pragma unroll 1
    for(int q=0;q<2 && targets;q++) {
        int id=q?b.kit.b:b.kit.a,kind=gear_status[id],source=gear_source[id];
        if(!kind || (q && id==b.kit.a) || (kind==1 && round>=40)) continue;
        int n=__popc(targets),idx=0;
        #pragma unroll 1
        for(int z=targets;z;z&=z-1,++idx) {
            int i=first(z),key=bit(i),k=b.enemy(i);
            if(kind==1 && source==S_MIND && (b.stone&key)) continue;
            if(kind==1 && source==S_EARTH && (b.long_paralysis&key)) continue;
            if(kind==4 && EMPIRE_ARMOR && b.group==MIZRAEL) continue;
            if(kind==3 && unit_neutral[k]) continue;
            int falloff=unit_role[attacker]==2?10*(checked+idx):0;
            int chance=gear_chance[id]-falloff;
            if(chance<0 || !connects(r,chance/n)) {targets&=~key;continue;}
            if(!(b.imp&key) && ((kind==2 && unit_antitoxin[k]) || resisted(b.foe_wards,i,k,source))) continue;
            if(kind==1) petrify(b,i,p.leader);
            if(kind==2) b.foe_dot.set(0,i,round,gear_poison[id]);
#ifdef GEAR_TRANSFORM
            if(kind==3) {
                if(!unit_lower[k] || (b.imp&key) || lane(b.original_ids,i)) continue;
                b.change_enemy(i,unit_lower[k],round);
            }
#endif
            if(kind==4) {
                b.imp|=key;
                b.changed_at=put(b.changed_at,i,round,8);
            }
            ++ep.m[M_gear_proc];
            LOG(46,id,i);
        }
        checked+=n;
    }
}
#endif

#ifdef BATTLE_TOOLS
D int hand_class(int item) {return item>4?tool_hand[item-5]:item;}
D int tool_targets(const Combat &b,const Party &p,int tool,int dead,int injured) {
    int kind=tool_kind[tool];
#ifdef CAN_TOOL_FEAR
    if(kind==TOOL_FEAR) return alive_enemies(b.foes)&~b.routed;
#endif
    if(tool_enemy[tool]) return alive_enemies(b.foes);
    if(kind==TOOL_HEAL) return injured;
    if(kind==TOOL_REVIVE) return dead;
#ifdef CAN_TOOL_SUMMON
    if(kind==TOOL_SUMMON) {
        int empty=63&~b.active;
        #pragma unroll
        for(int j=0;j<3;j++)
            if((b.active&bit(j)) && unit_size[b.forms.get(j)]==2) empty&=~bit(j+3);
        return empty;
    }
#endif
#ifdef CAN_TOOL_DAMAGE_BUFF
    if(kind==TOOL_DAMAGE_BUFF) {
        int targets=0;
        #pragma unroll
        for(int j=0;j<6;j++) if((b.active&bit(j)) && unit_damage[b.forms.get(j)] &&
                byte(b.item_boost,j)!=tool_mult[tool]-100) targets|=bit(j);
        return targets;
    }
#endif
    return b.active;
}

D void use_tool(Combat &b,Party &p,Episode &ep,Random &r,int hand,int tool,
                int targets,int round,Turns &order) {
    int kind=tool_kind[tool],amount=tool_amount[tool];
    int actor=p.leader;
    b.spent_hands|=bit(hand);
    p.kit.spend(tool);
    if(!p.kit.left(tool)) {
        p.unhand(hand);
        ++ep.m[M_gear_used_up];
    }
    ++ep.m[tool_uses[tool]>1?M_gear_talisman:M_gear_orbs];
    ++ep.m[M_gear_found+TOOL_USED+tool_key[tool]];
    ep.m[M_combat_user]=1;
    if(tool_enemy[tool]) {
        int before=alive_enemies(b.foes),loss=0;
        #pragma unroll 1
        for(int bits=targets;bits;bits&=bits-1) {
            int i=first(bits),key=bit(i),k=b.enemy(i);
            if(kind==TOOL_TRANSFORM && EMPIRE_ARMOR && b.group==MIZRAEL) continue;
            if(kind==TOOL_PARALYSIS && round>=40) continue;
#ifdef CAN_TOOL_PARALYSIS
            if(kind==TOOL_PARALYSIS && (b.long_paralysis&key)) continue;
#endif
#ifdef CAN_TOOL_FEAR
            if(kind==TOOL_FEAR && (b.routed&key)) continue;
#endif
            if(tool_accuracy[tool] && !connects(r,tool_accuracy[tool])) continue;
            if(!(b.imp&key)) {
                if(kind==TOOL_DOT && !tool_dot[tool] && unit_antitoxin[k]) continue;
                if(resisted(b.foe_wards,i,k,tool_source[tool])) continue;
            }
            if(kind==TOOL_DAMAGE || kind==TOOL_DRAIN) {
                int old=lane(b.foes,i);
                b.wound(i,rolled_hit(0,amount,r.range(6)),ep);
                loss+=old-lane(b.foes,i);
            }
#ifdef CAN_TOOL_DOT
            if(kind==TOOL_DOT) {
                int j=tool_dot[tool];
                b.foe_dot.set(!j?0:j==1?2:1,i,round,amount);
            }
#endif
#ifdef CAN_TOOL_PARALYSIS
            if(kind==TOOL_PARALYSIS) {
                b.long_paralysis|=key;
                b.paralyzed_at=put(b.paralyzed_at,i,round,8);
            }
#endif
#ifdef CAN_TOOL_FEAR
            if(kind==TOOL_FEAR) fear_enemy(b,i,actor,ep);
#endif
#ifdef CAN_TOOL_TRANSFORM
            if(kind==TOOL_TRANSFORM && !(b.imp&key)) {
#ifdef GEAR_TRANSFORM
                if(lane(b.original_ids,i)) continue;
#endif
                b.imp|=key;
                b.changed_at=put(b.changed_at,i,round,8);
            }
#endif
#ifdef CAN_TOOL_LYCANTHROPY
            if(kind==TOOL_LYCANTHROPY) b.change_enemy(i,tool_unit[tool],round);
#endif
#ifdef CAN_TOOL_DEBUFF_DAMAGE
            if(kind==TOOL_DEBUFF_DAMAGE) b.foe_weak|=key;
#endif
        }
        ep.m[M_gear_damage]+=loss;
        ep.m[M_damage_done]+=loss;
        if(loss) b.credit(before);
#ifdef CAN_TOOL_DRAIN
        if(kind==TOOL_DRAIN) {
            int pool=loss/2,h=min(b.capacity(actor)-p.life(actor),pool);
            p.hp.set(actor,p.life(actor)+h);
            ep.m[M_gear_healing]+=h;
            int rest=b.active&~bit(actor);
            if(tool_share[tool] && rest) {
                int per=(pool-h)/__popc(rest);
                for(int q=rest;q;q&=q-1) {
                    int i=first(q),gain=min(per,b.capacity(i)-p.life(i));
                    p.hp.set(i,p.life(i)+gain);
                    ep.m[M_gear_healing]+=gain;
                }
            }
        }
#endif
    } else {
        #pragma unroll 1
        for(int bits=targets;bits;bits&=bits-1) {
            int i=first(bits),key=bit(i);
            if(kind==TOOL_HEAL) {
                int gain=min(b.capacity(i)-p.life(i),amount);
                p.hp.set(i,p.life(i)+gain);
                ep.m[M_gear_healing]+=gain;
            }
            if(kind==TOOL_REVIVE) {
                b.forms.set(i,p.id(i));
                p.hp.set(i,max(1,b.capacity(i)*tool_percent[tool]/100));
                b.active|=key;b.raised|=key;b.revived_once|=key;
                b.revived_at.set(i,b.share);
                ++ep.m[M_gear_raised];
            }
#ifdef CAN_TOOL_DAMAGE_BUFF
            if(kind==TOOL_DAMAGE_BUFF) b.item_boost=put(b.item_boost,i,tool_mult[tool]-100,8);
#endif
#ifdef CAN_TOOL_EXTRA_TURN
            if(kind==TOOL_EXTRA_TURN) {
                b.friendly_extra=i;
                b.allied_bonus|=key;
            }
#endif
#ifdef CAN_TOOL_SUMMON
            if(kind==TOOL_SUMMON) {
                int v=tool_unit[tool];
                b.replaced_hp.set(i,p.life(i));
                b.saved_slots|=key;
                b.forms.set(i,v);
                p.hp.set(i,unit_hp[v]);
                b.ally_wards=put(b.ally_wards,i,ward_flags(v),8);
                b.conjurer=put(b.conjurer,i,actor,8);
                b.ally_dot.clean(i);
                b.active|=key;
                b.conjured|=key;
                b.raised&=~key;
                b.fleeing&=~key;
                b.feared&=~key;
                b.paralyzed&=~key;
                b.ally_long&=~key;
                b.defending&=~key;
                b.ally_imp&=~key;
                b.weak&=~key;
                b.slow&=~key;
                b.boosts=put(b.boosts,i,0,8);
                b.broken=put(b.broken,i,0,8);
#ifdef CAN_TOOL_DAMAGE_BUFF
                b.item_boost=put(b.item_boost,i,0,8);
#endif
                order.insert(i,unit_initiative[v]+r.range(10),b);
                ++ep.m[M_gear_spawns];
                ++ep.m[M_allied_summons];
            }
#endif
        }
    }
    LOG(45,tool,targets);
}
#endif
