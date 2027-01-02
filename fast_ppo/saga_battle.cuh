// Every fight, including AI against a neutral, resolves via March combat.
// Only a human-side battle appends policy samples. The AI uses a private
// agent with no path and cannot change the actions or return of the learner.
SG_FN int sg_exp_value(const Episode &ep,int g) {
    int value=0;
    for(int j=0;j<6;j++) if(lane(ep.health(g),j)) value+=unit_exp[lane(ep.roster(g),j)];
    return value;
}
D void sg_camp_xp(Episode &ep,int g,int j,int earned,bool escaped) {
    int k=lane(ep.roster(g),j),s=sg_lane(ep,g,j);
    if(!k || !lane(ep.health(g),j) || !unit_threshold[k]) return;
    if((unit_number[k]>=3001 && unit_number[k]<=3004) || unit_number[k]==8040) return;
    bool guard=ep.side[g]==1 && g>=SG_FIELDS && g<RUIN_FIRST;
    int next=0;
    if(guard) {
        if(!has_next_form(k)) return;
        next=promotion(ep.heroes[ep.selected],k);
    } else {
        if(ep.side[g]<2 || k>=SG_COMPACT || !sg_advance[k]) return;
        next=sg_advance[k];
        if(s!=sg_data(g,7) && unit_level[next]>ep.craft[ep.side[g]]+1) next=0;
    }
    int threshold=unit_threshold[k],xp=ep.army_xp[6*g+j]+max(1,earned);
    if(!escaped && xp>=threshold && next && next<1024 && unit_hp[next]<1024) {
        ep.army_xp[6*g+j]=0;
        ep.troops[g]=put(ep.troops[g],j,next,10);
        ep.life[g]=put(ep.life[g],j,unit_hp[next],10);
        if(!guard) ++ep.m[M_ai_promotions];
        ep.note(68,g,next);
    } else ep.army_xp[6*g+j]=min(xp,threshold-1);
}
SG_FN void sg_reward_battle(Episode &ep,const Combat &b,const Party &p,int result) {
    // Left-hand awards use formation slots. The other side uses compact
    // indices. Commit map HP first, so a promotion's full heal is retained.
    int g=ep.focus;
    if((ep.automatic || ep.defending) && g>=0) {
        sg_pack(ep,g,p);
        if(!ep.capped() && result>=0) {
            #pragma unroll 1
            for(int j=0;j<6;j++) if(lane(ep.health(g),j)) {
                int s=sg_lane(ep,g,j);
                bool escaped=b.escaped&bit(s);
                if(escaped || (b.active&bit(s))) {
                    int since=b.revived_at.get(s);
                    sg_camp_xp(ep,g,j,escaped?since:b.share-since,escaped);
                }
            }
        }
    }
    if(!ep.capped() && (result==-1 || result==0) && ep.side[b.group]>=2) {
        #pragma unroll 1
        for(int j=0;j<6;j++) if(lane(ep.health(b.group),j)) {
            bool escaped=b.enemy_escaped&bit(j);
            int since=b.counter_from.get(j);
            sg_camp_xp(ep,b.group,j,escaped?since:b.counter_share-since,escaped);
        }
    }
}
#ifdef SALT_CLEARING
// Count a map stack only on its first defeat by the Duke's field party.
// The simulator can refill a fort or create another wave in the same slot.
D void sg_salt_victory(Episode &ep,int g,bool unique) {
    if(ep.defending || ep.selected || !unique || g>=SG_FIRST) return;
    ++ep.salt_cleared;
    ep.salt_last_win=ep.day();
    if(ep.salt_cleared==3) ep.mark(4,5);
    if(ep.salt_cleared==10) ep.mark(5,12);
}
D int sg_salt_reward(int clears,int xp,int upgrades,int growth) {
    if(clears<=0) return 0;
    return min(1920,896*clears+min(384,2*max(0,xp))+256*min(2,max(0,upgrades))+512*max(0,growth));
}
#endif // SALT_CLEARING
#ifdef TRADE_TRAIN
// Snapshot the permanent party before the tactical battle awards XP,
// removes casualties or creates temporary combatants.
D int trade_strength(const Party &p) {
    int ranks=0;
    for(int j=0;j<6;j++) if(p.life(j)) ranks+=max(0,int(unit_level[p.id(j)])-1);
    return TRADE_LEVEL_REWARD*ranks;
}
D void trade_award(Episode &ep,int g,int amount) {
    if(g<1 || g>=SG_FIELDS || ep.achieved[g-1]) return;
    ep.mark(g-1,amount);
    ++ep.m[M_level_payouts];
    ep.m[M_level_bonus]+=amount;
}
#endif // TRADE_TRAIN
SG_FN void sg_kill_foe(Episode &ep,Party &p,int g,bool utility=false) {
    int i=ep.selected,hero=sg_control[i],at=ep.at[g];
    int post=g>=SG_FIELDS && g<RUIN_FIRST?g-SG_FIELDS:-1;
    int ruin=g>=RUIN_FIRST && g<SG_FIRST?g-RUIN_FIRST:-1;
    int killer=ep.defending?ep.focus:hero;
    bool unique=!(ep.looted[g>>6]&flag64(g&63));
    ep.looted[g>>6]|=flag64(g&63);
#ifdef SALT_CLEARING
    sg_salt_victory(ep,g,unique);
#endif // SALT_CLEARING
    if(ep.defending) ++ep.m[M_guard_wins];
    else {
        ++ep.victories;
        ++ep.m[M_slot_kills_0+i];
        if(!i) {
            ++ep.m[M_duke_kills];
            ep.m[M_duke_direct]+=!utility;
#ifdef SIMPLER_CAPITAL
            if(!utility && ep.m[M_duke_direct]==SG_PERSONAL_WINS) ep.mark(0,SG_READY_PAY);
#endif // SIMPLER_CAPITAL
        }
        if(SG_MISSION<=3 && i==1) ++ep.m[M_beth_kills];
        if(unique && sg_data(g,12)>=0) sg_treasure(p,ep,sg_data(g,12),ep.mp[i]);
        if(ruin>=0 && !(ep.closed&bit(ruin))) {
            ep.closed|=bit(ruin);
            ep.credit(p,sg_ruin_gold[ruin]);
            ep.m[M_ruin_income]+=sg_ruin_gold[ruin];
            sg_treasure(p,ep,sg_ruin_reward[ruin],ep.mp[i]);
            ep.record(p,16,ruin,sg_ruin_gold[ruin]);
        }
    }
    if(g==SG_OBJECTIVE && SG_MISSION>=6) {
        ep.m[M_quest_kills]=1;
        ep.m[M_boss_kill]=1;
        ep.m[M_boss_peak]=100;
    }
    sg_killed(ep,g,killer);
    // A summon can empty a garrison. Ownership and stores stay with the
    // settlement until a field party enters its now unguarded gate.
    if(post>=0 && !ep.defending && !utility) sg_capture(ep,post,1,hero);
    ep.record(p,15,g,utility,at);
}
SG_FN void sg_area_deaths(Episode &ep,Party &p) {
    for(int w=0;w<SG_WORDS;w++) {
        for(u64 bits=ep.area_dead[w];bits && !ep.done();bits&=bits-1) {
            int g=w*64+__ffsll(bits)-1;
            if(ep.exists(g)) sg_kill_foe(ep,p,g,true);
        }
        ep.area_dead[w]=0;
    }
}
// The unit of the objective is the entire opposing formation. Credit a
// threshold only when player damage crossed it. A neutral fight, healing
// and passing on a spell do not pay these bonuses.
D int sg_total_health(u64 hp) {
    int total=0;
    for(int j=0;j<6;j++) total+=lane(hp,j);
    return total;
}
D void sg_boss_progress(Episode &ep,u64 prior) {
    if(SG_MISSION<6) return;
    int before=sg_total_health(prior),after=sg_total_health(ep.health(SG_OBJECTIVE));
    if(after>=before) return;
    int full=sg_total_health(sg_hp[SG_OBJECTIVE]);
    ep.m[M_boss_peak]=max(ep.m[M_boss_peak],100*(full-after)/full);
    for(int n=1;n<=3;n++) {
        int limit=(4-n)*full;
        if(4*before>limit && 4*after<=limit) ep.mark(2*n-1,20+25*n);
    }
}
// Keep the biggest routine out of every call site, including triggered
// encounters and friendly settlement defense.
template<bool learn>
SG_FN int sg_tactics(int g,Party &p,Agent &agent,Random &r,Episode &ep,int summon) {
    ep.entry_hurt=p.wounded();
    ep.versus=g;
    bool objective=SG_MISSION>=6 && g==SG_OBJECTIVE && !ep.automatic;
#ifdef SIMPLER_CAPITAL
    int rounds_before=ep.init_rounds;
    if(objective && !ep.assault_ready()) {++ep.m[M_assault_early];return 0;}
#endif // SIMPLER_CAPITAL
    u64 prior=objective?ep.health(g):0;
    if(objective) {
        ++ep.m[M_boss_fights];
        ep.m[M_quest_seen]=1;
#ifdef SIMPLER_CAPITAL
        if(!ep.m[M_assault_parties]) {
            ep.m[M_assault_parties]=1;
            ep.m[M_assault_first_wins]=ep.m[M_duke_direct];
        }
        if(!summon) {
            ++ep.m[M_assault_personal];
            bool incubus=false;
            for(int j=0;j<6;j++) incubus|=p.life(j) && unit_number[p.id(j)]==SG_INCUBUS_NUMBER;
            ep.m[M_assault_incubus]+=incubus;
            ep.mark(4,SG_ASSAULT_PAY);
        }
#else // SIMPLER_CAPITAL
        ep.mark(4,45);
#endif // SIMPLER_CAPITAL
    }
    int result=battle<learn>(g,p,agent,r,ep,summon);
#ifdef SIMPLER_CAPITAL
    if(objective && !summon) {
        ep.m[M_assault_round2]+=ep.init_rounds-rounds_before>=2;
        ep.m[M_assault_round3]+=ep.init_rounds-rounds_before>=3;
    }
#endif // SIMPLER_CAPITAL
    // The common combat routine persists surviving defenders only. Make
    // the victory frame and the last damage threshold see the empty stack
    // before ownership changes, loot and the map's kill event are applied.
    if(result==1) ep.set_health(g,0);
    if(objective) sg_boss_progress(ep,prior);
    ep.record(p,76,g,result,ep.health(g));
    ep.versus=-1;
    return result;
}
template<bool learn>
SG_FN int sg_engage(Episode &ep,Agent &agent,Random &r,int g,bool forced=false,bool plan=false,bool intercept=false) {
    int i=ep.selected,hero=sg_control[i];
    Party &p=ep.heroes[i];
    if(!ep.hostile(g,1) || !ep.control(hero) || ep.done()) return 0;
#ifdef SALT_CLEARING
    int was_cleared=ep.salt_cleared,prior_level=p.level();
#endif // SALT_CLEARING
    ep.focus=hero;
    int &mp=ep.mp[i];
    int prior=p.moves();
    ep.defender_armor=forced?ep.defense(hero):0;
    int result=0;
    if(g==SG_OBJECTIVE && SG_MISSION>=6) ep.m[M_quest_seen]=1;
    if(ep.learned && !forced && !intercept) {
        u64 prior_hp=SG_MISSION>=6 && g==SG_OBJECTIVE?ep.health(g):0;
        int summon=magic_window<learn>(p,agent,r,ep,plan?PLAN_MAGIC:CONTACT_MAGIC,g,mp);
        if(prior_hp) sg_boss_progress(ep,prior_hp);
        sg_area_deaths(ep,p);
        if(!ep.done()) {
            if(summon<0) result=1;
            else if(summon>0 && sg_tactics<learn>(g,p,agent,r,ep,summon)==1) result=1;
        }
    }
    bool utility=result==1;
    int xp=ep.m[M_xp],up=ep.m[M_upgrades];
    if(!result && !plan && !ep.done()) {
        // As in S100, only the party initiating its own battle pays.
        // A failed summon followed by a personal attack costs this once.
        if(!forced) mp=max(0,mp-(prior+1)/2);
#ifdef TRADE_TRAIN
        int entry=trade_strength(p);
#endif // TRADE_TRAIN
        result=sg_tactics<learn>(g,p,agent,r,ep,0);
#ifdef TRADE_TRAIN
        if(result==1) trade_award(ep,g,entry);
#endif // TRADE_TRAIN
    }
    if(result==1) {
        sg_kill_foe(ep,p,g,utility);
#ifdef SALT_CLEARING
#else // SALT_CLEARING
        if(learn && !ep.done()) {
            int extra=min(120,ep.m[M_xp]-xp)+50*min(3,ep.m[M_upgrades]-up);
            agent.reward((g<SG_FIRST?100:10)+extra);
        }
#endif // SALT_CLEARING
        mp=max(0,mp+p.moves()-prior);
        sg_look(ep,i);
    } else if(result==-1 && !ep.capped()) {
        sg_killed(ep,hero,g);
    } else if(!plan && !ep.capped()) {
        // At least one member escaped. There is still a playable stack.
        mp=0;
        ep.rest_mask|=bit(i);
        ep.note(68,g);
    }
#ifdef SALT_CLEARING
    if(learn && agent.size && ep.salt_cleared>was_cleared)
        agent.reward(sg_salt_reward(ep.salt_cleared-was_cleared,ep.m[M_xp]-xp,
                                   ep.m[M_upgrades]-up,p.level()-prior_level));
#endif // SALT_CLEARING
    if(g>=SG_FIRST && sg_data(g,10)==4 && ep.exists(g)) sg_retire(ep,g,false);
    ep.defender_armor=ep.ai_spell=0;
    ep.focus=-1;
    return result;
}
template<bool learn>
SG_FN void sg_process_queue(Episode &ep,Agent &agent,Random &r) {
    int original=ep.selected;
    for(int j=0;j<ep.queue && !ep.done();j++) {
        int g=ep.pending[j],hero=ep.pending_target[j];
        if(!ep.control(hero) || !ep.hostile(g,1)) continue;
        sg_select(ep,sg_slot(hero));
        sg_engage<learn>(ep,agent,r,g,true);
    }
    ep.queue=0;
    sg_select(ep,original);
}
template<bool learn>
SG_FN int sg_defend(Episode &ep,Agent &agent,Random &r,int attacker,int guard) {
    // At a defended gate, the field stack and garrison are separate fights.
    // The automatic Baroness cannot be used as an extra tactical commander.
    bool bar=guard<0;
    Party reserve;
    if(bar) {
        reserve.units=reserve.hp=Six{};
        reserve.inv=0;reserve.skills=0;reserve.identity=-2;
        reserve.leader=1;reserve.place(1,U_BARONESS,ep.bar_hp);
    } else sg_unpack(reserve,ep,guard);
    reserve.gold=ep.heroes[0].gold;
    ep.defending=true;
    ep.defender_armor=bar?0:ep.defense(guard);
    ep.focus=guard;
    int result=sg_tactics<learn>(attacker,reserve,agent,r,ep,0);
    if(bar) ep.bar_hp=reserve.life(1);
    if(result==1) {
        sg_kill_foe(ep,reserve,attacker);
#ifdef SALT_CLEARING
        // Autonomous defenders affect the campaign, not the field bonus.
#else // SALT_CLEARING
        if(learn) agent.reward(28);
#endif // SALT_CLEARING
    } else if(!ep.capped()) {
        if(bar) {
            ep.bar_hp=0;ep.bar_at=-1;
            ++ep.m[M_baroness_dead];ep.note(84,attacker);
        } else {
            ++ep.m[M_guard_lost];
            int f=guard-SG_FIELDS;
            sg_killed(ep,guard,attacker);
            sg_capture(ep,f,ep.side[attacker],attacker);
        }
    }
    ep.defending=false;ep.focus=-1;ep.defender_armor=ep.ai_spell=0;
    return result;
}
SG_FN int sg_crossfire(Episode &ep,Random &r,int attacker,int g) {
    // No learning samples, no player buffs and no artificial win for either
    // side. Both retain their injuries, even when the attacker retreats.
    Party mobile;
    sg_unpack(mobile,ep,attacker);
    int prior=ep.enchantments;
    ep.enchantments=0;ep.automatic=true;ep.focus=attacker;
    int turns=ep.init_rounds,enemy=ep.enemy_actions,guards=ep.guards;
    Agent enemy_agent{nullptr,nullptr,0,nullptr,0};
    ++ep.m[M_ai_battles];
    int result=sg_tactics<false>(g,mobile,enemy_agent,r,ep,0);
    if(result==1) {
        sg_killed(ep,g,attacker);
        if(g>=SG_FIELDS && g<RUIN_FIRST) sg_capture(ep,g-SG_FIELDS,ep.side[attacker],attacker);
    } else if(result==-1) {
        ++ep.m[M_ai_losses];
        sg_killed(ep,attacker,g);
    }
    ep.note(68,attacker);
    if(ep.exists(g)) ep.note(68,g);
    ep.init_rounds=turns;ep.enemy_actions=enemy;ep.guards=guards;
    ep.enchantments=prior;ep.focus=-1;ep.automatic=false;
    return result;
}
