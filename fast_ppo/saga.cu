// A whole episode is owned by one GPU thread. Time runs by faction day,
// not by the number of commander switches. No neural or RNG state crosses
// a mission boundary. Only a verified Duke descriptor is read at reset.
SG_FN void sg_dawn(Episode &ep) {
    sg_select(ep,0);
#ifdef TOWN_FOCUS
    sg_town_hold(ep);
#endif // TOWN_FOCUS
    if(ep.nights) {
        magic_night(ep);
        sg_income(ep);
        sg_restore(ep);
#ifdef NO_AGENT_PLANTERS
#else // NO_AGENT_PLANTERS
        if(ep.bar_hp) ep.bar_mp=BARONESS_MP;
#endif // NO_AGENT_PLANTERS
        for(int i=0;i<SG_PARTIES;i++) {
            int g=sg_control[i];
            Party &p=ep.heroes[i];p.casting=0;
            if(!ep.control(g)) continue;
            int f=ep.fort(g);
            int bonus=f>=0?(f<SG_CAPS?35:ep.armor(f)):10*(ep.land.owner(ep.at[g])==1);
            ep.m[M_skill_healing]+=p.recover(bonus);
            ep.mp[i]=p.moves();
        }
        ep.note(7,ep.day());
    }
    ep.town_offers=0;ep.rest_mask=0;ep.travelled=0;
    sg_fire(ep,1,SG_DUKE,-1);
    sg_reveal(ep);
    for(int i=0;i<SG_PARTIES && !ep.done();i++) if(ep.control(sg_control[i])) {
        sg_select(ep,i);
        sg_enter(ep,sg_control[i]);
        ep.record(ep.heroes[i],85,sg_control[i],ep.mp[i]);
    }
    sg_select(ep,0);
}
D int sg_available(const Episode &ep) {
    int available=0;
    for(int i=0;i<SG_PARTIES;i++)
        if(ep.control(sg_control[i]) && ep.mp[i]>0) available|=bit(i);
    return available&~ep.rest_mask;
}
template<bool learn>
SG_FN void sg_day(Episode &ep,Agent &agent,Random &r) {
#ifdef CUDA_PROFILE
    int prior=-1;
    if(agent.step->resuming_day) {
        prior=agent.step->prior;
        agent.step->resuming_day=false;
    } else {
#endif // CUDA_PROFILE
    sg_dawn(ep);
    if(ep.done()) return;
#ifdef SALT_EXPLORATION
    sg_salt_advance(ep);
#ifdef SALT_CLEARING
#else // SALT_CLEARING
    int known=ep.m[M_explored],wins=ep.victories;
#endif // SALT_CLEARING
#endif // SALT_EXPLORATION
    if(ep.queue) sg_process_queue<learn>(ep,agent,r);
#ifdef NO_AGENT_PLANTERS
#else // NO_AGENT_PLANTERS
    if(sg_bar_available(ep)) {
        int ctx=min(7,ep.heroes[0].gold/250)+8*int(ep.temple)+16*int(ep.tower)+
                32*int(ep.nights>=5)+64*int(ep.heroes[0].vacant()>0)+128*int(ep.heroes[0].level()>=4);
        int hire=choice<learn>(agent,r,ep,BARONESS_ID+ctx,-1);
        if(hire) sg_hire_bar(ep);
    }
#endif // NO_AGENT_PLANTERS
    if(!ep.done()) construct<learn>(ep.heroes[0],agent,r,ep);
    if(!ep.done()) research<learn>(ep.heroes[0],agent,r,ep);
#ifdef NO_AGENT_PLANTERS
#else // NO_AGENT_PLANTERS
    if(ep.bar_hp) sg_bar_march(ep);
#endif // NO_AGENT_PLANTERS
#ifdef CUDA_PROFILE
    }
#else // CUDA_PROFILE
    int prior=-1;
#endif // CUDA_PROFILE
    #pragma unroll 1
    while(!ep.done()) {
#ifdef CUDA_PROFILE
        agent.step->checkpoint(ep,r,ep.heroes[ep.selected],ep.mp[ep.selected],prior);
#endif // CUDA_PROFILE
        int available=sg_available(ep);
        if(!available) break;
        int i=first(available);
        if(available&(available-1)) {
            int mask=available+(prior>=0?64:0);
            int ctx=int(ep.heroes[0].wounded()>1)+2*int(ep.heroes[1%SG_PARTIES].wounded()>1)+
                    4*int(ep.nights>=7)+8*int(ep.m[M_quest_seen]);
            i=sg_decision<learn>(agent,r,ep,ep.heroes[ep.selected],2048+mask+128*ctx,-1,nullptr);
            ++ep.m[M_switch_actions];
            if(i==6 || ep.done()) break;
        }
        if(i>=SG_PARTIES || !(available&bit(i))) {++ep.m[M_illegal];break;}
        sg_select(ep,i);
        Party &p=ep.heroes[i];
        int &mp=ep.mp[i];
#ifdef CUDA_PROFILE
        agent.step->party=&p;
        agent.step->mp=&mp;
#endif // CUDA_PROFILE
        ++ep.m[M_slot_orders_0+i];
        ep.record(p,56,i,mp);
        prior=i;
        if(p.skill_level()<p.level()) choose_skills<learn>(p,agent,r,ep,mp);
        if(ep.done()) break;
        if(sg_shop[ep.pos]) sg_market<learn>(p,agent,r,ep,mp);
        if(ep.done()) break;
        if(ep.settlement()) {
            if(!i) sg_withdraw<learn>(p,agent,r,ep);
            if(!ep.done()) sg_garrison<learn>(p,agent,r,ep);
        }
#ifdef CUDA_PROFILE
        // Only combine adjacent decisions. Preserve all intervening native
        // spell windows and forced interruptions.
        agent.step->merge_travel=!(ep.learned&(BOOK_BUFF|BOOK_HEALTH|BOOK_WARD|BOOK_MOVES|BOOK_HEAL));
#endif // CUDA_PROFILE
        if(!ep.done()) manage<learn>(p,agent,r,ep,mp);
        if(ep.done()) break;
        sg_look(ep,i);
        if(ep.learned) {
            if(p.wounded() || (ep.learned&(BOOK_BUFF|BOOK_HEALTH|BOOK_WARD)))
                magic_window<learn>(p,agent,r,ep,HEAL_MAGIC,-1,mp);
            if(!ep.done() && mp<p.moves() && (ep.learned&BOOK_MOVES))
                magic_window<learn>(p,agent,r,ep,MOVE_MAGIC,-1,mp);
        }
        if(ep.done()) break;
        sg_objective_progress(ep);
        sg_travel<learn>(ep,p,agent,r);
        if(mp<=0) ep.rest_mask|=bit(i);
        if(ep.queue && !ep.done()) sg_process_queue<learn>(ep,agent,r);
    }
    sg_select(ep,0);
    if(!ep.done()) {
#ifdef SALT_EXPLORATION
#ifdef SALT_CLEARING
        if(learn && agent.size && ep.day()-ep.salt_last_win>=7 && !ep.heroes[0].quest && !ep.stage)
            agent.reward(-16);
#else // SALT_CLEARING
        if(ep.m[M_explored]>known || ep.victories>wins) ep.salt_active=ep.day();
        if(learn && agent.size && ep.day()-ep.salt_active>=5) agent.reward(-16);
#endif // SALT_CLEARING
#endif // SALT_EXPLORATION
        ep.note(86,ep.day());
        sg_opponents<learn>(ep,agent,r);
    }
}
SG_FN void sg_finish(Episode &ep) {
    sg_select(ep,0);
    Party &p=ep.heroes[0];
    if(!ep.terminal) {
        if(ep.capped()) {ep.m[M_decision_limit]=1;ep.terminal=6;}
        else {ep.m[M_day_limit]=1;ep.terminal=5;}
    }
    ep.m[M_hero_levels]=p.level();ep.m[M_alive_leader]=p.alive();
    ep.m[M_final_gold]=p.gold;
    ep.m[M_skill_pending]=max(0,p.level()-p.skill_level());
    ep.m[M_skill_end]=p.skills;
    ep.m[M_flags]=__popc(ep.fired);
    ep.m[M_objective_distance]=ep.nearest;
#ifdef TRADE_TRAIN
    for(int j=0;j<6;j++) {
        ep.m[M_army_1+j]=(ep.defeated[0]>>(j+1))&1u;
        ep.m[M_cleared_1+j]=ep.victories>j;
        ep.m[M_direct_1+j]=ep.m[M_duke_direct]>j;
    }
    int hired=0;
    for(int j=0;j<8;j++) {
        ep.m[M_mercenary_1+j]=ep.sold[12+j];
        hired+=ep.sold[12+j];
    }
    for(int j=0;j<12;j++) ep.m[M_goods_1+j]=ep.sold[j];
    ep.m[M_mercenary_parties]=hired>0;
    ep.m[M_mercenary_pairs]=hired>=2;
    ep.m[M_mercenary_trios]=hired>=3;
    ep.m[M_shopping_parties]=ep.m[M_buy_equipment]>0;
    ep.m[M_training_parties]=ep.m[M_lessons]>0;
#endif // TRADE_TRAIN
#ifdef CHARMED_CHILD
    ep.m[M_held_one]=ep.m[M_quest_city_peak]>=1;
    ep.m[M_held_two]=ep.m[M_quest_city_peak]>=2;
    for(int j=0;j<3;j++) ep.m[M_kalen+j]=int((ep.got_fort&bit(sg_opening[j]))!=0);
    ep.m[M_guard_max_level]=p.level()==SG_HERO;
#endif // CHARMED_CHILD
#ifdef SIMPLER_CAPITAL
    ep.m[M_assault_ready]=ep.assault_ready();
    for(int j=0;j<4;j++) ep.m[M_approach_18+j]=int(ep.achieved[6+j]!=0);
    ep.m[M_incubus_parties]=ep.m[M_incubus_peak]>=1;
    ep.m[M_incubus_pairs]=ep.m[M_incubus_peak]>=2;
    ep.m[M_leadership_parties]=ep.m[M_duke_leadership_gains]>0;
#endif // SIMPLER_CAPITAL
#ifdef TOWN_FINISH
    for(int j=0;j<5;j++) ep.m[M_finish_26+j]=int(ep.achieved[15+j]!=0);
#endif // TOWN_FINISH
    ep.survivors=__popc(p.live());
    for(int j=0;j<6;j++) ep.hp_left+=p.life(j);
    for(int j=0;j<5;j++) ep.m[M_mana_infernal+j]=ep.mana[j];
    ep.record(p,17,ep.terminal,ep.day());
}
template<bool learn>
SG_FN void sg_play(Episode &ep,Agent &agent,Random &r,u64 *trace=nullptr) {
#ifdef CUDA_PROFILE
    auto &profile=*agent.step;
    profile.world=&ep;profile.party=&ep.heroes[0];profile.mp=&ep.mp[0];
    if(profile.resume()) profile.restore(ep,r);
    else {
#endif // CUDA_PROFILE
    ep.trace=trace;
    sg_start_game(ep);
    // Let the new policy resolve promotions from the previous victory
    // before scripts, commander selection or movement on day one.
    sg_opening_skills<learn>(ep,agent,r);
#ifdef CUDA_PROFILE
    }
#endif // CUDA_PROFILE
    #pragma unroll 1
#ifdef CUDA_PROFILE
    for(int d=ep.nights;d<DAYS && !ep.done();d++) {
#else // CUDA_PROFILE
    for(int d=0;d<DAYS && !ep.done();d++) {
#endif // CUDA_PROFILE
        ep.nights=d;
        sg_day<learn>(ep,agent,r);
    }
    sg_finish(ep);
#ifdef CUDA_PROFILE
    profile.finish(ep,ep.heroes[0]);
#endif // CUDA_PROFILE
}
D void collect(u64 *out,const Episode &ep) {
    collect_common(out,ep);
    #pragma unroll 1
    for(int i=0;i<COUNTER_N;i++) sum(out+12+i,ep.m[i]);
}
constexpr int SG_RESULT=43;
D int sg_inventory(const Party &p) {
    int total=p.valuables;
    for(int q=0;q<24;q++) total+=p.count(q);
    for(int w=0;w<2;w++)
        for(u64 q=p.kit.acquired[w];q;q&=q-1) total+=sg_permanent[64*w+__ffsll(q)-1];
#ifdef BATTLE_TOOLS
    for(int j=0;j<N_TOOLS;j++) total+=int(p.kit.left(j)!=0);
#endif
    return total;
}
// Preserve the exact pre-update weights of the first training win. This is
// an audit copy only. Neither training nor model selection reads it back.
__device__ u32 sg_first_success=0xffffffffu;
EXPORT void saga_archive(const float *weights,float *saved,u32 *index,u32 start,u32 batch,u32 count) {
    u32 win=sg_first_success;
    if(win<start || win>=start+batch) return;
    u32 j=blockDim.x*blockIdx.x+threadIdx.x;
    if(!j) *index=win+1;
    if(j<count) saved[j]=weights[j];
}
SG_FN void sg_outcome(int *x,const Episode &ep) {
    x[0]=ep.clear;x[1]=ep.terminal;x[2]=ep.day();x[3]=ep.moves+ep.tactics;
    x[4]=ep.victories;x[5]=ep.m[M_duke_kills];x[6]=ep.m[M_beth_kills];
    x[7]=ep.heroes[0].level();x[8]=ep.heroes[0].skills;x[9]=ep.m[M_quest_seen];
    x[10]=ep.m[M_key_found];x[11]=ep.m[M_opened_pass];x[12]=ep.m[M_quest_city_peak];
    x[13]=ep.m[M_objective_distance];x[14]=ep.m[M_explored];x[15]=ep.m[M_spell_casts];
    x[16]=ep.m[M_frozen];x[17]=ep.m[M_ai_battles];x[18]=ep.m[M_first_join];x[19]=ep.fired;
    x[20]=ep.m[M_side_losses];x[21]=ep.m[M_baroness];x[22]=ep.m[M_rods];x[23]=ep.heroes[0].gold;
    x[24]=ep.m[M_illegal];x[25]=ep.m[M_inert_overflow];x[26]=ep.m[M_duke_transfers];x[27]=ep.m[M_guard_wins];
    x[28]=ep.m[M_switch_actions];x[29]=ep.m[M_city_captures];x[30]=ep.m[M_completed_bonus];x[31]=sg_inventory(ep.heroes[0]);x[32]=ep.heroes[0].alive();
    x[33]=ep.m[M_boss_fights];x[34]=ep.m[M_boss_peak];x[35]=ep.m[M_boss_kill];
    x[36]=ep.heroes[0].exp(ep.heroes[0].leader);
    x[37]=ep.m[M_duke_direct];x[38]=ep.m[M_duke_xp_gained];
    x[39]=ep.m[M_duke_training_xp];x[40]=ep.m[M_duke_level_gains];
    x[41]=ep.m[M_duke_leadership_gains];x[42]=ep.written;
}
EXPORT void saga_eval(const Dist *dist,const int *greedy,int *out,u64 *trace,u32 start,u32 seed,int evaluation) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    Random r(id+start,seed);
    Agent agent{dist,greedy,evaluation,nullptr,0};
    Episode ep;
    sg_play<false>(ep,agent,r,trace);
    sg_outcome(out+id*SG_RESULT,ep);
}
