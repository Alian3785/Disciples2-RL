// S100 and S103 share the decision scheduler and tactical turn ordering.
template<bool learn>
D Episode play(Agent &agent,Random &r
#ifdef RECORD_MARCH
    ,u64 *trace=nullptr
#endif
) {
    Party p;
    Episode ep;
#ifdef RECORD_MARCH
    ep.trace=trace;
#endif
#ifdef CUDA_PROFILE
    int mp,contact=-1;
    bool morning=true;
    auto &profile=*agent.step;
    profile.world=&ep;profile.party=&p;profile.mp=&mp;
    if(profile.resume()) profile.restore(ep,r,&p,&mp,&contact,&morning);
    else {
#endif // CUDA_PROFILE
    salt_begin(p,ep);
#ifdef BROKEN_SEAL
    seal_deploy<learn>(p,agent,r,ep);
#endif
#ifdef CUDA_PROFILE
    mp=p.moves();
    }
#else // CUDA_PROFILE
    int mp=p.moves(),contact=-1;
    bool morning=true;
#endif // CUDA_PROFILE
    #pragma unroll 1
    while(true) {
        int g=-1,summon=0;
        bool forced=false;
        #pragma unroll 1
        while(!ep.clear && !ep.lost && !ep.capped() && ep.nights<DAYS) {
#ifdef CUDA_PROFILE
            profile.checkpoint(ep,r,p,mp,contact,morning);
#endif // CUDA_PROFILE
            if(ep.pending || ep.pending_fort) {
                g=salt_next_defense(p,ep);
#ifdef BROKEN_SEAL
                if(ep.lost) {g=-1;break;}
                if(g<0) continue;
#endif
                forced=true;
                break;
            }
            if(contact>=0) {
                g=contact;
                if(ep.learned) {
                    // Negative is a map kill, never a unit ID. The next
                    // pass may go directly to a queued defense after REST.
                    int cast=magic_window<learn>(p,agent,r,ep,CONTACT_MAGIC,g,mp);
                    if(cast<0) {
                        salt_victory(g,p,ep,mp,true);
                        if(learn) agent.reward(112);
                        ep.clear=salt_goal(p,ep);
                        g=contact=-1;
                        continue;
                    }
                    summon=cast;
                }
                if(!summon) contact=-1;
                if(ep.capped() && !summon) g=-1;
                break;
            }
#ifdef BROKEN_SEAL
            if(!mp || ep.dispatch) {
#else
            if(!mp) {
#endif
#ifdef BROKEN_SEAL
                salt_night(p,ep,mp,r);
#else
                salt_night(p,ep,mp);
#endif
                morning=true;
                continue;
            }
            if(p.skill_level()<p.level()) choose_skills<learn>(p,agent,r,ep,mp);
            if(ep.capped()) break;
            if(morning) {
#ifdef BROKEN_SEAL
                seal_baroness_offer<learn>(p,agent,r,ep);
                if(ep.capped()) break;
#endif
                construct<learn>(p,agent,r,ep);
                if(ep.capped()) break;
                research<learn>(p,agent,r,ep);
                if(ep.capped()) break;
            }
            if(salt_shop[ep.pos]) salt_trade<learn>(p,agent,r,ep,mp);
#ifdef BROKEN_SEAL
            if(!ep.capped() && ep.owned(ep.city())) seal_town_services<learn>(p,agent,r,ep);
#endif
            if(ep.capped()) break;
#ifdef CUDA_PROFILE
            profile.merge_travel=!morning && ep.pos!=HOME;
#endif // CUDA_PROFILE
            manage<learn>(p,agent,r,ep,mp);
            if(ep.capped()) break;
            if(morning || ep.pos==HOME) salt_services<learn>(p,agent,r,ep);
#ifdef BROKEN_SEAL
            if(ep.eyes!=p.alive()) ep.refresh_sight(p);
#endif
            bool plan=morning && (ep.learned&(BOOK_DAMAGE|BOOK_SUMMON));
            morning=false;
            if(ep.capped()) break;
            if(salt_goal(p,ep)) {ep.clear=1;break;}
            if(plan) {
                int target=salt_target(ARMY,p,ep);
                int enemy=target<0?-1:salt_contact(ep,target);
#ifdef BROKEN_SEAL
                if(enemy>=0 && !ep.visible(enemy)) {
                    ++ep.m[M_plan_errors];
                    enemy=-1;
                }
#endif
                if(enemy>=0) {
                    int cast=magic_window<learn>(p,agent,r,ep,PLAN_MAGIC,enemy,mp);
                    if(cast>0) {g=enemy;summon=cast;break;}
                    if(cast<0) {
                        salt_victory(enemy,p,ep,mp,true);
                        if(learn) agent.reward(112);
#ifdef BROKEN_SEAL
                        if(ep.clear) break;
#endif
                    }
                    if(ep.capped()) break;
                }
            }
            contact=salt_route<learn>(p,agent,r,ep,mp);
        }
#ifdef CUDA_PROFILE
        // A lane may have yielded a decision in any nested menu.
        if(g<0) break;
#else // CUDA_PROFILE
        if(!__any_sync(0xffffffffu,g>=0)) break;
#endif // CUDA_PROFILE
        if(g>=0) {
            salt_battle<learn>(g,summon,forced,p,agent,r,ep,mp);
            if(!ep.remaining.has(contact)) contact=-1;
        }
#ifndef CUDA_PROFILE
        __syncwarp();
#endif // CUDA_PROFILE
    }
    if(learn && !ep.clear && !ep.lost) agent.reward(-512);
    salt_finish(p,ep);
#ifdef CUDA_PROFILE
    profile.finish(ep,p);
#endif // CUDA_PROFILE
    return ep;
}

D void collect(u64 *out,const Episode &ep) {
    collect_common(out,ep);
    #pragma unroll 1
    for(int i=0;i<COUNTER_N;i++) sum(out+12+i,ep.m[i]);
}
