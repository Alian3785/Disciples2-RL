EXPORT void sample(const Dist *dist,const int *greedy,u64 *out,u32 start,u32 seed,int evaluation) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    Random r(id+start,seed);
    Agent agent{dist,greedy,evaluation,nullptr,0};
    Episode ep=play<false>(agent,r);
    collect(out,ep);
}

D void sumf(float *out,float value) {
    #pragma unroll
    for(int d=16;d;d>>=1) value+=__shfl_down_sync(0xffffffffu,value,d);
    if(!(threadIdx.x&31)) atomicAdd(out,value);
}

// Full on-policy episodes. No neural-network calls are skipped based on
// rewards or prior success. The only reused inference is for identical inputs.
EXPORT void roll(const Dist *dist,const float *values,u32 *path,Batch *stats,Moments *moments,
                 u64 *out,u32 start,u32 seed,float gamma,float gae_lambda) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    Random r(id+start,seed);
    constexpr int stride=32;
#ifdef WORLD_MAGIC
    u32 *row=path+(id/stride)*stride*(2*TRAJECTORY)+id%stride;
#else
    u32 *row=path+(id/stride)*stride*(TRAJECTORY)+id%stride;
#endif
    Agent agent{dist,nullptr,0,row,stride};
    Episode ep=play<true>(agent,r);
    float vnext=0,adv=0,squares=0;
#ifdef ASSAULT_VIEW
    float campaign_return=0,short_gae=0;
#endif // ASSAULT_VIEW
#ifdef DEPTH_VIEW
    float discounted=0,gae=0;
#endif // DEPTH_VIEW
    u32 tok=agent.last;
    for (int j=agent.size-1;j>=0;--j) {
#ifdef DENSE_RECORDS
        int idx=tok&((1u<<REWARD_SHIFT)-1),s=unsigned(idx)/9,a=idx-9*s;
#else
        int s=tok&STATE_MASK,a=(tok>>STATE_BITS)&15;
        int idx=s*9+a;
#endif
        float reward=float(int(tok)>>REWARD_SHIFT)*(1.f/256.f);
#ifdef QUEST_VIEW
        // Once per episode. Keep these large outcome rewards outside
        // the compact signed twelve-bit immediate reward field.
        if(j==agent.size-1) {
            reward+=8.f*ep.m[M_mizrael_episodes]+64.f*ep.clear
                   +32.f*ep.m[M_mizrael_peak_damage]/unit_hp[U_MIZRAEL];
#ifdef ASSAULT_VIEW
            // Pay for actual progress against the boss once per campaign.
            // No target party, character, building or route is specified.
            reward+=236.f*ep.clear+188.f*ep.m[M_mizrael_peak_damage]/unit_hp[U_MIZRAEL];
#endif // ASSAULT_VIEW
#ifdef STRATEGY_VIEW
            reward+=1.25f*min(6,ep.m[M_guardian_skips]);
#ifdef SURVIVAL_VIEW
            reward+=2.f*ep.saved_by_dose;
#ifdef READY_VIEW
#ifdef SUSTAIN_VIEW
            // Only the first arrival earns preparation credit. Cap support
            // credit by damage actually done, so an endless defence cannot pay.
            int damage=ep.m[M_mizrael_peak_damage];
#ifdef RECOVERY_VIEW
            reward+=.65f*min(110,ep.healer_progress);
#ifdef HEALER_PAIR_VIEW
            // A single high-water mark prevents farming the same pair.
            // Weight it by campaign progress so early losses remain costly.
            int field_wins=ep.victories-ep.m[M_mizrael_wins];
            float campaign=fminf(1.f,float(field_wins)/max(1,int(MIZRAEL_MIN_WINS)));
            reward+=ppo_pair_weight[0]*(.4f+.6f*campaign)*ep.m[M_pair_development]
                   +ppo_pair_arrival[0]*ep.m[M_first_safe_pair]
                   +ppo_pair_damage[0]*damage/unit_hp[U_MIZRAEL]
                   +ppo_pair_victory[0]*ep.clear;
#ifdef HEALER_SUPPLY_VIEW
#ifdef HEALER_GROWTH_VIEW
#ifdef HEALER_PACE_VIEW
            // Increasing marginal credit up to the gate. The time component
            // rewards actual wins while there is still time to reach it.
            int completed=min(field_wins,int(MIZRAEL_MIN_WINS));
            reward+=ppo_field_weight[0]*float(completed*completed)/max(1,int(MIZRAEL_MIN_WINS))
                   +ppo_tempo_weight[0]*ep.m[M_field_headroom]*(1.f/60.f);
#endif // HEALER_PACE_VIEW
            // Additional field battles remain voluntary once the gate opens.
            reward+=ppo_level_weight[0]*ep.m[M_field_healer_growth]
                   +ppo_late_win_weight[0]*min(8,max(0,field_wins-int(MIZRAEL_MIN_WINS)))
                   +ppo_recovery_weight[0]*(65.f*ep.m[M_field_pair_ready]+
                          20.f*min(2,ep.m[M_first_healer_damage_buff])+60.f*ep.m[M_first_regenerating])
                   +ppo_lesson_weight[0]*min(4200,ep.m[M_lesson_healer_xp])*.001f;
#endif // HEALER_GROWTH_VIEW
            // Finite shop stock, actual combat XP and successful first-contact
            // protection. No reward for repeatedly using a temporary effect.
            reward+=ppo_supply_weight[0]*(ep.m[M_buy_invulnerability]+ep.m[M_buy_iron_skin])
                   +ppo_protection_weight[0]*(ep.m[M_mizrael_first_armor]+ep.m[M_first_warded_healers])
                   +ppo_experience_weight[0]*min(30000,ep.m[M_xp])
                   -ppo_training_cost[0]*.001f*max(0,ep.m[M_training_cost]-12000)
                   +ppo_survival_weight[0]*(25.f*min(2,ep.m[M_first_healer_ready])
                                            +.35f*min(128,ep.m[M_first_safe_heal_power]));
#endif // HEALER_SUPPLY_VIEW
#endif // HEALER_PAIR_VIEW
#endif // RECOVERY_VIEW
#ifdef BALANCED_VIEW
            // One per episode, based on the number of different victories.
            // Smooth credit for clearing the gate, including failed attempts.
            reward+=1.75f*min(MIZRAEL_MIN_WINS,ep.victories)
                   +12.f*int(ep.victories>=MIZRAEL_MIN_WINS)
                   -.8f*min(25,ep.m[M_escaped])-.3f*min(25,ep.m[M_swaps]);
#endif // BALANCED_VIEW
#ifdef EXPERIENCE_VIEW
            // Stalling in camp can buy levels but cannot complete the
            // scenario. Tie preparation credit to victories in the field.
            int wins=ep.victories-ep.m[M_mizrael_wins];
            float progress=fminf(1.f,float(wins)/max(1,int(MIZRAEL_MIN_WINS)));
#ifdef FORMATION_VIEW
#ifdef ATTRITION_VIEW
            reward+=ppo_growth_weight[0]*(.4f+.6f*progress)*ep.m[M_field_growth]
                   -ppo_early_armor_cost[0]*ep.m[M_early_armor]
                   +ppo_endurance_weight[0]*min(9,ep.m[M_first_dot_turns])
                   +ppo_damage_weight[0]*damage/unit_hp[U_MIZRAEL]
                   +ppo_victory_weight[0]*ep.clear;
#ifdef ATTRITION_XP_VIEW
            reward+=ppo_personal_xp_weight[0]*min(21000,ep.m[M_personal_xp])
                   +ppo_camp_weight[0]*min(5000,ep.m[M_student_lessons])
                   +ppo_tempo_weight[0]*ep.m[M_field_time]/float(DAYS)
                   +ppo_late_win_weight[0]*min(25,max(0,wins-30))
                   +ppo_double_armor_weight[0]*int(ep.m[M_first_dot_both]>0);
#ifdef FOCUSED_XP_VIEW
            reward+=ppo_company_weight[0]*ep.m[M_company_credit]*.01f
                   +ppo_reserve_armor_weight[0]*ep.m[M_armor_reserve]*.025f;
#ifdef ENLISTMENT_VIEW
            reward-=ppo_early_hire_cost[0]*ep.m[M_reinforcement_gap]/30.f;
#endif // ENLISTMENT_VIEW
#endif // FOCUSED_XP_VIEW
#endif // ATTRITION_XP_VIEW
#endif // ATTRITION_VIEW
#ifdef SECTOR_VIEW
            // Both are actual resources expended or acquired in the episode.
            reward+=ppo_supply_weight[0]*(ep.m[M_buy_invulnerability]+ep.m[M_buy_iron_skin])-
                    ppo_training_cost[0]*max(0,ep.m[M_training_cost]-6000)*.001f;
#endif // SECTOR_VIEW
            reward+=ppo_reserve_weight[0]*ep.backup+
                    ppo_experience_weight[0]*min(30000,ep.m[M_xp])-
                    ppo_departure_cost[0]*max(0,(wins?ep.departure:ep.nights)-100)+
                    ppo_protection_weight[0]*ep.m[M_mizrael_first_armor]+
                    ppo_survival_weight[0]*(.45f*min(128,ep.m[M_first_safe_heal_power])+
                                             15.f*min(2,ep.m[M_first_safe_healers]))+
                    ppo_dot_weight[0]*min(120,ep.m[M_first_dot_power])+
                    ppo_development_weight[0]*(.125f+.375f*progress)*ep.best_development+
                    2.f*min(45,wins)+64.f*ep.clear+
#else // FORMATION_VIEW
#ifdef FIELD_XP_VIEW
            reward+=2.5f*ep.backup+.0075f*min(30000,ep.m[M_xp])-
                    .6f*max(0,(wins?ep.departure:ep.nights)-100);
#endif // FIELD_XP_VIEW
            reward+=(.125f+.375f*progress)*ep.best_development+
                    2.f*min(45,wins)+.0025f*min(30000,ep.m[M_xp])+
                    64.f*ep.clear+
#endif // FORMATION_VIEW
#else // EXPERIENCE_VIEW
            reward+=.5f*ep.best_development+64.f*ep.clear+
#endif // EXPERIENCE_VIEW
                    48.f*damage/unit_hp[U_MIZRAEL]+4.f*ep.m[M_first_safe_units]+
                    3.f*ep.m[M_mizrael_first_armor]+6.f*max(0,ep.m[M_mizrael_first_armor]-3)+
                    .035f*min(700,ep.m[M_first_damage_power])+.15f*min(75,ep.m[M_first_armor_base]);
            if(faction()==F_CLANS)
                reward+=.6f*min(100,ep.m[M_first_dot_power])+
                       .03f*min(ep.m[M_guardian_dot],damage);
            else
                reward+=.18f*min(160,ep.m[M_first_heal_power])+
                        .32f*min(160,ep.m[M_first_safe_heal_power])+
                        25.f*ep.m[M_first_regenerating]+
                        .01f*min(ep.m[M_guardian_restored],2*damage);
#else // SUSTAIN_VIEW
            // Base levels refer to a change in unit type, excluding ordinary
            // rank-ups. Count living units on first contact only.
            reward+=6.f*ep.m[M_first_base_four]+8.f*ep.m[M_first_base_five]
                   +3.f*ep.m[M_first_accuracy]+2.f*ep.m[M_mizrael_first_armor];
#ifdef DEPTH_VIEW
            // Partial XP closes the gap between a rank IV unit and a rank V
            // unit, but only a real promotion earns the whole reward.
#ifdef TIERS_VIEW
            reward+=6.f*ep.m[M_first_base_four]+32.f*ep.m[M_first_base_five]
                  +(8.f*ep.progress_four+12.f*ep.progress_five)*(1.f/256.f)
                  +6.f*max(0,ep.m[M_mizrael_first_armor]-3);
#else // TIERS_VIEW
            reward+=8.f*ep.m[M_first_base_four]+12.f*ep.m[M_first_base_five]
                  +(12.f*ep.progress_four+18.f*ep.progress_five)*(1.f/256.f);
#endif // TIERS_VIEW
#endif // DEPTH_VIEW
#endif // SUSTAIN_VIEW
#endif // READY_VIEW
#endif // SURVIVAL_VIEW
#endif // STRATEGY_VIEW
        }
#endif // QUEST_VIEW
#ifdef SCALE_REWARDS
        // Keep the critic in a small range without changing the relative
        // value of a kill, a purchase or the final outcome.
        reward*=return_scale[0];
#endif // SCALE_REWARDS
        if(j) tok=row[(j-1)*stride];
        float v=values[s];
#ifdef DEPTH_VIEW
        // A single irreversible technology decision can occur thousands
        // of steps before its consequences. Use lambda=1 for its own PPO
        // target, without changing GAE for any intervening decisions.
        discounted=reward+gamma*discounted;
        gae=reward+gamma*vnext-v+gamma*gae_lambda*gae;
#ifdef MIXED_VIEW
        bool strategic=(s>=HIRE_ID && s<HIRE_ID+64*12) || (s>=BRANCH_ID && s<BRANCH_ID+10);
#ifdef ENLISTMENT_VIEW
        // Opening the hiring screen is also a long-horizon decision.
        strategic|=s>=FIELD_ID+256*6 && s<FIELD_ID+256*11;
#endif // ENLISTMENT_VIEW
        adv=strategic?discounted-v:gae;
#else // MIXED_VIEW
        adv=(s>=BRANCH_ID && s<BRANCH_ID+10)?discounted-v:gae;
#endif // MIXED_VIEW
#else // DEPTH_VIEW
#ifdef ASSAULT_VIEW
        // Use the full discounted on-policy return for rare hire and
        // building decisions. Other decisions keep the usual GAE trace.
        campaign_return=reward+gamma*campaign_return;
        short_gae=reward+gamma*vnext-v+gamma*gae_lambda*short_gae;
        bool strategic=(s>=HIRE_ID && s<HIRE_ID+64*12) || (s>=BRANCH_ID && s<BRANCH_ID+18);
        adv=strategic?campaign_return-v:short_gae;
#else // ASSAULT_VIEW
        adv=reward+gamma*vnext-v+gamma*gae_lambda*adv;
#endif // ASSAULT_VIEW
#endif // DEPTH_VIEW
        vnext=v;
        squares+=adv*adv;
        Batch *b=stats+idx;
#ifdef WORLD_MAGIC
        if(s>=CAST_ROOT) {
            // Count the conditional distribution only when it was used.
            // negative holds the *unclipped* GAE sum for the root critic.
            int leaf=a?int(row[(TRAJECTORY+ --agent.factors)*stride]):-1;
            if(leaf>=0) atomicAdd(&stats[leaf].count,1u);
            unsigned cursor=atomicAdd(&moments->joints,1u);
            joint_data(moments)[cursor]={idx,leaf,adv};
            atomicAdd(&b->negative,adv);
        } else
#endif
        atomicAdd(adv>0.f ? &b->positive : &b->negative,adv);
        atomicAdd(&b->count,1u);
    }
    unsigned steps=agent.size;
    #pragma unroll
    for(int d=16;d;d>>=1) steps+=__shfl_down_sync(0xffffffffu,steps,d);
    if(!(threadIdx.x&31)) atomicAdd(&moments->steps,steps);
    sumf(&moments->squares,squares);
    collect(out,ep);
}
