// Isolated, host-invoked fixtures. Each thread owns a fresh game. The two
// assault cases advance a test party without changing the map's defenders.
SG_FN int st_approach(Episode &ep,int tile) {
    for(int q=ep.walk(tile);q;q&=q-1) {
        int from=tile+delta[first(q)];
        if(ep.field(from)<0 && !sg_fort[from]) {
            ep.place(SG_DUKE,from);
            sg_look(ep,0);
            return from;
        }
    }
    return -1;
}

SG_FN int st_assault(Episode &ep,Agent &agent,Random &r,int tile,int foe) {
    Party &p=ep.heroes[0];
    int from=st_approach(ep,tile);
    if(from<0 || ep.ahead(tile,1)!=foe || !ep.visible(foe)) return 1;
    ep.mp[0]=p.moves();
    int fights=ep.m[M_battle_count];
    if(sg_step<false>(ep,p,agent,r,tile) || ep.m[M_battle_count]!=fights+1) return 2;
    if(ep.exists(foe) || ep.lost || ep.pos!=from || ep.m[M_illegal]) return 3;
    return 0;
}

SG_FN int st_probe(Episode &ep,int test,Agent &agent,Random &r,const int *spec) {
    Party &p=ep.heroes[0];
    int port=spec[0],town=spec[1],edwin=spec[2],goal=spec[3];
#ifdef SIMPLER_CAPITAL
    // Positive fixtures for fog, victory and combat start after the gate.
    if(test==1 || test==3 || test==6) ep.m[M_duke_direct]=SG_PERSONAL_WINS;
#endif // SIMPLER_CAPITAL
    if(test==0) {
        if(ep.pos!=HOME || p.level()!=1 || p.gold!=400 || ep.mana[MAIN_POOL]!=200 ||
           ep.ai_gold[2]!=400 || ep.ai_mana[2]!=200 || p.leader!=spec[4] || p.load!=3) return 1;
        if(!p.alive() || p.count(0)!=3 || p.count(1)!=3 || p.count(3)!=3 || p.count(2)) return 2;
        if(ep.owner(SG_HOME)!=1 || ep.owner(1)!=2 || ep.defense(MIZRAEL)!=50 ||
           ep.field(EMPIRE_GATE)!=edwin || sg_total_health(ep.health(MIZRAEL))!=900 ||
           sg_total_health(ep.health(DRAGONS))!=(goal==DRAGONS?700:600)) return 3;
        if(!ep.exists(SG_FIELDS+SG_HOME) || ep.owner(port) || ep.owner(town) ||
           !ep.exists(SG_FIELDS+port) || !ep.exists(SG_FIELDS+town)) return 4;
    }
    if(test==1) {
        if(sg_quest(ep)>=0 || ep.m[M_quest_seen]) return 10;
        int tile=goal<0?sg_fgate[port]:ep.at[goal];
        if(st_approach(ep,tile)<0 || sg_quest(ep)!=tile) return 11;
        int targets[9],foes[8],directions=0;
        int row=sg_menu(ep,p,targets,foes,&directions);
        if(!(legal[row]&2) || targets[1]!=tile || !ep.m[M_quest_seen]) return 12;
        ep.place(SG_DUKE,HOME);
#ifdef SIMPLER_CAPITAL
        if(!ep.scouted(tile) || ep.sees(tile) || sg_quest(ep)!=tile) return 13;
#else // SIMPLER_CAPITAL
        if(!ep.scouted(tile) || ep.sees(tile) || sg_quest(ep)!=(goal<0?tile:-1)) return 13;
#endif // SIMPLER_CAPITAL
    }
    if(test==2) {
        // The trigger must read the current owners, not the capture history.
        sg_capture(ep,SG_CAPS,1,SG_DUKE);
        sg_capture(ep,port,1,SG_DUKE);
        if(ep.done()) return 20;
        sg_capture(ep,port,2,edwin);
        sg_capture(ep,town,1,SG_DUKE);
        if(ep.done() || ep.owner(port)!=2 || ep.owner(town)!=1) return 21;
        sg_capture(ep,port,1,SG_DUKE);
        if(ep.clear!=(goal<0) || ep.m[M_quest_city_peak]!=(goal<0?2:0) ||
           ep.m[M_saga_wins]!=ep.clear || ep.lost) return 22;
    }
    if(test==3) {
        // A non-target boss, or both bosses in the town mode, cannot win.
        int bosses[]={DRAGONS,MIZRAEL};
        for(int foe:bosses) if(foe!=goal) {
            sg_kill_foe(ep,p,foe,true);
            if(ep.done() || ep.m[M_boss_kill]) return 30;
        }
        if(goal>=0) {
            sg_kill_foe(ep,p,goal,true);
            if(!ep.clear || ep.terminal!=7 || ep.m[M_boss_kill]!=1 || ep.m[M_boss_peak]!=100) return 31;
        }
    }
    if(test==4) {
        sg_killed(ep,DRAGONS,edwin);
        if(ep.clear || ep.m[M_boss_kill] || ep.lost!=(goal==DRAGONS)) return 40;
        if(!ep.done()) sg_killed(ep,1,SG_DUKE);
        if(ep.clear) return 41;
    }
    if(test==5 || test==6 || test==13) {
        // Use the ordinary six-slot combat engine at full target HP. Keep
        // all native immunities, initiative, armor and formation positions.
        for(int j=0;j<6;j++) {
            int k=j==p.leader?spec[5]:j<3?spec[6]:spec[7];
            p.place(j,k,unit_hp[k],0,P_INVULNERABILITY);
        }
        p.load=5;
        if(test==13) {
            int total=0;
            for(int j=0;j<SALT_RUINS;j++) {
                int from=1;
                while(from<NCELLS && (ep.dist(SG_VAULT+j,from) || ep.field(from)>=0)) ++from;
                if(from==NCELLS) return 130;
                ep.place(SG_DUKE,from);
                sg_look(ep,0);
                ep.mp[0]=p.moves();
                if(!ep.visible(RUIN_FIRST+j) || sg_engage<false>(ep,agent,r,RUIN_FIRST+j)!=1) return 131+j;
                total+=sg_ruin_gold[j];
                if(ep.m[M_ruin_income]!=total || !(ep.closed&bit(j)) || ep.m[M_loot]!=j+1) return 136;
            }
            if(p.gold!=400+total || ep.done()) return 137;
        } else if(test==5) {
            for(int j=0;j<2;j++) {
                int f=j?town:port,tile=sg_fgate[f],guard=ep.field(tile);
                if(guard<0) return 50;
                int a=st_assault(ep,agent,r,tile,guard);
                if(a) return 50+a;
                if(ep.owner(f) || ep.done() || ep.ahead(tile,1)!=SG_FIELDS+f) return 54;
                a=st_assault(ep,agent,r,tile,SG_FIELDS+f);
                if(a) return 55+a;
                if(ep.owner(f)!=1 || ep.clear!=(j==1 && goal<0) || !(ep.got_fort&bit(f))) return 59;
            }
            if(ep.m[M_city_captures]!=2 || ep.m[M_boss_kill]) return 60;
        } else {
            int foe=goal<0?DRAGONS:goal;
            if(foe==MIZRAEL) ep.place(edwin,-1);
            int a=st_assault(ep,agent,r,ep.at[foe],foe);
            if(a) return 60+a;
            if(ep.clear!=(goal>=0) || ep.m[M_boss_fights]!=(goal>=0) ||
               ep.m[M_boss_kill]!=ep.clear || ep.m[M_boss_peak]!=100*ep.clear) return 64;
        }
    }
    if(test==7) {
        int own=0,foreign=0;
        for(int tile=0;tile<NCELLS;tile++) {
            own+=ep.land.owner(tile)==1;
            foreign+=ep.land.owner(tile)==2;
        }
        if(own!=140 || foreign!=745 || __popc(ep.land.our_mines())!=2) return 70;
        sg_income(ep);
        int expected[6]={};
        for(int j=0;j<SALT_MINES;j++) if(ep.land.owner(sg_mines[j])==1) expected[sg_resource[j]]+=MINE_INCOME;
        if(!expected[0] || !expected[1] || p.gold!=400+capital_income[0]+expected[0] ||
           ep.mana[0]!=200+capital_income[1]+expected[1] || ep.land.rods) return 71;
        int grown=0;
        for(int tile=0;tile<NCELLS;tile++) grown+=ep.land.owner(tile)==1;
        if(grown<=own) return 72;
        for(int f=0;f<SG_FORTS;f++) ep.side[SG_FIELDS+f]=0;
        for(int side=1;side<=2;side++) {
            int gold=0,mana=0;
            for(int j=0;j<SALT_MINES;j++) {
                ep.land.claim(sg_mines[j],side);
                if(sg_resource[j]) mana+=MINE_INCOME;else gold+=MINE_INCOME;
            }
            p.gold=ep.ai_gold[2]=ep.ai_mana[2]=0;
            for(int i=0;i<5;i++) ep.mana[i]=0;
            sg_income(ep);
            int net=0;
            for(int i=0;i<5;i++) net+=ep.mana[i]-capital_income[i+1];
            if(p.gold!=capital_income[0]+(side==1?gold:0) || net!=(side==1?mana:0) ||
               ep.ai_gold[2]!=(side==2?gold:0) || ep.ai_mana[2]!=(side==2?mana:0)) return 73;
        }
    }
    if(test==8) {
        // Buying everything takes multiple purses at the normal resource cap.
        for(int sh=0;sh<SG_SHOPS;sh++) {
            int tile=0;
            while(tile<NCELLS && sg_shop[tile]!=sh+1) ++tile;
            if(tile==NCELLS || !ep.walk(tile)) return 80;
            ep.place(SG_DUKE,tile);
            if(sg_kind[sh]==3) {
                for(int s=0;s<6;s++) if(s!=p.leader) p.place(s,0,0);
                p.load=0;
            }
            for(int pass=0;pass<4;pass++) {
                p.gold=MAX_RESOURCE;
                sg_market<false>(p,agent,r,ep,ep.mp[0]);
            }
            for(int j=sg_offsets[sh];j<sg_offsets[sh+1];j++)
                if(ep.sold[j]!=sg_product[3*j+1]) return 800+j;
        }
        if(ep.m[M_bought_spells]!=4 || ep.m[M_hires]!=2 || __popc(ep.learned)!=4 ||
           (ep.learned&YOLAN_MASK)!=YOLAN_MASK || p.count(0)!=23 || p.count(3)!=23) return 81;
    }
    if(test==9) {
        int prior=ep.at[edwin];
        sg_opponents<false>(ep,agent,r);
        if(!ep.m[M_ai_turns] || (ep.at[edwin]==prior && !ep.m[M_ai_battles]) ||
           ep.moves || ep.tactics || agent.size) return 90;
    }
    if(test==10) {
        p.gold=ep.ai_gold[2]=MAX_RESOURCE;
        sg_hire_bar(ep);
        if(sg_hire_planter(ep,2) || ep.ai_gold[2]!=MAX_RESOURCE) return 104;
        ep.place(edwin,-1);
        bool hired=sg_hire_planter(ep,2);
#ifdef NO_AGENT_PLANTERS
        if(ep.bar_hp || ep.m[M_baroness] || sg_bar_available(ep)) return 100;
#else // NO_AGENT_PLANTERS
        if(!ep.bar_hp || ep.m[M_baroness]!=1) return 101;
#endif // NO_AGENT_PLANTERS
#ifdef NO_AI_PLANTERS
        if(hired || ep.m[M_ai_rod_hires] || ep.exists(sg_rod_hire[2])) return 102;
#else // NO_AI_PLANTERS
        if(!hired || ep.m[M_ai_rod_hires]!=1 || !sg_planter_alive(ep,sg_rod_hire[2])) return 103;
#endif // NO_AI_PLANTERS
    }
    if(test==11) {
        sg_capture(ep,SG_HOME,2,edwin);
        if(!ep.lost || ep.terminal!=3 || !ep.m[M_capital_fell] || ep.clear) return 110;
    }
    if(test==12) {
        sg_killed(ep,SG_DUKE,edwin);
        if(!ep.lost || ep.terminal!=1 || !ep.m[M_duke_lost] || ep.clear) return 120;
    }
    if(test==14) {
        for(int j=0;j<N_BAGS;j++) {
            ep.place(SG_DUKE,sg_chest[j]);
            sg_collect(p,ep,ep.mp[0]);
            sg_collect(p,ep,ep.mp[0]);
        }
        if(ep.m[M_loot]!=N_BAGS || __popc(ep.picked[0])!=N_BAGS) return 140;
    }
    if(test==15) {
        int tile=-1,j=-1;
        for(int t=0;t<NCELLS;t++) {
            if(!ep.walk(t) || ep.field(t)>=0 || sg_fort[t] || rod_base[t]<0) continue;
            int k=__ffs(sg_touch[t])-1;
            if(k>=0 && !ep.land.mine(k) && !ep.dist(SG_MINE+k,t)) {tile=t;j=k;break;}
        }
        if(j<0) return 150;
        ep.discover(tile,5);
#ifdef NO_AGENT_PLANTERS
#else // NO_AGENT_PLANTERS
        p.gold=BARONESS_COST+ROD_COST;
        sg_hire_bar(ep);
        ep.bar_at=tile;ep.bar_mp=1;
        sg_bar_march(ep);
        if(ep.land.rod_side[j]!=1 || ep.land.mine(j)!=1 || p.gold || ep.m[M_rods]!=1) return 151;
        ep.bar_at=HOME;
#endif // NO_AGENT_PLANTERS
#ifdef NO_AI_PLANTERS
        if(ep.m[M_ai_rods]) return 152;
#else // NO_AI_PLANTERS
        ep.place(edwin,-1);
        ep.ai_gold[2]=sg_rod_price[2]+ROD_COST;
        if(!sg_hire_planter(ep,2)) return 153;
        int g=sg_rod_hire[2];
        ep.place(g,tile);ep.ai_mines[2]=bit(j);
        sg_march_ai<false>(ep,agent,r,g);
        if(ep.land.rod_side[j]!=2 || ep.land.mine(j)!=2 || ep.ai_gold[2] || ep.m[M_ai_rods]!=1) return 154;
        ep.place(g,-1);
#ifdef NO_AGENT_PLANTERS
        if(ep.m[M_ai_removed_rods]) return 155;
#else // NO_AGENT_PLANTERS
        if(ep.m[M_ai_removed_rods]!=1) return 156;
        p.gold=ROD_COST;ep.bar_at=tile;ep.bar_mp=1;
        sg_bar_march(ep);
        if(ep.m[M_removed_rods]!=1 || ep.land.rod_side[j]!=1 || ep.land.mine(j)!=1) return 157;
#endif // NO_AGENT_PLANTERS
#endif // NO_AI_PLANTERS
    }
    if(test==16) {
        // The dragon is the only member of formation 31 (compact lane 0).
        for(int day=1;day<=2;day++) {
            ep.set_health(DRAGONS,day==1?200:1);
            ep.nights=day;
            sg_restore(ep);
            int hp=sg_total_health(ep.health(DRAGONS));
            if(goal==DRAGONS ? hp!=700 : hp>=600) return 160+day;
        }
        ep.set_health(DRAGONS,0);
        sg_restore(ep);
        if(ep.health(DRAGONS)) return 163;
    }
#ifdef SIMPLER_CAPITAL
    if(test==17) {
        ep.moves=1;
        ep.m[M_duke_direct]=ep.m[M_duke_kills]=ep.victories=32;
        int from=st_approach(ep,EMPIRE_GATE);
        if(from<0 || !ep.visible(MIZRAEL) || !ep.hostile(edwin,1) || !sg_known_pass(ep,EMPIRE_GATE)) return 171;
        ep.place(edwin,-1);
        ep.mp[0]=p.moves();
        int targets[9],foes[8],directions=0;
        int row=sg_menu(ep,p,targets,foes,&directions);
        if(sg_quest(ep)>=0 || targets[1]>=0 || (legal[row]&2) || ep.hostile(MIZRAEL,1)) return 172;
        for(int j=0;j<8;j++) if(foes[j]==MIZRAEL) return 173;
        if(sg_known_pass(ep,EMPIRE_GATE) || (sg_direct(ep,p,ep.mp[0])&bit(sg_facing(from,EMPIRE_GATE)))) return 174;
        sg_objective_progress(ep);
        ep.learned=(1<<SPELL_COUNT)-1;
        if(sg_engage<false>(ep,agent,r,MIZRAEL,false,true) || sg_step<false>(ep,p,agent,r,EMPIRE_GATE) ||
           ep.pos!=from || ep.m[M_spell_casts] || ep.m[M_boss_fights] || ep.m[M_completed_bonus] ||
           ep.owner(1)!=2 || ep.m[M_assault_early] || ep.done()) return 175;
        int g=1;
        while(g<SG_FIELDS && (ep.side[g] || !ep.exists(g))) ++g;
        if(g==SG_FIELDS) return 176;
        sg_kill_foe(ep,p,g,true);
        if(ep.victories!=33 || ep.assault_ready() || sg_quest(ep)>=0 || ep.achieved[0]) return 177;
        do {++g;} while(g<SG_FIELDS && (ep.side[g] || !ep.exists(g)));
        if(g==SG_FIELDS) return 178;
        sg_kill_foe(ep,p,g,false);
        if(!ep.assault_ready() || ep.m[M_duke_direct]!=33 || !ep.hostile(MIZRAEL,1) ||
            sg_quest(ep)!=EMPIRE_GATE || !sg_known_pass(ep,EMPIRE_GATE) || ep.bonus[0]!=SG_READY_PAY) return 179;
        row=sg_menu(ep,p,targets,foes,&directions);
        if(!(legal[row]&2) || targets[1]!=EMPIRE_GATE) return 180;
        sg_objective_progress(ep);
        if(ep.m[M_completed_bonus]!=6 || ep.bonus[9]!=SG_APPROACH_1 || ep.bonus[2]!=SG_SIGHT_PAY) return 181;
        ep.moves=2;
        ep.place(SG_DUKE,HOME);sg_objective_progress(ep);
        ep.place(SG_DUKE,from);sg_objective_progress(ep);
        if(ep.m[M_completed_bonus]!=6 || ep.achieved[9]!=1 || ep.achieved[2]!=1) return 182;
    }
    if(test==18) {
        u32 ledger[2]={};
        ep.duke_rewards=ledger;ep.reward_stride=1;ep.moves=1;
        if(!(skill_offers(p,3)&SK_LEADERSHIP)) return 183;
        take_skill(p,ep,first(SK_LEADERSHIP),ep.mp[0]);
        if(ledger[0]!=SG_RANK_PAY*ep.duke_unit() || (skill_offers(p,3)&SK_LEADERSHIP) ||
           p.leadership()!=1 || !(skill_offers(p,6)&SK_LEADERSHIP)) return 184;
        ++ep.moves;
        take_skill(p,ep,first(SK_LEADERSHIP),ep.mp[0]);
        if(ledger[1]!=SG_RANK_PAY*ep.duke_unit() || p.leadership()!=2 || ep.m[M_duke_leadership_gains]!=2) return 185;
    }
    if(test==19) {
        int k=spec[8];p.built|=spec[9];
        for(int n=1;n<=2;n++) {
            int j=n+2;ep.moves=n;
            p.place(j,k,unit_hp[k],unit_threshold[k]-1,0);
            grant_xp(p,ep,j,1,true,false,false);
            if(p.id(j)!=k || ep.m[M_incubus_peak]!=n-1) return 191;
            grant_xp(p,ep,j,1,false,false,false);
            if(unit_number[p.id(j)]!=SG_INCUBUS_NUMBER || ep.m[M_incubus_peak]!=n ||
               ep.achieved[9+n]!=n || ep.bonus[9+n]!=SG_INCUBUS_PAY) return 192;
            grant_xp(p,ep,j,unit_threshold[p.id(j)],false,false,false);
            if(ep.m[M_completed_bonus]!=n || ep.m[M_incubus_peak]!=n) return 193;
        }
        p.place(4,k,unit_hp[k],unit_threshold[k]-1,0);
        grant_xp(p,ep,4,1,false,false,false);
        if(ep.m[M_completed_bonus]!=2 || ep.m[M_incubus_peak]!=2) return 194;
    }
#endif // SIMPLER_CAPITAL
    return ep.m[M_illegal] || ep.m[M_inert_overflow]?999:0;
}

EXPORT void simpler_check(int *out,const int *decisions,const int *spec) {
    int t=threadIdx.x;
    Random r(t,42);
    Episode ep;
    sg_start_game(ep);
    Agent agent{nullptr,decisions,1,nullptr,0};
    out[t]=st_probe(ep,t,agent,r,spec);
}
