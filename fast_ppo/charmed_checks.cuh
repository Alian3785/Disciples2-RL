// Fresh, independent episodes. The host runs this kernel only for --check-only.
SG_FN void sg_dawn(Episode &ep);

SG_FN int charmed_probe(Episode &ep,int test,Agent &agent,Random &r,const int *spec) {
    Party &p=ep.heroes[0];
    int herald=spec[0],giant=spec[1],pegasus=spec[4];
    int a=sg_opening[0],b=sg_opening[1],c=sg_opening[2];
    if(test==0) {
        if(p.leader!=1 || p.level()!=2 || p.moves()!=25 || p.skill_level()!=2 || !p.knows(SK_PATHFINDING)) return 1;
        if(p.load!=3 || p.capacity()!=3 || p.life(0)!=150 || p.life(1)!=240 || p.life(3)!=110 ||
           p.life(4)!=60 || p.life(2) || p.life(5)) return 2;
        if(p.count(1)!=3 || p.count(3)!=1 || p.gold!=250 || ep.mana[MAIN_POOL]!=75 || MAIN_POOL!=3) return 3;
        if(ep.pos!=HOME || ep.field(HOME)!=SG_DUKE || ep.field(EMPIRE_GATE)!=pegasus ||
           sg_total_health(ep.health(SG_FIELDS+SG_HOME))!=900 || ep.defense(MIZRAEL)!=50) return 4;
        if(SG_HERO!=5 || SG_TIER!=3 || SG_MAGIC!=3 || ep.ai_gold[2]!=100 || ep.ai_mana[2]) return 5;
    }
    if(test==1) {
        if(!ep.exists(herald)) return 10;
        sg_dawn(ep);
        if(ep.exists(herald) || !ep.m[M_event_EV0003] || ep.m[M_duke_direct]) return 11;
        for(int i=1;i<=6;i++) {
            ep.nights=i;sg_dawn(ep);
            if(ep.m[M_event_EV001E]!=(i>=5)) return 12;
        }
    }
    if(test==2) {
        ep.place(SG_DUKE,29*SALT_SIZE+34);
        sg_enter(ep,SG_DUKE);
        if(SG_PARTIES!=1 || ep.control(giant) || ep.side[giant] || ep.field(sg_fgate[2])!=giant ||
           ep.m[M_first_join] || ep.m[M_wave_stacks] || ep.m[M_party_changes]) return 20;
    }
    if(test==3 || test==4) {
        int loc=spec[test+4],foe=spec[test-1];
        ep.place(SG_DUKE,sg_waypoint[loc]);
        sg_enter(ep,SG_DUKE);sg_enter(ep,SG_DUKE);
        if(ep.queue!=1 || ep.pending[0]!=foe || ep.pending_target[0]!=SG_DUKE) return 30;
        sg_process_queue<false>(ep,agent,r);
        if(ep.queue || ep.m[M_battle_count]!=1) return 31;
    }
    if(test==5) {
        if(ep.owner(a)!=2 || ep.owner(b)!=2 || ep.owner(c)!=2) return 50;
        sg_capture(ep,a,1,SG_DUKE);sg_capture(ep,b,1,SG_DUKE);
        sg_capture(ep,b,2,pegasus);sg_capture(ep,c,1,SG_DUKE);
        if(ep.done() || ep.m[M_quest_city_peak]!=2) return 51;
        sg_capture(ep,b,1,SG_DUKE);
        if(!ep.clear || ep.lost || ep.m[M_quest_city_peak]!=3 || ep.m[M_event_EV0002]!=1) return 52;
    }
    if(test==6) {
        for(int j=0;j<2;j++) {
            int f=sg_opening[j],tile=sg_fgate[f],g=spec[5+j];
            if(ep.ahead(tile,1)!=g) return 60;
            sg_killed(ep,g,SG_DUKE);
            if(ep.ahead(tile,1)!=SG_FIELDS+f || ep.owner(f)!=2) return 61;
        }
        if(ep.ahead(sg_fgate[c],1)!=SG_FIELDS+c) return 62;
    }
    if(test==7) {
        sg_capture(ep,2,1,SG_DUKE);
        if(!(p.quest&4) || p.count(1)!=4 || p.count(3)!=2) return 70;
        sg_capture(ep,3,1,SG_DUKE);sg_capture(ep,3,2,pegasus);sg_capture(ep,3,1,SG_DUKE);
        if(ep.m[M_event_EV0008]!=1 || ep.m[M_quest_city_peak]) return 71;
        for(int j=0;j<3;j++) sg_capture(ep,sg_opening[j],1,SG_DUKE);
        if(!ep.clear || (p.quest&4)) return 72;
    }
    if(test==8) {
        if(sg_quest(ep)>=0) return 80;
        int tile=sg_fgate[a];
        for(int q=ep.walk(tile);q;q&=q-1) {
            int neighbor=tile+delta[first(q)];
            if(ep.field(neighbor)<0 && !sg_fort[neighbor]) {
                ep.place(SG_DUKE,neighbor);
                sg_look(ep,0);
                break;
            }
        }
        if(sg_quest(ep)!=sg_fgate[a]) return 81;
        sg_capture(ep,a,1,SG_DUKE);
        if(sg_quest(ep)==sg_fgate[a]) return 82;
    }
    if(test==9) {
        int own=0,foreign=0;
        for(int t=0;t<NCELLS;t++) {own+=ep.land.owner(t)==1;foreign+=ep.land.owner(t)==2;}
        if(own!=190 || foreign!=180 || __popc(ep.land.our_mines())!=2) return 90;
        sg_income(ep);
        int expected[6]={};
        for(int j=0;j<SALT_MINES;j++) if(ep.land.owner(sg_mines[j])==1) expected[sg_resource[j]]+=MINE_INCOME;
        for(int j=0;j<5;j++) if(ep.mana[j]!=(j==MAIN_POOL?75:0)+capital_income[j+1]+expected[j+1]) return 91;
        if(!expected[MAIN_POOL+1] || !expected[0] || p.gold!=250+capital_income[0]+expected[0] || ep.land.rods) return 92;
        for(int t=0;t<NCELLS;t++) own-=ep.land.owner(t)==1;
        if(own>=0) return 93;
    }
    if(test==10) {
        sg_dawn(ep);
        sg_opponents<false>(ep,agent,r);
        if(!ep.m[M_ai_turns] || ep.moves || ep.tactics || agent.size) return 100;
    }
    if(test==11) {
        sg_capture(ep,SG_HOME,2,pegasus);
        if(!ep.lost || ep.terminal!=3 || !ep.m[M_capital_fell] || ep.clear) return 110;
    }
    if(test==12) {
        sg_killed(ep,SG_DUKE,pegasus);
        if(!ep.lost || ep.terminal!=1 || !ep.m[M_duke_lost] || ep.clear) return 120;
    }
    if(test==13) {
        for(int level=3;level<=5;level++) {
            grant_xp(p,ep,p.leader,unit_threshold[p.id(p.leader)],false,false,false);
            if(p.level()!=level) return 130+level;
        }
        if(next_rank[p.id(p.leader)] || p.level()!=5) return 136;
    }
    if(test==14) {
        p.gold=ep.ai_gold[2]=MAX_RESOURCE;
        ep.place(pegasus,-1);
        sg_hire_bar(ep);
        bool hired=sg_hire_planter(ep,2);
#ifdef NO_AGENT_PLANTERS
        if(ep.bar_hp || ep.m[M_baroness] || sg_bar_available(ep)) return 140;
#else // NO_AGENT_PLANTERS
        if(!ep.bar_hp || ep.m[M_baroness]!=1) return 141;
#endif // NO_AGENT_PLANTERS
#ifdef NO_AI_PLANTERS
        if(hired || ep.m[M_ai_rod_hires] || ep.exists(sg_rod_hire[2])) return 142;
#else // NO_AI_PLANTERS
        if(!hired || !sg_planter_alive(ep,sg_rod_hire[2])) return 143;
#endif // NO_AI_PLANTERS
    }
    return ep.m[M_illegal] || ep.m[M_inert_overflow]?999:0;
}

EXPORT void charmed_check(int *out,const int *decisions,const int *spec) {
    int t=threadIdx.x;
    Random r(t,42);
    Episode ep;
    sg_start_game(ep);
    Agent agent{nullptr,decisions,1,nullptr,0};
    out[t]=charmed_probe(ep,t,agent,r,spec);
}
