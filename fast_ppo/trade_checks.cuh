// Fresh, isolated fixtures. None of the injected troops enter PPO reset.
SG_FN int trade_probe(Episode &ep,int test,Agent &agent,Random &r,const int *spec) {
    Party &p=ep.heroes[0];
    if(test==0) {
        if(SG_PARTIES!=1 || ep.pos!=HOME || p.leader!=1 || p.level()!=1 ||
           p.life(1)!=150 || p.load || p.capacity()!=3 || p.gold!=9000) return 1;
        if(ep.owner(0)!=1 || ep.mana[MAIN_POOL] || ep.bar_hp || sg_bar_available(ep)) return 2;
        for(int g=1;g<=6;g++)
            if(!ep.hostile(g,1) || ep.order[g]!=2 || ep.health(g)!=sg_hp[g]) return 3;
    }
    if(test==1) {
        if(sg_quest(ep)>=0 || ep.movers[0] || ep.near_empire()) return 10;
        sg_opponents<false>(ep,agent,r);
        if(ep.m[M_ai_turns] || ep.m[M_ai_battles]) return 11;
        for(int g=1;g<=6;g++) {
            if(ep.at[g]!=sg_data(g,0)) return 12;
            ep.place(SG_DUKE,ep.at[g]-1);
            sg_look(ep,0);
            if(sg_quest(ep)!=ep.at[g]) return 13;
        }
        ep.place(SG_DUKE,HOME);
        if(sg_quest(ep)>=0) return 14;
    }
    if(test==2) {
        int initial=0,after=0;
        for(int t=0;t<NCELLS;t++) initial+=ep.land.owner(t)==1;
        sg_income(ep);
        for(int t=0;t<NCELLS;t++) after+=ep.land.owner(t)==1;
        if(initial!=9 || after<=initial || ep.land.our_mines() || ep.land.rods) return 20;
        if(p.gold!=9000+capital_income[0] || ep.mana[MAIN_POOL]!=capital_income[1+MAIN_POOL]) return 21;
    }
    if(test>=3 && test<=5) {
        int sh=test-3,tile=0;
        while(tile<NCELLS && sg_shop[tile]!=sh+1) ++tile;
        if(tile==NCELLS || !ep.walk(tile)) return 30;
        ep.place(SG_DUKE,tile);
        if(test==5) {
            int amount=lesson_amount(p,1),price=training_price[p.id(1)];
            if(!lesson_menu(p,ep) || !amount || !lesson(p,ep,1)) return 50;
            if(p.exp(1)!=unit_threshold[p.id(1)]-1 || p.gold!=9000-amount*price ||
               p.level()!=1 || lesson(p,ep,1) || trade_strength(p)) return 51;
            return 0;
        }
        int spent=0;
        for(int j=sg_offsets[sh];j<sg_offsets[sh+1];j++)
            spent+=sg_product[3*j]*sg_product[3*j+1];
        p.gold=sh?1799:599;
        sg_market<false>(p,agent,r,ep,ep.mp[0]);
        if(ep.m[M_purchases]) return 31;
        for(int pass=0;pass<8;pass++) {
            p.gold=MAX_RESOURCE;
            sg_market<false>(p,agent,r,ep,ep.mp[0]);
            if(sh) {
                if(p.load>p.capacity() || (!pass && p.load!=3)) return 41;
                for(int s=0;s<6;s++) if(s!=p.leader) p.place(s,0,0);
                p.load=0;
            }
        }
        for(int j=sg_offsets[sh];j<sg_offsets[sh+1];j++)
            if(ep.sold[j]!=sg_product[3*j+1]) return 300+j;
        if(ep.m[M_purchases]!=(sh?8:14) || ep.m[M_spent]!=spent) return 32;
    }
    if(test==6) {
        for(int g=6;g>0;g--) {
            sg_kill_foe(ep,p,g,true);
            if(ep.clear!=(g==1) || ep.victories!=7-g || ep.exists(g)) return 60+g;
        }
        if(ep.m[M_duke_direct] || ep.m[M_level_bonus] || ep.m[M_level_payouts] || ep.fired!=1) return 67;
    }
    if(test==7) {
        sg_killed(ep,SG_DUKE,1);
        if(ep.clear || !ep.lost || ep.terminal!=1 || !ep.m[M_duke_lost]) return 70;
    }
    if(test==8) {
        int hired=sg_product[3*13+2]; // Level-four White Mage, wounded.
        p.place(4,hired,1);
        p.place(5,hired,0);
        int entry=trade_strength(p);
        if(entry!=15 || ep.m[M_level_bonus]) return 80;
        p.place(4,0,0);
        ep.moves=4;ep.tactics=7;
        trade_award(ep,3,entry);
        trade_award(ep,3,90);
        if(ep.achieved[2]!=11 || ep.bonus[2]!=15 || ep.m[M_level_bonus]!=15 ||
           ep.m[M_level_payouts]!=1 || trade_strength(p)) return 81;
    }
    if(test==9) {
        for(int j=0;j<6;j++) {
            int k=j==p.leader?spec[0]:j<3?spec[1]:spec[2];
            p.place(j,k,unit_hp[k],0,P_INVULNERABILITY);
        }
        p.load=5;
        int expected=0;
        for(int g=1;g<=6;g++) {
            ep.place(SG_DUKE,ep.at[g]-1);
            sg_look(ep,0);
            ep.mp[0]=p.moves();
            expected+=trade_strength(p);
            if(sg_engage<false>(ep,agent,r,g)!=1 || ep.exists(g)) return 90+g;
            if(ep.m[M_level_bonus]!=expected || ep.m[M_duke_direct]!=g || ep.clear!=(g==6)) return 100+g;
        }
        if(ep.m[M_level_payouts]!=6 || ep.m[M_battle_count]!=6 || ep.fired!=1) return 107;
    }
    if(test==10) {
        p.place(1,p.id(1),1);
        ep.place(SG_DUKE,ep.at[3]-1);
        sg_look(ep,0);
        if(sg_engage<false>(ep,agent,r,3)==1 || ep.m[M_level_payouts] || ep.achieved[2] ||
           !ep.exists(3) || ep.clear) return 110;
    }
    return ep.m[M_illegal]?120:0;
}

EXPORT void trade_check(int *out,const int *decisions,const int *spec) {
    int t=threadIdx.x;
    Random r(t,42);
    Episode ep;
    sg_start_game(ep);
    Agent agent{nullptr,decisions,1,nullptr,0};
    out[t]=trade_probe(ep,t,agent,r,spec);
}
