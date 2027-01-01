SG_FN void sg_dawn(Episode &ep);
D int sg_available(const Episode &ep);
SG_FN int sg_check_assault(Episode &ep,Agent &agent,Random &r,int mode);
// Real approach tiles on S101–S106. Isolate one rod from the forts and
// check the first day it reaches a second mine (day 1 includes planting).
SG_FN int sg_check_rod(Episode &ep) {
#ifdef NO_AGENT_PLANTERS
    // Isolate the land ledger. Without a Baroness both kinds of mines
    // still pay their owner, then switch sides on the next income tick.
    for(int f=0;f<SG_FORTS;f++) ep.side[SG_FIELDS+f]=0;
    for(int side=1;side<=2;side++) {
        int amount[6]={};
        for(int j=0;j<SALT_MINES;j++) {
            ep.land.claim(sg_mines[j],side);
            amount[sg_resource[j]]+=MINE_INCOME;
        }
        ep.heroes[0].gold=ep.ai_gold[2]=ep.ai_mana[2]=0;
        for(int i=0;i<5;i++) ep.mana[i]=0;
        sg_income(ep);
        if(ep.land.rods || ep.bar_hp || ep.m[M_rod_income]) return 144;
        if(ep.heroes[0].gold!=capital_income[0]+(side==1?amount[0]:0) ||
           ep.ai_gold[2]!=(side==2?amount[0]:0)) return 145;
        int mana=0;
        for(int i=1;i<6;i++) {
            mana+=amount[i];
            if(ep.mana[i-1]!=capital_income[i]+(side==1?amount[i]:0)) return 146;
        }
        if(!mana || !amount[0] || ep.ai_mana[2]!=(side==2?mana:0)) return 147;
    }
    return 0;
#else // NO_AGENT_PLANTERS
    struct Example {int row,col,nearby,distant,day;};
    constexpr Example examples[]={
        {12,4,1,10,31}, {38,22,16,4,23}, {50,30,11,13,54},
        {16,35,14,3,16}, {17,3,8,6,3}, {63,84,26,9,35}
    };
    Example e=examples[SG_MISSION-2];
    int tile=e.row*SALT_SIZE+e.col,j=e.nearby;
    for(int f=0;f<SG_FORTS;f++) ep.side[SG_FIELDS+f]=0;
    Party &bank=ep.heroes[0];
    u32 start=ep.land.our_mines();
    ep.bar_hp=100;ep.bar_at=tile;ep.bar_mp=BARONESS_MP;
    bank.gold=ROD_COST-1;
    if(sg_bar_plant(ep,j) || ep.land.rods || bank.gold!=ROD_COST-1) return 117;
    bank.gold=2*ROD_COST;
    if(sg_bar_plant(ep,e.distant) || !sg_bar_plant(ep,j) || sg_bar_plant(ep,j) ||
       bank.gold!=ROD_COST || ep.land.rod_at[j]!=tile || ep.land.owner(tile)!=1 ||
       ep.m[M_rods]!=1 || ep.land.our_mines()!=(start|bit(j))) return 118;
    // The automatic party can die. A standing rod keeps spreading.
    ep.bar_hp=0;
    for(int day=2;day<=e.day;day++) {
        bank.gold=0;
        for(int k=0;k<5;k++) ep.mana[k]=0;
        sg_income(ep);
        u32 expected=start|bit(j)|(day==e.day?bit(e.distant):0);
        if(ep.land.our_mines()!=expected || ep.land.rods!=bit(j)) return 119;
        int amount[6]={};
        for(int k=0;k<6;k++) amount[k]=capital_income[k];
        for(int i=0;i<SALT_MINES;i++) if(expected&bit(i)) amount[sg_resource[i]]+=MINE_INCOME;
        if(bank.gold!=amount[0]) return 120;
        for(int k=0;k<5;k++) if(ep.mana[k]!=amount[k+1]) return 121;
    }
    if(ep.m[M_mines_gained]!=2 || ep.m[M_rod_income]!=e.day*MINE_INCOME) return 122;
    // A rod slot cannot override a change of colour on the resource itself.
    ep.land.claim(sg_mines[j],2);
    if(ep.land.mine(j)!=2 || (ep.land.our_mines()&bit(j)) || (ep.land.rod_mines&bit(j))) return 123;
    ep.ai_gold[2]=ep.ai_mana[2]=0;
    sg_income(ep);
    int gold=0,mana=0;
    for(int i=0;i<SALT_MINES;i++) if(ep.land.mine(i)==2) {
        if(sg_resource[i]) mana+=MINE_INCOME;
        else gold+=MINE_INCOME;
    }
    if(ep.land.mine(j)!=2 || ep.ai_gold[2]!=gold || ep.ai_mana[2]!=mana) return 124;
    return 0;
#endif // NO_AGENT_PLANTERS
}
// Use a real mine approach with both controllers, including the case where
// a planter has enough movement but not enough gold to replace the rod.
SG_FN int sg_check_planters(Episode &ep,Agent &agent,Random &r) {
#ifdef NO_AI_PLANTERS
    int ordinary=0,offers=0;
    for(int g=0;g<SG_FIELDS;g++) if(ep.side[g]>=2 && !sg_planter[g] && sg_hp[g]) {
        if(!ep.exists(g) || ep.field(ep.at[g])!=g) return 148;
        ordinary+=int((ep.movers[g>>6]&flag64(g&63))!=0);
    }
    if(!ordinary) return 149;
    for(int side=2;side<=4;side++) if(sg_rod_hire[side]>=0) {
        ++offers;
        ep.ai_gold[side]=sg_rod_price[side]+ROD_COST;
        if(sg_hire_planter(ep,side) || ep.ai_gold[side]!=sg_rod_price[side]+ROD_COST)
            return 150;
    }
    if(!offers || ep.m[M_ai_rod_hires]) return 151;
    if(SG_MISSION==2) {
        // EV000F: TM0009 is suppressed, TM000A must still arrive.
        ep.nights=19;
        sg_fire(ep,1,SG_DUKE,-1);
        if(ep.m[M_wave_stacks]!=1 || ep.m[M_inert_overflow]) return 152;
        int spawned=0;
        for(int g=SG_FIRST;g<CAMPS;g++) if(ep.exists(g) && !sg_planter[g]) ++spawned;
        if(spawned!=1) return 153;
    }
    for(int g:sg_planter_ids) {
        int tile=sg_data(g,0);
        if(ep.exists(g) || (ep.movers[g>>6]&flag64(g&63)) ||
           (tile>=0 && ep.field(tile)==g) || (ep.defeated[g>>6]&flag64(g&63))) return 154;
    }
    return ep.m[M_ai_rods] || ep.m[M_ai_removed_rods] || ep.land.rods ? 155 : 0;
#else // NO_AI_PLANTERS
    int tile=-1,j=-1;
    for(int t=0;t<NCELLS;t++) {
        if(rod_base[t]<0 || !ep.walk(t) || ep.field(t)>=0 || sg_fort[t]) continue;
        int k=__ffs(sg_touch[t])-1;
        if(k>=0 && ep.land.mine(k)==0 && !ep.dist(SG_MINE+k,t)) {j=k;tile=t;break;}
    }
    if(j<0) return 134;
    ep.enabled=0;ep.discover(tile,5);
    Party &bank=ep.heroes[0];
    for(int side=2;side<=4;side++) {
        int g=sg_rod_hire[side];
        if(g<0) continue;
        for(int id:sg_planter_ids) if(ep.side[id]==side && ep.exists(id)) ep.place(id,-1);
        ep.ai_gold[side]=sg_rod_price[side]-1;
        if(sg_hire_planter(ep,side)) return 135;
        ++ep.ai_gold[side];
        if(!sg_hire_planter(ep,side) || !sg_planter_alive(ep,g) || ep.ai_gold[side] ||
           ep.field(ep.at[g])!=g || sg_hire_planter(ep,side)) return 136;
#ifdef NO_AGENT_PLANTERS
        ep.place(g,tile);ep.ai_mines[side]=bit(j);
        ep.ai_gold[side]=ROD_COST;
        sg_march_ai<false>(ep,agent,r,g);
        if(ep.land.rod_side[j]!=side || ep.land.mine(j)!=side || ep.ai_gold[side]) return 156;
        ep.place(g,-1);ep.land.remove(j);
#else // NO_AGENT_PLANTERS
        ep.place(g,-1);
        for(int pass=0;pass<2;pass++) {
            ep.bar_hp=100;ep.bar_at=tile;ep.bar_mp=1;bank.gold=ROD_COST;
            sg_bar_march(ep);
            if(bank.gold || ep.land.rod_side[j]!=1 || ep.land.mine(j)!=1) return 137;
            ep.bar_hp=0;ep.bar_at=-1;
            ep.place(g,tile);ep.ai_mines[side]=bit(j);
            ep.ai_gold[side]=ROD_COST-pass;
            int lost=ep.m[M_rod_lost];
            sg_march_ai<false>(ep,agent,r,g);
            if(ep.m[M_rod_lost]!=lost+1 || ep.land.rod_side[j]!=(pass?0:side) ||
               ep.land.mine(j)!=(pass?1:side) || ep.ai_gold[side]!=(pass?ROD_COST-1:0)) return 138;
            if(pass) {
                ep.place(g,tile);ep.ai_gold[side]=ROD_COST;
                sg_march_ai<false>(ep,agent,r,g);
                if(ep.land.rod_side[j]!=side || ep.land.mine(j)!=side || ep.ai_gold[side]) return 139;
            }
            ep.place(g,-1);
            ep.bar_hp=100;ep.bar_at=tile;ep.bar_mp=1;bank.gold=ROD_COST-1;
            int removed=ep.m[M_removed_rods];
            sg_bar_march(ep);
            if(ep.m[M_removed_rods]!=removed+1 || ep.land.rods || ep.land.mine(j)!=side ||
               bank.gold!=ROD_COST-1) return 140;
            if(sg_bar_plant(ep,j) || ep.land.mine(j)!=side) return 141;
        }
        // A pre-existing hostile rod is immediately replaced at its own tile.
        ep.land.plant(j,tile,ep.stage,side);
        ep.bar_hp=100;ep.bar_at=tile;ep.bar_mp=1;bank.gold=ROD_COST;
        int replaced=ep.m[M_rod_replaced];
        sg_bar_march(ep);
        if(ep.m[M_rod_replaced]!=replaced+1 || ep.land.rod_side[j]!=1 || ep.land.mine(j)!=1 ||
           bank.gold || __popc(ep.land.rods)!=1) return 142;
        ep.land.remove(j);
        ep.land.claim(sg_mines[j],side);
        ep.bar_hp=0;ep.bar_at=-1;
#endif // NO_AGENT_PLANTERS
    }
#ifdef NO_AGENT_PLANTERS
    return ep.m[M_ai_rod_hires] && ep.m[M_ai_rods] && !ep.m[M_baroness] &&
           !ep.m[M_rods] && !ep.bar_hp && !ep.m[M_illegal] && !ep.moves && !ep.tactics?0:157;
#else // NO_AGENT_PLANTERS
    return ep.m[M_ai_rod_hires] && ep.m[M_ai_rods] && ep.m[M_ai_removed_rods] &&
           !ep.m[M_illegal] && !ep.moves && !ep.tactics?0:143;
#endif // NO_AGENT_PLANTERS
#endif // NO_AI_PLANTERS
}
// Host-invoked single-thread fixtures. They are never called during a
// rollout. Each case gets a separate Episode, never any trainer state.
D int sg_probe(Episode &ep,int test,const int *decisions,Random &r) {
    Agent agent{nullptr,decisions,1,nullptr,0};
    Party &duke=ep.heroes[0];
    if(test==0) {
        if(duke.level()!=SG_CARRY || duke.skills!=SG_SKILLS || ep.pos!=HOME) return 1;
#ifdef NO_AGENT_PLANTERS
        duke.gold=BARONESS_COST+ROD_COST;
        sg_hire_bar(ep);
        if(sg_bar_available(ep) || ep.bar_hp || ep.m[M_baroness] ||
           duke.gold!=BARONESS_COST+ROD_COST) return 158;
        ep.nights=1;duke.gold=1000;
        if(sg_bar_available(ep)) return 159;
#else // NO_AGENT_PLANTERS
        if(!sg_bar_available(ep)) {duke.gold+=BARONESS_COST;}
        int gold=duke.gold;
        sg_hire_bar(ep);sg_hire_bar(ep);
        if(duke.gold!=gold-BARONESS_COST || ep.m[M_baroness]!=1 || !ep.bar_hp) return 2;
        ep.nights=1;duke.gold=1000;
        if(sg_bar_available(ep)) return 3;
        ep.bar_hp=0;
        if(!sg_bar_available(ep)) return 4;
#endif // NO_AGENT_PLANTERS
        for(int i=1;i<SG_PARTIES;i++) {
            int g=sg_control[i];
            if(!ep.control(g)) continue;
            int before=duke.count(0),mp=ep.mp[i],at=ep.at[g];
            sg_select(ep,i);ep.heroes[i].receive(0);--ep.mp[i];--ep.heroes[i].gold;
            sg_select(ep,0);
            if(duke.gold!=999 || duke.count(0)!=before || ep.mp[i]!=mp-1 || ep.at[g]!=at) return 5;
            duke.gold=1000;
        }
    }
    if(test==1) {
        sg_killed(ep,SG_DUKE,-1);
        if(!ep.lost || ep.clear || ep.terminal!=1) return 6;
    }
    if(test==2) {
        for(int i=1;i<SG_PARTIES;i++) {
            int g=sg_control[i];
            if(ep.side[g]!=1) sg_change_owner(ep,g,1);
            sg_killed(ep,g,SG_DUKE);
            if(SG_MISSION<=3 && i==1) return ep.lost && ep.terminal==2?0:7;
            if(ep.lost || ep.clear || ep.control(g)) return 8;
        }
    }
    if(test==3) {
        if(!SG_FREEZE || !(CAN_STUDY&SG_FREEZE)) return 9;
        for(int i=0;i<5;i++) ep.mana[i]=600;
        ep.tower=true;ep.learned=CAN_STUDY&~SG_FREEZE;
        research<false>(duke,agent,r,ep);
        if(!(ep.learned&SG_FREEZE) || ep.mana[0]!=150 || ep.mana[2]!=150) return 10;
        ep.learned=SG_FREEZE;
        int g=0;
        while(g<SG_FIELDS && (!ep.hostile(g,1) || ep.protected_site(g) || !sg_data(g,4))) g++;
        if(g==SG_FIELDS) return 11;
        int at=ep.at[g];
        int tile=sg_landing(ep,at/SALT_SIZE,at%SALT_SIZE,SG_DUKE,true);
        ep.place(SG_DUKE,tile);sg_look(ep,0);
        ep.order[g]=4;ep.target[g]=SG_DUKE;
        magic_window<false>(duke,agent,r,ep,PLAN_MAGIC,g,ep.mp[0]);
        if(!ep.frozen(g) || ep.mana[0] || ep.mana[2] || ep.m[M_spell_casts]!=1) return 12;
        sg_march_ai<false>(ep,agent,r,g);
        if(ep.at[g]!=at || ep.m[M_frozen_turns]!=1 || ep.m[M_ai_turns]!=0) return 13;
        magic_night(ep);
        if(ep.frozen(g) || ep.once || sg_way(ep,g,r)!=tile) return 14;
    }
    if(test==4) {
        sg_dawn(ep);
        if(ep.done()) return 15;
        if(SG_MISSION<=3) {
            ep.at[SG_DUKE]=sg_waypoint[SG_MARKER];
            sg_enter(ep,SG_DUKE);
            if(ep.clear) return 16;
            ep.at[SG_OBJECTIVE]=sg_waypoint[SG_MARKER];
            sg_enter(ep,SG_OBJECTIVE);
        }
        if(SG_MISSION==4) {
            ep.at[SG_DUKE]=sg_waypoint[SG_END];sg_enter(ep,SG_DUKE);
            if(ep.clear || ep.stage) return 17;
            ep.at[SG_DUKE]=sg_waypoint[SG_MARKER];sg_enter(ep,SG_DUKE);
            if(ep.stage) return 18;
            sg_treasure(duke,ep,sg_ruin_reward[SG_KEY],ep.mp[0]);
            sg_enter(ep,SG_DUKE);
            if(!ep.stage || (duke.quest&1)) return 19;
            ep.at[SG_DUKE]=sg_waypoint[SG_END];sg_enter(ep,SG_DUKE);
        }
        if(SG_MISSION==5) {
            for(int j=0;j<2;j++) sg_capture(ep,sg_opening[j],1,SG_DUKE);
            sg_capture(ep,sg_opening[0],3,SG_OBJECTIVE);
            sg_capture(ep,sg_opening[2],1,SG_DUKE);
            if(ep.clear || ep.m[M_quest_city_peak]!=2) return 20;
            sg_capture(ep,sg_opening[0],1,SG_DUKE);
#ifdef TOWN_FOCUS
            if(!ep.m[M_target_peak_3] || ep.m[M_target_pair_0]!=1 ||
               ep.m[M_target_pair_2] || ep.m[M_target_taken_0]!=2 ||
               ep.m[M_target_unique_0]!=1 || ep.m[M_target_lost_0]!=1 ||
               ep.bonus[1]!=600 || ep.bonus[2]!=2400 || ep.bonus[3]!=6000) return 117;
#endif // TOWN_FOCUS
        }
        if(SG_MISSION>=6) sg_killed(ep,SG_OBJECTIVE,SG_DUKE);
        if(!ep.clear || ep.lost || ep.m[M_saga_wins]!=1) return 21;
    }
    if(test==5) {
        sg_dawn(ep);
        if(SG_MISSION==2 && !sg_way_known(ep,SG_MARKER)) return 22;
        if(SG_MISSION==3) {
            for(int i=2;i<4;i++) {
                ep.at[SG_OBJECTIVE]=sg_waypoint[i==2?6:8];sg_enter(ep,SG_OBJECTIVE);
                if(!ep.control(sg_control[i])) return 23;
            }
        }
        if(SG_MISSION==4) {
            ep.at[SG_DUKE]=sg_waypoint[8];sg_enter(ep,SG_DUKE);
            if(ep.queue!=3 || ep.pending[0]==ep.pending[1]) return 24;
        }
        if(SG_MISSION==5) {
            ep.nights=24;sg_fire(ep,1,SG_DUKE,-1);
            if(ep.control(SG_OBJECTIVE) || ep.order[SG_OBJECTIVE]!=10) return 25;
            ep.nights=29;sg_fire(ep,1,SG_DUKE,-1);
            if(!ep.control(SG_OBJECTIVE)) return 26;
        }
        if(SG_MISSION==6) {
            ep.nights=7;sg_fire(ep,1,SG_DUKE,-1);
            if(ep.m[M_wave_stacks]!=2) return 27;
            ep.nights=39;sg_fire(ep,1,SG_DUKE,-1);
            if(ep.order[SG_OBJECTIVE]!=4 || ep.target[SG_OBJECTIVE]!=SG_DUKE) return 28;
        }
        if(SG_MISSION==7) {
            ep.at[SG_DUKE]=sg_waypoint[3];sg_enter(ep,SG_DUKE);
            if(SG_PARTIES!=3 || !ep.control(sg_control[2])) return 29;
            ep.at[sg_control[1]]=sg_waypoint[SG_MARKER];
            ep.nights=14;sg_fire(ep,1,SG_DUKE,-1);
            ep.nights=49;sg_fire(ep,1,SG_DUKE,-1);
            if(ep.m[M_inert_spawn]!=3) return 30;
            for(int g=0;g<CAMPS;g++) if(ep.still(g) && ep.exists(g)) {
                if(ep.control(g) || ep.hostile(g,0) || ep.hostile(g,2) ||
                    (ep.movers[g>>6]&flag64(g&63))) return 31;
            }
            ep.at[SG_OBJECTIVE]=sg_waypoint[SG_MARKER];sg_enter(ep,SG_OBJECTIVE);
            if(!ep.lost || ep.terminal!=4) return 32;
        }
    }
    if(test==6) {
        if(ep.levels!=START_LEVELS || ep.temple || ep.tower) return 33;
        for(int i=0;i<SG_PARTIES;i++) {
            const Party &p=ep.heroes[i];
            int k=p.id(p.leader);
            for(int j=0;j<SG_HERO;j++) {
                if(unit_level[k]>SG_HERO) return 34;
                if(!next_rank[k]) break;
                k=next_rank[k];
            }
        }
        sg_capture(ep,SG_HOME,2,-1);
        if(!ep.lost || !ep.m[M_capital_fell]) return 35;
    }
    if(test==7) {
        // Asteroth has different health in the prison, as an ally and as
        // the ambusher. Uther needs the high bits of the third HP lane.
        int g=SG_OBJECTIVE;
        Party boss;
        u64 hp=ep.health(g);
        sg_unpack(boss,ep,g);
        int leader=sg_data(g,7);
        if(leader<0 || leader>=6 || !boss.life(leader)) return 37;
        if(SG_MISSION==5 && boss.life(leader)!=523) return 38;
        if((SG_MISSION==4 || SG_MISSION==6) && boss.life(leader)!=1020) return 39;
        if(SG_MISSION==7 && (boss.life(leader)!=1500 || lane(hp,2)!=1500)) return 40;
        sg_pack(ep,g,boss);
        if(ep.health(g)!=hp) return 41;
        if(SG_MISSION==7) {
            u64 hurt=put(hp,2,500,10);
            if(lane(hurt,2)!=500 || put(hurt,2,1500,10)!=hp) return 42;
        }
    }
    if(test==8) {
        sg_word route[48];
        int front[9]={},mask=sg_frontier(ep,front);
        if(!mask) return 43;
        int tested=0;
        for(int q=mask;q;q&=q-1) {
            int goal=front[first(q)],n=sg_navigate(ep,goal,route);
            if(n<0 || n>48) return 44;
            int tile=ep.pos;
            for(int j=0;j<n;j++) {
                if(!ep.scouted(route[j]) || !ep.walk(route[j]) ||
                    sg_gap(tile,route[j])!=1 || route[j]==ep.pos) return 45;
                for(int k=0;k<j;k++) if(route[k]==route[j]) return 46;
                tile=route[j];
            }
            tested+=n;
        }
        if(!tested) return 47;
    }
    if(test==9) {
        // Simulate an empty level-one town changing hands. The old army
        // cannot be revived by the captor or counted toward the new slots.
        int f=SG_CAPS,g=SG_FIELDS+f;
        ep.levels=(ep.levels&~7)|1;
        ep.side[g]=2;ep.ai_gold[2]=5000;
        ep.place(g,-1);ep.life[g]=ep.troops[g]=ep.formation_bits[g]=0;
        for(int j=0;j<6;j++) ep.troops[g]=put(ep.troops[g],j,U_BARONESS,10);
        sg_supply(ep,g,f);
        if(!ep.exists(g) || ep.at[g]!=sg_fgate[f] || ep.ai_gold[2]>=5000) return 48;
        for(int j=0;j<6;j++) {
            int k=lane(ep.roster(g),j);
            if(j<2 && (k!=sg_ai_fighter[2] || !lane(ep.health(g),j))) return 49;
            if(j>=2 && k) return 50;
        }
    }
#ifdef SALT_EXPLORATION
    if(test==10) {
        for(int y=0;y<SALT_SIZE*2;y++) ep.chart[y]=0;
        if(sg_salt_advance(ep) || ep.nearest!=ep.dist(SG_VAULT+SG_KEY,HOME) ||
           ep.nearest<=40 || ep.nearest==255 || sg_quest(ep)>=0) return 76;
        // The ruin's gate is part of the impassable building. A raid is
        // launched from one of the reachable tiles adjacent to its gate.
        int start=ep.nearest,approach=-1;
#ifdef SALT_CLEARING
        ep.defending=true;
        sg_salt_victory(ep,0,true);
        ep.defending=false;
        sg_salt_victory(ep,0,false);sg_salt_victory(ep,SG_FIRST,true);
        if(ep.salt_cleared || ep.salt_last_win || sg_salt_reward(0,200,2,1) ||
           sg_salt_travel_reward(ep,10,0)!=0) return 83;
        for(int j=0;j<10;j++) {
            sg_salt_victory(ep,j,true);
            if(ep.m[M_completed_bonus]!=int(j>=2)+int(j>=9)) return 84;
            if(sg_salt_travel_reward(ep,4,0)!=(j>=7?256:0)) return 85;
        }
        if(ep.salt_cleared!=10 || ep.salt_last_win!=ep.day() || ep.bonus[4]!=5 ||
           ep.bonus[5]!=12 || sg_salt_reward(1,0,0,0)!=896 ||
           sg_salt_reward(1,200,2,1)!=1920) return 86;
#endif // SALT_CLEARING
        for(int t=0;t<NCELLS;t++) if(!ep.dist(SG_VAULT+SG_KEY,t)) {approach=t;break;}
        if(approach<0 || !ep.walk(approach) || sg_gap(approach,sg_entrance[SG_KEY])>1) return 82;
        ep.pos=approach;
        if(sg_salt_advance(ep)!=start || sg_salt_advance(ep) || ep.nearest ||
           ep.m[M_completed_bonus]!=2 || ep.m[M_quest_seen] || sg_quest(ep)>=0) return 77;
        ep.pos=HOME;
        if(sg_salt_advance(ep)) return 78;
        ep.pos=approach;
        if(sg_salt_advance(ep) || ep.m[M_completed_bonus]!=2) return 79;
        duke.quest|=1;
        if(sg_salt_advance(ep) || ep.salt_phase!=1 || ep.salt_best!=ep.dist(SG_ZONE+SG_MARKER,ep.pos)) return 80;
        ep.stage=1;
        if(sg_salt_advance(ep) || ep.salt_phase!=2 || ep.salt_best!=ep.dist(SG_ZONE+SG_END,ep.pos)) return 81;
    }
#endif // SALT_EXPLORATION
    if(test==10 && SG_MISSION==5) {
        for(int y=0;y<SALT_SIZE*2;y++) ep.chart[y]=0;
        sg_objective_progress(ep);
        if(ep.m[M_completed_bonus]) return 51;
        for(int j=0;j<3;j++) {
            ep.discover(sg_fgate[sg_opening[j]],0);
            sg_objective_progress(ep);sg_objective_progress(ep);
            if(ep.m[M_completed_bonus]!=j+1 || ep.m[M_quest_city_peak]) return 52;
        }
#ifdef TOWN_FOCUS
        int f=sg_opening[2];
        sg_capture(ep,f,1,SG_DUKE);
        ep.nights=4;sg_town_hold(ep);
        if(ep.achieved[14] || ep.bonus[11]!=DAYS-1+320) return 118;
        sg_capture(ep,f,3,SG_OBJECTIVE);
        ep.nights=5;sg_town_hold(ep);
        if(ep.achieved[14]) return 119;
        sg_capture(ep,f,1,SG_DUKE);
        ep.nights=10;sg_town_hold(ep);sg_town_hold(ep);
        if(ep.bonus[14]!=120 || ep.m[M_target_defended_2]!=1 ||
           ep.m[M_completed_bonus]!=6 || ep.m[M_target_taken_2]!=2) return 120;
#ifdef TOWN_FINISH
        sg_capture(ep,sg_opening[1],1,SG_DUKE);
        for(int y=0;y<SALT_SIZE*2;y++) ep.chart[y]=0;
        ep.pos=sg_fgate[sg_opening[0]];
        sg_objective_progress(ep);
        if(!ep.achieved[17] || ep.achieved[18] || ep.achieved[19] || sg_quest(ep)>=0) return 121;
        ep.discover(ep.pos,0);
        sg_capture(ep,f,3,SG_OBJECTIVE);
        sg_objective_progress(ep);
        if(ep.achieved[18] || ep.achieved[19]) return 122;
        sg_capture(ep,f,1,SG_DUKE);
        sg_objective_progress(ep);
        int stamps=ep.m[M_completed_bonus];
        sg_objective_progress(ep);
        if(ep.bonus[18]!=800 || ep.bonus[19]!=1200 || ep.m[M_completed_bonus]!=stamps ||
           !nav_state(FIELD_ID-1) || legal[FIELD_ID-1]!=255 || nav_state(FIELD_ID)) return 123;
#endif // TOWN_FINISH
#endif // TOWN_FOCUS
    }
    if(test==10 && SG_MISSION>=6) {
        int g=SG_OBJECTIVE;
        u64 prior=ep.health(g);
        sg_boss_progress(ep,prior);
        if(ep.m[M_completed_bonus] || ep.m[M_boss_peak]) return 53;
        ep.life[g]=0;
        sg_boss_progress(ep,prior);sg_boss_progress(ep,prior);
        if(ep.m[M_completed_bonus]!=3 || ep.m[M_boss_peak]!=100 || ep.clear) return 54;
        ep.life[g]=prior;sg_boss_progress(ep,0);
        if(ep.m[M_completed_bonus]!=3) return 55;
    }
    if(test==11 && SG_MISSION==6) {
        // The 8-, 15- and 25-day clocks run independently. On a shared
        // date both pairs must appear. Defeating the Demonologist cancels all.
        sg_dawn(ep);
        ep.nights=6;sg_fire(ep,1,SG_DUKE,-1);
        if(ep.m[M_wave_stacks]) return 56;
        ep.nights=7;sg_fire(ep,1,SG_DUKE,-1);
        ep.nights=14;sg_fire(ep,1,SG_DUKE,-1);
        ep.nights=24;sg_fire(ep,1,SG_DUKE,-1);
        if(ep.m[M_wave_stacks]!=6) return 57;
        ep.nights=74;sg_fire(ep,1,SG_DUKE,-1);
        if(ep.m[M_wave_stacks]!=10) return 58;
        sg_killed(ep,sg_story_guard[0],SG_DUKE);
        ep.nights=119;sg_fire(ep,1,SG_DUKE,-1);
        ep.nights=124;sg_fire(ep,1,SG_DUKE,-1);
        if(ep.m[M_wave_stacks]!=10 || ep.done()) return 59;
    }
    if(test==11 && SG_MISSION==7) {
        sg_dawn(ep);
        ep.nights=14;sg_fire(ep,1,SG_DUKE,-1);
        if(ep.m[M_inert_spawn]) return 60;
        ep.nights=73;sg_fire(ep,1,SG_DUKE,-1);
        if(ep.order[SG_OBJECTIVE]==9) return 61;
        ep.nights=74;sg_fire(ep,1,SG_DUKE,-1);
        if(ep.order[SG_OBJECTIVE]!=9 || ep.target[SG_OBJECTIVE]!=256+SG_MARKER) return 62;
        for(int g=0;g<SG_FIELDS;g++) if(ep.exists(g) && ep.side[g]==3 && !ep.still(g)) {
            ep.at[g]=sg_waypoint[SG_MARKER];sg_enter(ep,g);break;
        }
        if(!ep.lost || ep.terminal!=4) return 63;
    }
    if(test==12 && SG_MISSION==6) {
        sg_dawn(ep);
        if(sg_available(ep)!=15) return 64;
        int first_orc=sg_control[4],second_orc=sg_control[5];
        ep.at[SG_DUKE]=sg_waypoint[13];sg_enter(ep,SG_DUKE);
        if(!ep.control(first_orc) || ep.control(second_orc)) return 65;
        int loot=ep.m[M_loot];
        ep.at[first_orc]=sg_waypoint[13];sg_enter(ep,first_orc);
        if(!ep.control(second_orc) || ep.m[M_loot]<=loot) return 66;
        sg_enter(ep,first_orc);
        if(ep.m[M_first_join]!=2) return 67;
    }
    if(test==12 && SG_MISSION==7) {
        sg_dawn(ep);
        ep.at[SG_DUKE]=sg_waypoint[3];sg_enter(ep,SG_DUKE);
        if(sg_available(ep)!=7) return 68;
        sg_killed(ep,sg_story_guard[4],SG_DUKE);
        if(ep.control(sg_control[2]) || ep.side[sg_control[2]]!=0 || ep.done()) return 69;
        for(int j=5;j<7;j++) {
            int g=sg_story_guard[j];
            if(!ep.still(g) || ep.hostile(g,1) || ep.side[g]!=0) return 70;
        }
    }
    if(test==13 && SG_MISSION==6) {
        sg_dawn(ep);
        ep.at[SG_DUKE]=sg_waypoint[11];sg_enter(ep,SG_DUKE);
        if(ep.order[SG_OBJECTIVE]!=4 || ep.target[SG_OBJECTIVE]!=SG_DUKE) return 71;
        sg_killed(ep,sg_story_guard[1],SG_DUKE);sg_killed(ep,sg_story_guard[2],SG_DUKE);
        ep.nights=7;sg_fire(ep,1,SG_DUKE,-1);
        if(ep.m[M_wave_stacks]!=2) return 72;
        sg_killed(ep,sg_story_guard[3],SG_DUKE);
        ep.nights=14;sg_fire(ep,1,SG_DUKE,-1);
        ep.nights=24;sg_fire(ep,1,SG_DUKE,-1);
        if(ep.m[M_wave_stacks]!=2 || ep.order[sg_story_guard[0]]!=10 || ep.done()) return 73;
    }
    if(test==13 && SG_MISSION==7) {
        sg_dawn(ep);
        ep.at[SG_DUKE]=sg_waypoint[10];sg_enter(ep,SG_DUKE);
        if(ep.order[SG_OBJECTIVE]!=9 || ep.target[SG_OBJECTIVE]!=256+SG_MARKER) return 74;
        int before=ep.m[M_script_orders];
        ep.nights=74;sg_fire(ep,1,SG_DUKE,-1);
        if(ep.m[M_script_orders]!=before || ep.done()) return 75;
    }
    if(test==14) {
        int f=sg_fort[HOME]-1,g=SG_FIELDS+f;
        if(f<0 || f>=SG_CAPS || ep.owner(f)!=1) return 80;
        int mask=sg_take_mask(ep,duke),gold=duke.gold,mp=ep.mp[0];
        int chief=sg_data(g,7);
        if(!mask || chief<0 || mask&bit(chief) || sg_take(ep,duke,chief)) return 81;
        int h=first(mask),j=0;
        while(j<6 && (sg_lane(ep,g,j)!=h || !lane(ep.health(g),j))) ++j;
        if(j>=6) return 82;
        int k=lane(ep.roster(g),j),dest=sg_take_dest(duke,k,h),was=duke.load;
        ep.life[g]=put(ep.life[g],j,0,10);
        if(sg_take(ep,duke,h) || (sg_take_mask(ep,duke)&bit(h))) return 83;
        ep.life[g]=put(ep.life[g],j,19,10);ep.army_xp[g*6+j]=31;
        int cap=duke.leadership_base;
        duke.leadership_base=duke.load-duke.leadership();
        if(sg_take_mask(ep,duke) || sg_take(ep,duke,h)) return 84;
        duke.leadership_base=cap;
        if(!sg_take(ep,duke,h) || sg_take(ep,duke,h) || duke.id(dest)!=k ||
           duke.life(dest)!=19 || duke.exp(dest)!=31 || duke.load!=was+unit_size[k] ||
           lane(ep.health(g),j) || lane(ep.roster(g),j) || ep.army_xp[g*6+j]) return 85;
        if(mp!=ep.mp[0] || gold!=duke.gold || !ep.exists(g) || ep.m[M_duke_transfers]!=1) return 86;
    }
    if(test==15) {
        int f=SG_CAPS,g=SG_FIELDS+f,k=offer[0];
        ep.side[g]=1;ep.place(g,-1);sg_empty_guard(ep,g);
        ep.place(SG_DUKE,HOME+1);
        if(!sg_grow_army(ep,g,k,0) || sg_take(ep,duke,0)) return 87;
        ep.place(SG_DUKE,sg_fgate[f]);
        ep.side[g]=3;
        if(sg_take_mask(ep,duke) || sg_take(ep,duke,0)) return 88;
        ep.side[g]=1;
        if(SG_PARTIES>1) {
            ep.selected=1;
            if(sg_take_mask(ep,duke) || sg_take(ep,duke,0)) return 89;
            ep.selected=0;
        }
        if(sg_take_mask(ep,duke)!=1 || !sg_take(ep,duke,0) || ep.exists(g) ||
           ep.owner(f)!=1 || ep.roster(g) || ep.m[M_guard_lost] || ep.victories) return 90;
        if(!sg_grow_army(ep,g,k,0) || !ep.exists(g) || ep.army_xp[6*g]) return 91;
    }
    if(test==16 && SG_MISSION==4) {
        int g=SG_FIELDS+sg_fort[HOME]-1;
        // The Marble Gargoyle needs two free squares in one column.
        duke.leadership_base=3-duke.leadership();
        if(!(sg_take_mask(ep,duke)&bit(2)) || !sg_take(ep,duke,2) ||
           duke.load!=2 || !(duke.large()&bit(2))) return 92;
        if(!sg_take(ep,duke,3) || duke.vacant()!=0 || sg_take_mask(ep,duke) ||
           !lane(ep.health(g),0) || !ep.exists(g)) return 93;
    }
    if(test==17) {
        int home=sg_ftreasure[SG_HOME];
        if(home<0 || !(ep.got_fort&bit(SG_HOME)) || ep.m[M_loot]) return 94;
        sg_collect_post(ep,SG_HOME,SG_DUKE);
        for(int k=0;k<24;k++) {
            int n=sg_loot[26*home+2+k];
            for(int j=0;j<SG_HEIRLOOMS;j++) n+=sg_loot[26*sg_heirlooms[2*j]+2+k];
            if(duke.count(k)!=n) return 95;
        }
        int f=SG_HOME==0?1:0,item=sg_ftreasure[f];
        if(item<0 || ep.owner(f)==1) return 96;
        int i=SG_PARTIES>1?1:0,g=sg_control[i];
        ep.side[g]=1;ep.place(g,sg_fgate[f]);
        int k=0;
        while(k<24 && !sg_loot[26*item+2+k]) ++k;
        if(k==24) return 99; // actually exercise a stocked potion slot
        int before=duke.count(k),n=ep.heroes[i].count(k),qty=sg_loot[26*item+2+k];
        sg_capture(ep,f,1,g);
        if(!(ep.got_fort&bit(f)) || ep.m[M_loot]!=1 ||
           ep.heroes[i].count(k)!=n+qty || (i && duke.count(k)!=before)) return 97;
        ep.side[SG_FIELDS+f]=2;
        sg_capture(ep,f,1,SG_DUKE);
        if(ep.m[M_loot]!=1 || ep.heroes[i].count(k)!=n+qty ||
           (i && duke.count(k)!=before)) return 98;
    }
    if(test==18) {
        int inherited=duke.skills,level=duke.level();
        int pending=max(0,level-__popc(inherited));
        if(duke.skill_level()!=level-pending || ep.m[M_skill_picks]) return 100;
        int xp=duke.exp(duke.leader);
        sg_opening_skills<false>(ep,agent,r);
        if(duke.skill_level()!=level || ep.m[M_skill_picks]!=pending ||
           (duke.skills&inherited)!=inherited || __popc(duke.skills^inherited)!=pending ||
           duke.level()!=level || duke.exp(duke.leader)!=xp) return 101;
        int skills=duke.skills;
        sg_opening_skills<false>(ep,agent,r);
        if(duke.skills!=skills || ep.m[M_skill_picks]!=pending) return 102;
        for(int i=1;i<SG_PARTIES;i++)
            if(ep.heroes[i].skill_level()!=ep.heroes[i].level()) return 103;
    }
    if(test==19) {
        u32 ledger[3]={};
        ep.duke_rewards=ledger;ep.reward_stride=1;ep.moves=1;
        int j=duke.leader,k=duke.id(j),limit=unit_threshold[k],level=duke.level();
        if(ep.m[M_duke_xp_gained] || ep.m[M_duke_level_gains]) return 104;
        duke.set_xp(j,limit-13);
        grant_xp(duke,ep,j,5,false,false,false);
        if(ledger[0]!=5 || duke.exp(j)!=limit-8 || ep.m[M_duke_xp_gained]!=5) return 105;
        ep.tactics=1;
        grant_xp(duke,ep,j,20,true,false,false);
        grant_xp(duke,ep,j,20,true,false,false);
        if(ledger[1]!=7 || duke.exp(j)!=limit-1) return 106;
        ep.tactics=2;
        grant_xp(duke,ep,j,50,false,false,false);
        if(ledger[2]!=1+24*ep.duke_unit() || duke.exp(j)!=0 || duke.level()!=level+1 ||
           ep.m[M_duke_xp_gained]!=13 || ep.m[M_duke_level_gains]!=1) return 107;
        ep.duke_credit(duke,(j+1)%6,10,1,1);
        ep.defending=true;ep.duke_credit(duke,j,10,1,1);ep.defending=false;
        if(SG_PARTIES>1) ep.duke_credit(ep.heroes[1],ep.heroes[1].leader,10,1,1);
        if(ledger[2]!=1+24*ep.duke_unit() || ep.m[M_duke_training_xp]) return 108;
        for(int tile=0;tile<NCELLS;tile++) if(trainer_access[tile]) {
            ep.pos=tile;duke.gold=9999;
            int amount=lesson_amount(duke,j);
            if(amount && (!lesson(duke,ep,j) || ledger[2]!=1+24*ep.duke_unit()+amount ||
                ep.m[M_duke_training_xp]!=amount || ep.m[M_duke_xp_gained]!=13+amount)) return 109;
            break;
        }
    }
    if(test==20) {
        u32 ledger[2]={};
        ep.duke_rewards=ledger;ep.reward_stride=1;ep.moves=1;
        if(ep.m[M_duke_leadership_gains]) return 110;
        duke.skills&=~(SK_LEADERSHIP|(7<<24));
        take_skill(duke,ep,first(SK_LEADERSHIP),ep.mp[0]);
        if(ledger[0]!=8*ep.duke_unit() || duke.leadership()!=1) return 111;
        ++ep.moves;
        take_skill(duke,ep,first(SK_LEADERSHIP),ep.mp[0]);
        if(ledger[1]!=8*ep.duke_unit() || duke.leadership()!=2 || ep.m[M_duke_leadership_gains]!=2) return 112;
    }
    if(test==21) {
        int boost=decisions[STATES];
        if(sg_growth_boost[0]!=boost) return 116;
        ep.clear=1;
        if(ep.duke_reward(0,true)!=0) return 113;  // no credit for the inherited Duke
        ep.clear=0;
        u32 ledger[2]={};
        ep.duke_rewards=ledger;ep.reward_stride=1;ep.moves=1;
        ep.duke_credit(duke,duke.leader,37,0,0);
        ++ep.moves;
        ep.duke_credit(duke,duke.leader,11,1,1);
        float early=boost?4.625f:1.15625f,last=boost?33.375f:32.34375f;
#ifdef TOWN_FOCUS
        if(boost) {early=37.f/128;last=32.f+11.f/128;}
#endif // TOWN_FOCUS
        if(ep.duke_reward(ledger[0],false)!=early || ep.duke_reward(ledger[1],true)!=last) return 114;
        ep.clear=1;
        if(ep.duke_reward(ledger[0],false)!=early || ep.duke_reward(ledger[1],true)!=last+48*boost) return 115;
    }
    if(test==22) return sg_check_rod(ep);
    if(test>=23 && test<=25) return sg_check_assault(ep,agent,r,test-23);
    if(test==26) return sg_check_planters(ep,agent,r);
    return ep.m[M_illegal] || ep.m[M_inert_overflow]?36:0;
}
EXPORT void saga_check(int *out,const int *decisions) {
    int t=threadIdx.x;
    Random r(t,42);
    Episode ep;
    sg_start_game(ep);
    out[t]=sg_probe(ep,t,decisions,r);
}
// Resolve a real battle at a real gate, without relying on route selection.
// 0: two personal attacks. 1/2: summon, then enter a town/capital.
SG_FN int sg_check_assault(Episode &ep,Agent &agent,Random &r,int mode) {
    Party &p=ep.heroes[0];
    int f=SG_MISSION==5?sg_opening[0]:SG_CAPS;
    if(mode==2) {
        // The Empire's capital in S104 starts behind a mountain barrier.
        for(f=0;f<SG_CAPS;f++) if(f!=SG_HOME && ep.walk(sg_fgate[f])) break;
        if(f==SG_CAPS) return 125;
    }
    int g=SG_FIELDS+f,tile=sg_fgate[f],&mp=ep.mp[0];
    ep.enabled=0; // keep unrelated story triggers out of this battle
    if(ep.field(tile)>=0) ep.place(ep.field(tile),-1);
    int from=-1,dir=-1;
    for(int j=0;j<8;j++) {
        int x=tile-delta[j];
        if((ep.walk(x)&bit(j)) && ep.field(x)<0 && !sg_fort[x]) {from=x;dir=j;break;}
    }
    if(dir<0) return 125;
    ep.inert[g>>6]&=~flag64(g&63);
    #pragma unroll 1
    for(int attempt=0;attempt<(mode?1:2);attempt++) {
        ep.side[g]=2;ep.sync_posts();
        ep.place(g,tile);
        ep.troops[g]=offer[0];ep.formation_bits[g]=1;
        ep.army_xp[6*g]=9;ep.set_health(g,1);
        if(mode) {
            int far=-1,spells=BOOK_SUMMON&CAN_STUDY;
            for(int x=0;x<NCELLS;x++) if(ep.walk(x) && ep.field(x)<0 && sg_gap(x,tile)==2) {
                far=x;break;
            }
            if(far<0 || !spells) return 126;
            ep.place(SG_DUKE,far);sg_look(ep,0);
            ep.learned=spells&-spells;
            for(int k=0;k<5;k++) ep.mana[k]=9999;
            int before=mp;
            if(!ep.visible(g) || sg_engage<false>(ep,agent,r,g,false,true)!=1 ||
               ep.m[M_spell_casts]!=1 || ep.m[M_summon_wins]!=1 || mp!=before || ep.pos!=far) return 127;
            if(ep.owner(f)!=2 || (ep.got_fort&bit(f)) || ep.m[M_city_captures] ||
               ep.exists(g) || ep.ahead(tile,1)>=0 || ep.roster(g) || ep.health(g) ||
               ep.formation(g) || ep.army_xp[6*g]) return 128;
        }
        ep.place(SG_DUKE,from);sg_look(ep,0);
        if(!mode) {
            p.set_xp(p.leader,0);
            int full=p.moves();
            mp=attempt?1:full;
            int expected=max(0,mp-(full+1)/2);
            if(!(sg_direct(ep,p,mp)&bit(dir))) return 129;
            if(sg_step<false>(ep,p,agent,r,tile) || ep.pos!=from || ep.m[M_walks] ||
               ep.m[M_walk_mp] || mp!=expected+p.moves()-full) return 130;
        } else {
            int cost=sg_stride(p,ep.enchantments,tile);
            mp=cost-1;
            if((sg_direct(ep,p,mp)&bit(dir)) || sg_step<false>(ep,p,agent,r,tile) ||
               ep.pos!=from || ep.owner(f)!=2 || ep.m[M_city_captures]) return 131;
            mp=cost;
            if(!(sg_direct(ep,p,mp)&bit(dir)) || !sg_step<false>(ep,p,agent,r,tile) ||
               ep.pos!=tile || ep.m[M_walks]!=1 || ep.m[M_walk_mp]!=cost) return 132;
        }
        if(ep.owner(f)!=1 || !(ep.got_fort&bit(f)) || ep.exists(g) ||
           ep.m[M_city_captures]!=attempt+1 || ep.m[M_illegal] || ep.m[M_inert_overflow]) return 133;
    }
    return 0;
}
