"""Focused S143 checks for the campaign tables, real CUDA rules and saved replays."""
import argparse
from collections import deque
from pathlib import Path

import numpy as np

import march
import replay80
import train
import wild_map as board
from cuda_driver import Cuda


def board_checks():
    s=board.SCENARIO
    assert s["display_name"]=="Дикие горы" and board.HOME==(7,20)
    assert board.CITIES[board.OBJECTIVE].gate==(68,66) and board.GUARDS[board.OBJECTIVE]==(5,74)
    assert (len(board.EVENTS),len(board.MOBILE),len(board.ENEMIES),board.DORMANT[0])==(40,40,190,164)
    assert board.MOBILE==tuple(sorted(board.MOBILE))
    assert board.NEUTRAL_IDS==set(range(164))-{0,7}
    assert board.NEUTRAL_GRACE==5 and board.NEUTRAL_DAILY_CAP==3
    assert tuple(s["reference_enemy_ids"][board.RUIN_FIRST:164])==tuple(d["source_id"] for d in board.RUINS)
    assert board.ID[board.DEFENDER]==board.UNITS[board.ID[board.DEFENDER]].base
    assert (board.ALLEMON,board.GUMTIK)==(175,176)
    assert board.UNITS[board.ENEMIES[176][1][0]].hp==1100
    assert len(board.SOURCES)==68 and len(board.CHESTS)==71 and len(board.MINES)==17
    assert len(march.MAGIC.rows)==32 and set(board.SPELLS)<=set(r["id"] for r in march.MAGIC.rows)
    assert march.MAGIC.allowed.bit_count()==15 and march.MAGIC.trade.bit_count()==17
    assert march.STATES*9<=1<<20
    legal=march.action_mask()
    assert legal.any(axis=1).all() and not legal[march.LANDMARK:march.LANDMARK+2048,8].any()
    assert legal[4096+1,1] and legal[4096+32,6] and not legal[4096+32,1]
    assert legal[5120+2,2] and not legal[5120+2,1]
    menus=march.LANDMARK+6144+5*256
    for mask in range(1,64):
        np.testing.assert_array_equal(legal[menus+64+mask],[(1+2*mask)>>k&1 for k in range(9)])
    for mask in range(1,8):
        np.testing.assert_array_equal(legal[menus+128+mask],[(1+2*mask)>>k&1 for k in range(9)])
    for mask in range(1,512):
        np.testing.assert_array_equal(legal[3584+mask],[mask>>k&1 for k in range(9)])
    for phase in range(4):
        start=march.GOAL+2048*phase
        route=legal[start:start+2048] @ (1<<np.arange(9))
        np.testing.assert_array_equal(route[:1792],479+32*(np.arange(1792)%2))
        np.testing.assert_array_equal(route[1792:],257+2*(np.arange(256)%128))
    for key in board.MERCENARIES:
        j=board.ID[key]
        for lv in range(board.UNITS[j].level,100):
            assert j and board.UNITS[j].level==lv and board.UNITS[j].key==key and board.TRAINING_PRICES[j]>0
            j=board.NEXT_RANK[j]
        assert not j
    # Independent eight-way BFS, including the two additional training sites.
    blocked=set(map(tuple,s["obstacles"]))|{tuple(m["position"]) for m in board.MINES}
    for site in (*board.RUINS,*board.SHOPS):
        y,x=site["position"]
        blocked.update((y+dy,x+dx) for dy in range(3) for dx in range(3))
    bfs={board.HOME:0}
    queue=deque(bfs)
    while queue:
        y,x=queue.popleft()
        for dy,dx in board.MOVES:
            p=(y+dy,x+dx)
            if p not in blocked and p not in bfs and all(0<a<board.WIDTH-1 for a in p):
                bfs[p]=1+bfs[y,x]
                queue.append(p)
    geo=board.geography()
    home=board.cell(board.HOME)
    expected=np.full(board.N,255,np.uint8)
    for p,d in bfs.items():
        expected[board.cell(p)]=d
    np.testing.assert_array_equal(expected,geo["salt_hops"][home])
    walk=expected<255
    ix=geo["wild_tile"][walk]
    np.testing.assert_array_equal(np.sort(ix),np.arange(len(bfs)))
    np.testing.assert_array_equal(legal[ix] @ (1<<np.arange(9)),geo["salt_movable"][walk])
    assert bfs[board.CITIES[board.OBJECTIVE].gate]==70
    if march.WILD_ROUTES:
        # All returns must reach their endpoint, even from a city. No route
        # may loop or require walking through any other foreign settlement.
        paths=board.route_buffers()
        forts=[board.cell(p) for p in board.FORTS]
        offsets=np.array([dy*board.WIDTH+dx for dy,dx in board.MOVES])
        for gate in [home,*forts[:-1]]:
            dist=paths["nav_safe_dist"][gate]
            assert (dist[walk]<255).all()
            starts=np.flatnonzero(walk & (dist!=0))
            dirs=paths["nav_safe_next"][gate,starts]
            assert (dirs<8).all() and (geo["salt_movable"][starts] & (1<<dirs)).all()
            to=starts+offsets[dirs]
            assert (dist[to]+1==dist[starts]).all()
            assert not np.isin(to[to!=gate],forts).any()
    assert all(geo["salt_routes"][:,home]<255)
    assert set(geo["salt_shop"])==set(range(7))
    program=board.program()
    assert program["wild_cond"].shape==(45,4) and program["wild_effect"].shape==(57,5)
    assert all(expected[k]<255 for k in program["wild_spawn"])
    assert all(b<0 or expected[b]<255 for op,_,b,_,_ in program["wild_effect"] if op in (1,2))
    print("S143 source, all reachable cells, shops, orders, stock and masks OK",flush=True)


PROBE=r"""
#ifdef WILD_NEUTRAL_GAP
EXPORT void neutral_probe(int *result) {
    int *out=result+20*threadIdx.x;
    Party p;
    Episode ep;
    wild_begin(p,ep);
    int sum=0;
    for(;ep.nights<5;ep.nights++) sum+=wild_neutral_cost(ep);
    out[0]=!sum && !ep.m[M_neutral_gap_episodes];
    out[1]=wild_neutral_cost(ep)==1;
    ++ep.nights;
    out[2]=wild_neutral_cost(ep)==2;
    ++ep.nights;
    out[3]=wild_neutral_cost(ep)==3;
    ++ep.nights;
    int cost=wild_neutral_cost(ep);
    out[4]=cost==3 && ep.m[M_neutral_gaps]==1 && ep.m[M_neutral_penalty_days]==4 &&
           ep.m[M_neutral_penalty]==9 && ep.m[M_longest_neutral_gap]==9;
    Agent a{nullptr,nullptr,0,nullptr,0};
    a.append(GOAL_ID,3,-4);a.reward(-256*cost);
    out[5]=(int(a.last)>>REWARD_SHIFT)==-772 && (a.last&((1u<<REWARD_SHIFT)-1u))==GOAL_ID*9+3;
    ++ep.nights;
    wild_count_neutral(p,ep,28,true);  // spell, summon, garrison
    wild_count_neutral(p,ep,0,false);wild_count_neutral(p,ep,7,false);
    out[6]=!ep.last_neutral_day && !ep.m[M_neutral_wins] && ep.m[M_duke_wins_20]==2;
    int hp=p.life(p.leader);
    p.hp.set(p.leader,0);wild_count_neutral(p,ep,28,false);
    out[7]=!ep.last_neutral_day && wild_neutral_cost(ep)==3;
    p.hp.set(p.leader,hp);
    ++ep.nights;
    wild_order(ep,salt_mobile_index[71],HOME);
    wild_count_neutral(p,ep,71,false);
    ep.stationary.toggle(164); // even an unordered spawned template cannot qualify
    wild_count_neutral(p,ep,164,false);
    out[8]=!ep.last_neutral_day && !ep.m[M_neutral_wins];
    int mp=10;
    Random r(threadIdx.x,2927);
    wild_victory(28,p,ep,r,mp,false);
    out[9]=ep.last_neutral_day==11 && !wild_neutral_cost(ep) && ep.m[M_neutral_wins]==1;
    wild_victory(28,p,ep,r,mp,false);
    out[10]=ep.m[M_neutral_wins]==1; // repeated signal for an already cleared tile
    ep.nights=15;
    out[11]=!wild_neutral_cost(ep);
    ++ep.nights;
    out[12]=wild_neutral_cost(ep)==1 && ep.m[M_neutral_gaps]==2;
    ep.nights=19;
    wild_count_neutral(p,ep,RUIN_FIRST,false);
    out[13]=ep.last_neutral_day==20 && ep.m[M_neutral_wins_20]==2;
    ++ep.nights;
    wild_count_neutral(p,ep,1,false);
    out[14]=ep.last_neutral_day==21 && ep.m[M_neutral_wins]==3 && ep.m[M_neutral_wins_20]==2;
    ep.nights=42;ep.m[M_shornhelm]=1;
    out[15]=!wild_neutral_cost(ep);
    ep.m[M_shornhelm]=0;ep.stationary=Sites{};
    ep.stationary.toggle(7);
    out[16]=!wild_neutral_cost(ep) && ep.m[M_neutral_gap_episodes]==1;
}
#endif
#ifdef WILD_DEFENSE
EXPORT void defense_probe(int *result) {
    int *out=result+20*threadIdx.x;
    Party p;
    Episode ep;
    wild_begin(p,ep);
    NavTrial view;
    fort_describe(view,p,ep,N_TOWNS,-1,2);
    out[0]=!view.options[0] && !view.options[1] && !(view.options[2]&255) &&
           (view.party&255)==255 && (view.options[3+SALT_SLOT]&255)==255;
    int g=188,i=salt_mobile_index[g];
    ep.remaining.toggle(g);
    ep.set_health(g,enemy_health[g]);
    ep.mobile[i]=city_gate[SHORNHELM];
    wild_order(ep,i,HOME);
    fort_describe(view,p,ep,N_TOWNS,-1,2);
    int eta=(view.options[2]>>8)&255;
    out[1]=(view.options[2]&255)==g+1 && eta>1 && eta<255 &&
           view.options[1]==fort_pack(126,84,42,0) && ((view.options[0]>>8)&255)==255;
    ep.defenders[N_TOWNS].hp.set(SALT_SLOT,95);
    ep.set_health(g,put(ep.health(g),0,0,10));
    fort_describe(view,p,ep,N_TOWNS,-1,2);
    out[2]=(view.party&255)==127 && (view.options[3+SALT_SLOT]&255)==127 &&
           ((view.options[0]>>8)&255)<255 && view.options[1]==fort_pack(84,84,42,0);
    fort_describe(view,p,ep,0,-1,0);
    out[3]=!view.options[0] && !(view.options[2]&255) && !view.party;
    // Test the forecast against actual day-by-day movement on mixed terrain.
    ep.pos=-1;
    int turns=0;
    while(turns<32 && ep.mobile[i]!=HOME) {
        int steps=0;
        ep.mobile[i]=wild_destination(ep,i,steps);
        ++turns;
    }
    out[4]=turns==eta && ep.mobile[i]==HOME;
    ep.mobile[i]=HOME;
    fort_describe(view,p,ep,N_TOWNS,g,0);
    out[5]=((view.options[2]>>8)&255)==1 && (view.options[0]>>24)==255;
    wild_order(ep,i,-1);
    fort_describe(view,p,ep,N_TOWNS,-1,0);
    out[6]=!view.options[0] && !view.options[1] && !(view.options[2]&255);
    wild_order(ep,i,city_gate[0]);
    fort_describe(view,p,ep,0,-1,0);
    out[7]=(view.options[2]&255)==g+1 && ((view.options[2]>>8)&255)<255;
    ep.moves=9;ep.tactics=3;
    int hp=p.life(p.leader);
    p.hp.set(p.leader,0);
    wild_approach(ep,p,4);
    out[8]=!ep.approach_step[0] && !ep.m[M_approach_21];
    p.hp.set(p.leader,hp);
    wild_approach(ep,p,22);
    out[9]=!ep.approach_step[0];
    wild_approach(ep,p,21);
    out[10]=ep.approach_step[0]==12 && !ep.approach_step[1];
    ep.moves=10;
    wild_approach(ep,p,15);
    out[11]=ep.approach_step[0]==12 && ep.approach_step[1]==13 &&
            ep.approach_step[2]==13 && !ep.approach_step[3];
    ep.moves=16;
    wild_approach(ep,p,25);wild_approach(ep,p,5);
    ++ep.moves;
    wild_approach(ep,p,1);
    int sum=0;
    for(int j=0;j<WILD_MARKS;j++) sum+=ep.m[M_approach_21+j]*wild_bonus[j];
    out[12]=ep.approach_step[0]==12 && ep.approach_step[1]==13 && ep.approach_step[2]==13 &&
            ep.approach_step[3]==19 && ep.approach_step[4]==19 && sum==47;
}
#endif
EXPORT void nav_probe(int *result,const int *policy,u32 *path) {
    int t=threadIdx.x;
    Random r(t,282716);
    Agent agent{nullptr,policy,1,path+t,32};
    Party p;
    Episode ep;
    wild_begin(p,ep);
    ep.pos=29*SALT_SIZE+10;
    // Recorded failure on the way home, outside hostile Farran.
    int at=ep.pos,mp=1;
    int *out=result+t*20;
    out[0]=at+delta[nav_direction(p,HOME,at)]==city_gate[0];
    NavTrial healthy,dead;
    nav_describe(healthy,p,ep,3328+255,-1,0);
    p.hp.set(p.leader,0);
    nav_describe(dead,p,ep,3584+bit(N_TOWNS),-1,0);
    out[1]=healthy.party!=dead.party && (dead.options[N_TOWNS]&255)==23;
    out[2]=(healthy.options[1]&255)==1 && ((healthy.options[1]>>16)&255)>0;
    out[3]=(healthy.options[2]&255)>1 && (healthy.options[1]!=healthy.options[2]);
    out[4]=at+delta[nav_direction(p,HOME,at)]==29*SALT_SIZE+11;
    ep.stationary=Sites{};
    wild_route<true>(p,agent,r,ep,mp);
    out[5]=ep.pos==29*SALT_SIZE+11 && ep.m[M_return_detours]==1 && !ep.m[M_return_blocked];
    out[6]=!ep.owned(0) && !p.alive() && nav_distance(p,HOME,ep.pos)==22;
}

EXPORT void wild_probe(int *result,const int *policy,u32 *path) {
    int t=threadIdx.x;
    Random r(t,282716);
    Agent agent{nullptr,policy,1,path+t,32};
    Party p;
    Episode ep;
    wild_begin(p,ep);
    int mp=p.moves();
    int *out=result+t*20;
    out[0]=ep.m[M_wild_start] && p.capacity()==3 && p.gold==250 && ep.mana[0]==75 &&
        p.count(1)==3 && p.count(3)==5 && ep.remaining.size()==164 &&
        !ep.remaining.has(164) && ep.remaining.has(163) && lane(ep.health(GUMTIK),1)==1100;
    out[1]=!ep.orders && !ep.fired && !ep.pending && ep.defenders[N_TOWNS].load==1 &&
        ep.defenders[N_TOWNS].life(4)==190 && ep.land.mines()==6 && !ep.baroness;
    if(t<5) {
        p.gold=299;
        out[2]=!wild_rod_mask(p,ep) && !wild_rod(p,ep,0);
        p.gold=450;
        out[3]=wild_rod(p,ep,0) && !wild_rod(p,ep,0) && !wild_rod_mask(p,ep);
        int k=wild_guard[t],mine=wild_source[t],old=ep.land.area;
        wild_victory(k,p,ep,r,mp,true);
        out[4]=wild_rod_mask(p,ep)==bit(t+1) && wild_rod(p,ep,t+1) && !p.gold;
        p.gold=300;
        out[5]=!(wild_rod_mask(p,ep)&bit(t+1)) && !wild_rod(p,ep,t+1) &&
            (ep.land.mines()&bit(mine)) && ep.land.area==old && !(ep.land.resources&bit(mine));
        ep.advance_land(p);
        out[6]=ep.m[M_rod_income]==MINE_INCOME && ep.m[M_rod_count]==1 && ep.m[M_rod_cost]==450;
        for(int j=1;j<=5;j++) if(salt_mine_group[j]&bit(mine))
            out[7]=ep.mana[j-1]>=salt_mana[j-1]+capital_income[j]+MINE_INCOME;
    } else if(t<12) {
        int i=salt_mobile_index[133];
        wild_order(ep,i,HOME);
        out[2]=wild_attacker(ep)<0;
        ep.mobile[i]=HOME+SALT_SIZE+1; // (8,21), the SE entrance
        p.gold=199;
        out[3]=wild_attacker(ep)==133 && !wild_can_poison(p,ep,133);
        p.gold=200;
        u64 prev=ep.health(133);
        out[4]=wild_poison(p,ep,r,133) && ep.attempts==1 && !p.gold && ep.m[M_thief_recruits]==1;
        out[5]=ep.thief?(lane(ep.health(133),0)==lane(prev,0)*4/5 && ep.health(133)!=prev):
                          ep.health(133)==prev;
        out[8]=ep.thief;
        if(ep.thief) wild_poison(p,ep,r,133);
        p.gold=200;
        out[6]=!wild_can_poison(p,ep,133);
        p.gold=201;
        out[7]=wild_poison(p,ep,r,133) && p.gold==1 && ep.attempts==1 && ep.m[M_thief_recruits]==2;
        ep.thief=true;
        ep.attempts=2;
        ep.pos=city_gate[0];
        ep.cursed[133>>6]|=flag64(133&63);
        ep.debuffs[133]=bit(3);
        wild_night(p,ep,r,mp);
        out[9]=ep.pending_fort==flag64(i) && ep.curse(133)==bit(3) && wild_free_thief(ep);
    } else if(t<20) {
        int site=t-12;
        p.gold=5000;
        out[2]=!wild_enlist(p,ep,site,0) && !wild_transfer(p,ep,site,0,false) &&
               !wild_transfer(p,ep,N_TOWNS,p.leader,false) && !wild_transfer(p,ep,N_TOWNS,4,true);
        p.place(0,offer[0],77,31,P_HIGHFATHER|P_PROTECTION);
        out[3]=wild_transfer(p,ep,N_TOWNS,0,false) && p.load==1 && ep.defenders[N_TOWNS].load==2 &&
               ep.defenders[N_TOWNS].buffs(0)==P_HIGHFATHER;
        ep.captured|=bit(site);
        out[4]=!wild_transfer(p,ep,site,4,false) && wild_transfer(p,ep,N_TOWNS,0,true) &&
               p.life(0)==77 && p.exp(0)==31 && p.buffs(0)==P_HIGHFATHER && !wild_swap(p,ep,N_TOWNS,4,0);
        ep.pos=city_gate[site];
        out[5]=!wild_transfer(p,ep,N_TOWNS,0,false) && wild_transfer(p,ep,site,0,false) &&
               ep.defenders[site].life(0)==77 && ep.defenders[site].exp(0)==31;
        Party &def=ep.defenders[site];
        out[6]=!wild_restore(p,ep,site,0);
        ep.temple=true;
        def.hp.set(0,0);
        out[7]=wild_restore(p,ep,site,0) && def.life(0)==1 &&
               wild_restore(p,ep,site,0) && def.life(0)==def.maximum(0);
        out[8]=wild_transfer(p,ep,site,0,true) && p.exp(0)==31 && p.buffs(0)==P_HIGHFATHER;
        ep.pos=HOME;
        for(int j=0;j<6;j++) wild_enlist(p,ep,site,j<3?0:1);
        out[9]=def.load==ep.capacity(site) && !wild_recruits(p,ep,site);
        wild_fall(p,ep,site,133);
        out[10]=!ep.lost && !ep.owned(site) && !def.load && !def.occupied() && !wild_recruits(p,ep,site);
    } else if(t<24) {
        wild_victory(5,p,ep,r,mp,false);
        out[2]=!ep.owned(SHORNHELM) && !ep.remaining.has(ALLEMON);
        wild_victory(74,p,ep,r,mp,false);
        out[3]=ep.owned(SHORNHELM) && ep.remaining.has(ALLEMON) && ep.remaining.has(GUMTIK) &&
            !wild_goal(ep) && ep.destination[salt_mobile_index[ALLEMON]]==HOME &&
            ep.destination[salt_mobile_index[GUMTIK]]==city_gate[SHORNHELM];
        wild_victory(t&1?ALLEMON:GUMTIK,p,ep,r,mp,true);
        out[4]=!wild_goal(ep);
        if(t>=22) wild_fall(p,ep,SHORNHELM,133);
        wild_victory(t&1?GUMTIK:ALLEMON,p,ep,r,mp,true);
        out[5]=wild_goal(ep)==(t<22);
        if(t>=22) wild_capture(p,ep,r,SHORNHELM,mp);
        out[6]=wild_goal(ep) && ep.m[M_town_captures]==1 && ep.m[M_trigger_0+22]==1 &&
               !ep.m[M_gear_failures] && ep.m[M_trigger_0+23]==0;
    } else if(t==24) {
        for(int d=2;d<=5;d++) wild_night(p,ep,r,mp);
        out[2]=!ep.remaining.has(164);
        wild_night(p,ep,r,mp);
        out[3]=ep.remaining.has(164) && ep.m[M_trigger_0]==1 && ep.m[M_spawned]==1;
        int i=salt_mobile_index[164],previous=ep.mobile[i];
        wild_night(p,ep,r,mp);
        out[4]=ep.mobile[i]!=previous;
        ep.nights=11;
        wild_events(p,ep,r,WILD_CALENDAR,ep.pos);
        out[5]=ep.m[M_spawned]==1;
        wild_victory(164,p,ep,r,mp,true);
        ep.nights=17;
        wild_events(p,ep,r,WILD_CALENDAR,ep.pos);
        out[6]=ep.m[M_spawned]==2 && ep.remaining.has(164) && ep.health(164)==enemy_health[164];
        ep.mobile[i]=ep.destination[i];
        wild_events(p,ep,r,WILD_ARMY,ep.pos);
        out[7]=!(ep.enabled&1) && (ep.orders&flag64(salt_mobile_index[133]));
    } else if(t==25) {
        ep.nights=24;
        wild_events(p,ep,r,WILD_CALENDAR,ep.pos);
        out[2]=!(ep.enabled&1) && ep.m[M_trigger_0+2]==1 && (ep.enabled&flag64(17)) &&
               (ep.enabled&flag64(18)) && ep.destination[salt_mobile_index[136]]==HOME;
        ep.land.area=622;
        wild_events(p,ep,r,WILD_LAND,ep.pos);
        out[3]=!ep.remaining.has(166);
        ep.land.area=623;
        wild_events(p,ep,r,WILD_LAND,ep.pos);
        out[4]=ep.remaining.has(166);
        wild_victory(RUIN_FIRST+9,p,ep,r,mp,false);
        out[5]=!ep.remaining.has(170);
        wild_victory(RUIN_FIRST+10,p,ep,r,mp,false);
        out[6]=ep.remaining.has(170) && !(ep.enabled&flag64(18));
        ep.nights=54;
        wild_events(p,ep,r,WILD_CALENDAR,ep.pos);
        out[7]=ep.remaining.has(172) && ep.remaining.has(173);
    } else if(t==26) {
        p.gold=25000;
        out[2]=wild_buy(p,ep,0,4,mp) && !wild_buy(p,ep,0,4,mp) && wild_buy(p,ep,1,4,mp);
        out[3]=wild_buy(p,ep,2,12,mp) && !wild_buy(p,ep,3,5,mp) && wild_buy(p,ep,3,3,mp) &&
               (ep.learned&(1u<<31)) && ep.m[M_tower_buys]==2;
        out[4]=wild_buy(p,ep,4,1,mp) && !wild_buy(p,ep,4,1,mp) && p.load==3;
        out[5]=!ep.m[M_gear_failures] && ep.m[M_gear_found]==2;
        ep.pos=salt_chest[70];
        wild_pickup(p,ep,mp);
        out[6]=!ep.bag_open(70);
        wild_victory(0,p,ep,r,mp,false);
        wild_victory(7,p,ep,r,mp,false);
        wild_pickup(p,ep,mp);
        out[7]=ep.bag_open(70) && ep.m[M_enemy_capital];
        u64 original=p.inv;
        int kinds=p.carried;
        for(int i=0;i<70;i++) for(int j=0;j<4;j++) p.receive(j);
        out[11]=true;
        for(int j=0;j<4;j++) out[11]&=p.count(j)==70+((original>>(4*j))&15);
        for(int i=0;i<70;i++) for(int j=0;j<4;j++) p.consume(j);
        out[12]=original==p.inv && kinds==p.carried;
    } else if(t==27) {
        p.gold=6000;
        p.skills|=SK_LEADERSHIP;
        p.place(4,0,0);
        --p.load;
        out[2]=wild_buy(p,ep,4,0,mp);
        int slot=first(p.large());
        out[3]=slot>=0 && wild_transfer(p,ep,N_TOWNS,slot,false);
        int big=first(ep.defenders[N_TOWNS].large());
        out[4]=big>=0 && ep.defenders[N_TOWNS].load==3 && !wild_swap(p,ep,N_TOWNS,big,1);
        out[5]=big>=0 && wild_transfer(p,ep,N_TOWNS,big,true) && p.load==3;
        slot=first(p.large());
        int k=p.id(slot);
        grant_xp(p,ep,slot,unit_threshold[k],false,false,false);
        out[11]=p.id(slot)==next_rank[k] && p.id(slot)>1023 && unit_hp[p.id(slot)]==660;
        out[12]=wild_transfer(p,ep,N_TOWNS,slot,false) &&
                wild_transfer(p,ep,N_TOWNS,first(ep.defenders[N_TOWNS].large()),true) &&
                p.id(first(p.large()))==next_rank[k];
        ep.pos=43*SALT_SIZE+36;
        wild_events(p,ep,r,WILD_ENTRY,ep.pos);
        out[6]=ep.m[M_map_spell_hits]==0;
        for(int j=0;j<20 && !ep.m[M_map_spell_hits];j++) wild_events(p,ep,r,WILD_ENTRY,HOME);
        out[7]=ep.m[M_map_spell_hits]==1 && ep.m[M_map_spell_damage]>0;
    } else {
        bool home=t<30;
        int site=home?N_TOWNS:0;
        int i=salt_mobile_index[133];
        p.gold=1000;
        ep.captured=bit(0);
        wild_enlist(p,ep,site,0);
        int gate=home?HOME:city_gate[0];
        ep.pos=t==29?HOME:city_gate[2];
        wild_order(ep,i,gate);
        ep.mobile[i]=gate;
        // A single wounded enemy and a full army respectively exercise
        // successful defense and a garrison defeat without scripting moves.
        if(t!=31) ep.set_health(133,1);
        if(t==31) ep.defenders[0].hp.set(0,1);
        wild_advance(p,ep);
        out[2]=bool(ep.pending)==(t==29) && bool(ep.pending_fort)==(t!=29);
        int enemy=wild_next_defense(p,ep);
        out[3]=enemy==133 && ep.defending==(t!=29) && ep.defender_armor==(home?50:25);
        int before=p.hp.lo,at=ep.pos;
        if(enemy>=0) wild_battle<true>(enemy,0,true,p,agent,r,ep,mp);
        out[4]=!ep.lost && !ep.defending && ep.pos==at && (t==29 || int(p.hp.lo)==before);
        out[5]=t==31?(!ep.owned(0) && ep.m[M_town_falls]==1):!ep.remaining.has(133);
        out[6]=t==29?ep.m[M_party_defense_wins]==1:
               t==31?ep.m[M_garrison_battles]==1:ep.m[M_garrison_decisions]>0;
        wild_fall(p,ep,N_TOWNS,136);
        out[7]=ep.lost && ep.m[M_capital_losses];
    }
}
"""


def device_checks():
    files=("agent.cuh",*march.HEADERS,march.SOURCE)
    body=march.policy_source("\n".join((train.ROOT/name).read_text(encoding="utf-8") for name in files))
    gpu=Cuda()
    try:
        p=train.parse(["--arena","march"])
        gpu.build(march.tables()+body+PROBE,[f"-DREST_HP={p.rest_hp}",f"-DCAST_HP={p.cast_hp}"])
        march.upload(gpu)
        # A fixed legal policy for deterministic battle fixtures only.
        policy=gpu.upload(march.action_mask().argmax(axis=1).astype(np.int32))
        out=gpu.alloc(32*20*4)
        path=gpu.alloc(32*2*march.LIMIT*4)
        run=gpu.prepare("wild_probe",1,32,out,policy,path)
        def sample():
            gpu.clear(out,32*20*4)
            run()
            return gpu.download(out,(32,20))
        rows=sample()
        np.testing.assert_array_equal(rows,sample())
        problems=[]
        for i,row in enumerate(rows):
            check=range(8) if i<5 or i>=24 else [*range(8),9] if i<12 else range(11) if i<20 else range(7)
            if i in (26,27):
                check=[*check,11,12]
            if any(row[j]!=1 for j in check):
                problems.append((i,[j for j in check if row[j]!=1],row.tolist()))
        assert not problems, problems
        assert set(rows[5:12,8])=={0,1}
        if march.WILD_ROUTES:
            choices=march.action_mask().argmax(axis=1).astype(np.int32)
            choices[march.GOAL:march.LANDMARK]=5
            gpu.upload(choices,policy)
            gpu.clear(out,32*20*4)
            gpu.prepare("nav_probe",1,32,out,policy,path)()
            result=gpu.download(out,(32,20))
            assert (result[:,:7]==1).all(),result[0,:7]
            print("S143 contextual candidates and fallen Duke detour around Farran OK",flush=True)
        if march.WILD_DEFENSE:
            gpu.clear(out,32*20*4)
            gpu.prepare("defense_probe",1,32,out)()
            result=gpu.download(out,(32,20))
            assert (result[:,:13]==1).all(),result[0,:13]
            print("Garrison health, active orders, enemy roles, ETA and one-time approach bonuses OK",flush=True)
        if march.WILD_NEUTRAL_GAP:
            gpu.clear(out,32*20*4)
            gpu.prepare("neutral_probe",1,32,out)()
            result=gpu.download(out,(32,20))
            assert (result[:,:17]==1).all(),result[0,:17]
            print("Neutral gap timing, cap, reward, credit, reset and completion OK",flush=True)
        print("32 CUDA fixtures, repeatability, thief, rods, events, towns, siege and victory OK",flush=True)
    finally:
        gpu.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",type=Path)
    args=parser.parse_args()
    if args.replay:
        for mode in ("sampled","greedy"):
            records=list(replay80.record(args.replay,mode,0))
            assert march.OBJECTIVE==march.WILD and len(records)==32
            print(mode, "32 episodes with identical counters, legal conditional draws and traces",
                  sum(z["stats"]["wins"] for z in records),"wins",flush=True)
        return
    march.configure_mission(march.WILD,300,5000,branch_entropy=12.,reward_scale=.025)
    board_checks()
    device_checks()


if __name__=="__main__":
    main()
