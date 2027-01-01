"""Focused S103 checks against the same March device functions as PPO.

Run on request with python -B salty_checks.py. No optimizer or search.
With --run, also validate replay of the first held-out warp in both modes.
"""
import argparse
from collections import deque
from pathlib import Path
import numpy as np

import march
import salty_map as b
from cuda_driver import Cuda
import train


def check_navigation(geo):
    """Compare S103 fast lookups to ordered neighbour and target searches."""
    # Include the isolated walkable cell, which has no outgoing directions.
    at=np.array([i for i in range(b.N) if b.walkable(*divmod(i,b.WIDTH))])
    # Verify both ordinary cells and the multi-entrance ruin/shop/goal rows.
    # Use small slices to avoid building an N x N x 8 temporary.
    for costs,offset in ((geo["salt_hops"],0),(geo["salt_routes"],b.N)):
        for start in range(0,len(costs),128):
            part=costs[start:start+128]
            dst=part[:,at]
            expected=np.where(dst==0,9,8).astype(np.uint8)
            for d,(dy,dx) in enumerate(b.MOVES):
                allowed=(geo["salt_movable"][at]&(1<<d))!=0
                closer=part[:,at+dy*b.WIDTH+dx]<dst
                expected[allowed & closer & (dst!=255) & (expected==8)]=d
            actual=geo["salt_next"][offset+start:offset+start+len(part),at]
            np.testing.assert_array_equal(actual,expected)
    camps=np.asarray([b.cell(p) for p in b.PLACES[:b.RUIN_FIRST]])
    occupied={}
    for i,pos in enumerate(camps):
        occupied.setdefault(pos,[]).append(i)
    for pos,pair in enumerate(geo["salt_at"]):
        unpacked=[g-1 for g in (int(pair)&255,int(pair)>>8) if g]
        assert unpacked==occupied.get(pos,[]), (pos,unpacked)
    for pos in at:
        expected=0
        for d,(dy,dx) in enumerate(b.MOVES):
            neighbor=pos+dy*b.WIDTH+dx
            if neighbor in occupied and not geo["salt_fort"][neighbor]:
                expected|=1<<d
        assert geo["salt_zones"][pos]==expected, pos
    distances=geo["salt_hops"][camps].T
    fields=(np.asarray(b.FORT[:b.RUIN_FIRST])<0)
    legal=fields & (distances!=0) & (distances<255)
    rng=np.random.default_rng(42)
    for probability in (0.,.05,.5,1.):
        live=rng.random(legal.shape)<probability
        expected=np.where(legal & live,distances.astype(int)*128+np.arange(len(camps)),255*128).min(axis=1)
        actual=np.full(b.N,255*128)
        for j,ranks in enumerate(geo["salt_ranks"].transpose(1,2,0)):
            chunk=live[:,32*j:32*j+32]
            bits=chunk @ np.left_shift(np.uint32(1),np.arange(chunk.shape[1],dtype=np.uint32))
            avail=bits&ranks[0]
            for mask in ranks[1:]:
                half=avail&mask
                avail=np.where(half,half,avail)
            rows,=np.nonzero(avail)
            indices=32*j+np.log2(avail[rows]).astype(int)
            actual[rows]=np.minimum(actual[rows],128*distances[rows,indices].astype(int)+indices)
        np.testing.assert_array_equal(actual,expected)
    print("S103 walkable route pairs, occupancy, control zones and nearest field armies OK",flush=True)


def check_board():
    assert b.MAP=="the_salty_dungeon" and b.WIDTH==74 and b.HEIGHT==74
    assert b.START_KEYS==("possessed","duke",None,"cultist",None,None)
    assert b.LEVELS==(1,4,0,1,0,0) and b.HP==(64,195,0,45,0,0)
    assert b.start_metadata()["garrison"]["name"]=="Ашкаэль"
    assert (len(b.ENEMIES),len(b.CITIES),len(b.CHESTS),len(b.MINES),len(b.RUINS))==(97,8,37,14,7)
    assert len(b.SHOPS)==4 and b.DRAGONS==39 and b.KEY_GUARD==95
    for g,army in enumerate(b.ENEMIES):
        for j,(k,slot) in enumerate(army):
            unit=b.UNITS[k]
            assert unit.key==b.SQUADS[g][slot]
            assert unit.level==b.SCENARIO["enemy_initial_levels"][g][slot]
            for name in ("max_hp","damage","initiative"):
                edit=b.SCENARIO["enemy_combat_stats"][g][j]
                if name in edit:
                    assert getattr(unit,"hp" if name=="max_hp" else name)==edit[name]
    geo=b.geography()
    check_navigation(geo)
    for pos in b.BARRIERS:
        assert geo["salt_movable"][b.cell(pos)]==0
    start=geo["salt_hops"][b.cell(b.HOME)]
    assert {i for i,p in enumerate(b.PLACES[:b.RUIN_FIRST]) if start[b.cell(p)]==255}=={b.PRISONER}
    assert all(start[b.cell(p)]!=255 for p in (*b.CHESTS,*b.FORTS))
    assert np.all(geo["salt_routes"][:,b.cell(b.HOME)]!=255)
    assert sum(map(len,map(b.approaches,b.RUINS)))==np.count_nonzero(geo["salt_entrance"])
    # Independent BFS, without the GPU routing tables.
    def shortest(origins,targets,blocked=()):
        q=deque((s,0) for s in origins)
        seen=set(origins)|set(blocked)
        while q:
            (y,x),d=q.popleft()
            if (y,x) in targets:
                return d
            for dy,dx in b.MOVES:
                to=(y+dy,x+dx)
                if to not in seen and b.walkable(*to):
                    seen.add(to)
                    q.append((to,d+1))
    key=b.approaches(b.RUINS[b.KEY_RUIN])
    goal=b.region(b.GATE,1)
    assert shortest([b.HOME],key)==60==geo["salt_routes"][b.KEY_RUIN,b.cell(b.HOME)]
    assert shortest(key,goal)==89==min(geo["salt_routes"][-1,b.cell(p)] for p in key)
    assert shortest(key,goal,b.region(b.PLACES[b.DRAGONS],1)) is None
    legal=march.action_mask()
    assert not legal[march.LANDMARK:march.LANDMARK+2048,8].any()
    assert legal.any(axis=1).all()
    # Direction rows without accessible neighbours keep the sole fallback.
    # Otherwise waiting is available exactly once, in the route menu.
    assert not (legal[:march.GOAL,:8].any(axis=1)&legal[:march.GOAL,8]).any()
    route=legal[march.GOAL:march.LANDMARK].reshape(128,64,9)
    for code in range(64):
        hero,army,bag,town,back,ruin=[bool(code&(1<<i)) for i in range(6)]
        assert (route[:,code]==[True,hero,army,bag,town,back,hero,ruin,True]).all()
    assert all(march.GOAL+k*2048 in march.PHASES for k in range(4))
    assert len(set(march.EXTRA_COUNTERS))==len(march.EXTRA_COUNTERS)
    print("S103 sources, placements, paths, roster and masks OK",flush=True)


PROBE=r"""
EXPORT void salt_probe(int *result,const int *policy,u64 *trace,u32 *path) {
    int t=threadIdx.x;
    Random r(t,282716);
    Agent agent{nullptr,policy+(t>=28?STATES:0),1,path+t,32};
    Party p;
    Episode ep;
    ep.trace=trace+t*32768*TRACE_WORDS;
    salt_begin(p,ep);
    int mp=p.moves();
    int *out=result+t*64;
    out[0]=ep.m[M_salt_start] && p.capacity()==4 && p.skill_level()==4 && p.gold==650 &&
           ep.mana[0]==25 && p.count(1)==2 && p.count(3)==1 && ep.reserve.occupied()==16;
    out[1]=ep.orders==SALT_SIEGE && ep.fired==2 && !ep.pending && !ep.pending_fort;
    if(t<8) {
        bool home=t<4;
        if(!home) ep.pos=61*SALT_SIZE+3;
        salt_night(p,ep,mp);
        out[2]=ep.mobile[4]==12*SALT_SIZE+17 && ep.mobile[5]==12*SALT_SIZE+17 &&
               ep.mobile[6]==HOME && ep.mobile[7]==HOME && ep.pending==(home?192:0) &&
               ep.pending_fort==(home?0:192);
        out[3]=p.gold==800 && ep.mana[0]==50 && ep.land.mines()==START_MINES;
        int original=ep.pos,hands=p.hands,held=ep.reserve.life(SALT_SLOT);
        if(!home) {
            ep.reserve.hp.set(SALT_SLOT,430);
            p.reserve(0,2);
            hands=p.hands;
        }
        Six units=p.units,hp=p.hp;
        u64 inv=p.inv,xp=p.front_xp;
        bool order=true,armor=true,preserved=true;
        for(int j=0;j<4;j++) {
            if(j==2) {
                salt_night(p,ep,mp);
                units=p.units;hp=p.hp;xp=p.front_xp;
                out[4]=(home?ep.pending:ep.pending_fort)==48 && ep.reserve.life(SALT_SLOT)==900;
            }
            if(!(ep.pending|ep.pending_fort)) {order=false;break;}
            int g=salt_next_defense(p,ep);
            order&=g==(j<2?53+j:49+j) && ep.defending!=home;
            Combat b(g,home?p:ep.reserve);
            b.prepare_map(home?p:ep.reserve,ep,false);
            armor&=ep.defender_armor==50 && b.armor(home?p.leader:SALT_SLOT,home?p:ep.reserve)==(home?50:90);
            int before=ep.reserve.life(SALT_SLOT);
            salt_battle<true>(g,0,true,p,agent,r,ep,mp);
            if(!home) {
                preserved&=p.units.lo==units.lo && p.units.hi==units.hi && p.hp.lo==hp.lo && p.hp.hi==hp.hi &&
                           p.front_xp==xp && p.inv==inv && p.hands==hands;
                if(j<2) preserved&=ep.reserve.life(SALT_SLOT)<=430 && ep.reserve.life(SALT_SLOT)<=before;
            } else preserved&=ep.reserve.life(SALT_SLOT)==held;
        }
        out[5]=order && ep.pos==original && !ep.pending && !ep.pending_fort && !ep.captured;
        out[6]=armor && preserved;
        out[7]=!ep.lost && !ep.clear && ep.m[M_siege_kills]==4 &&
               (home?ep.m[M_party_defense_wins]:ep.m[M_garrison_wins])==4 &&
               (home || (ep.m[M_garrison_decisions]>=4 && !ep.m[M_retreat_orders]));
        out[45]=ep.m[M_party_battle_xp]==(home?ep.m[M_xp]:0) && (!home || ep.m[M_xp]>0);
        out[46]=ep.m[M_party_promotions]==(home?ep.m[M_upgrades]:0);
    } else if(t<12) {
        ep.pos=61*SALT_SIZE+3;
        ep.reserve.hp=Six{};
        salt_night(p,ep,mp);
        out[8]=ep.lost && ep.m[M_capital_losses] && p.live() && !salt_goal(p,ep);
    } else if(t<16) {
        ep.pos=11*SALT_SIZE+40;
        out[9]=!salt_goal(p,ep);
        ep.pos=61*SALT_SIZE+3;
        out[10]=(salt_directions(p,ep)&bit(1)) && salt_move<false>(p,agent,r,ep,1,mp)==SALT_KEY && !ep.key;
        ep.moves=9;
        salt_victory(SALT_KEY,p,ep,mp,false);
        salt_victory(SALT_KEY,p,ep,mp,false);
        out[11]=ep.key && ep.key_step==9 && !salt_goal(p,ep) && p.gold==1150 &&
            ep.m[M_key_acquired]==1 && ep.victories==1 && !(salt_directions(p,ep)&bit(1));
        ep.pos=11*SALT_SIZE+38;
        out[12]=!salt_goal(p,ep);
        ep.pos++;
        out[13]=salt_goal(p,ep);
        int leader=p.id(1);
        p.hp.set(1,0);
        out[14]=!salt_goal(p,ep);
        p.units.set(1,SALT_GUARD);
        p.hp.set(1,900);
        out[15]=!salt_goal(p,ep);
        p.place(1,leader,195);
        ep.pending=1;
        out[16]=!salt_goal(p,ep);
        ep.pending=0;ep.pending_fort=16;
        out[17]=!salt_goal(p,ep);
        ep.pending_fort=0;
        autosell(p,ep);
        out[18]=salt_goal(p,ep) && p.gold==1150 && ep.remaining.has(DRAGONS);
        ep.moves=18;
        salt_victory(DRAGONS,p,ep,mp,true);
        out[19]=ep.dragon_step==18 && ep.m[M_dragon_beaten]==1 && ep.m[M_key_acquired]==1;
    } else if(t<20) {
        ep.pos=39*SALT_SIZE+24;
        mp=1;
        int g=salt_move<false>(p,agent,r,ep,3,mp);
        out[20]=g<0 && !mp && ep.pending==1 && ep.fired==10 && (ep.orders&1027)==1027;
        out[21]=salt_next_defense(p,ep)==22 && !ep.defending && ep.defender_armor==0;
        salt_victory(22,p,ep,mp,false);
        salt_events(p,ep,true);
        out[22]=!ep.pending && !ep.remaining.has(22) && ep.m[M_trigger_3]==1;
        salt_victory(50,p,ep,mp,true);
        out[23]=(ep.orders&512) && ep.m[M_trigger_2]==1;
        ep.nights=18;
        salt_events(p,ep);
        out[24]=!(ep.orders&4);
        ep.nights=19;
        salt_events(p,ep);
        out[25]=(ep.orders&4) && ep.m[M_trigger_4]==1;
        ep.pos=57*SALT_SIZE+42;
        mp=8;
        int a=salt_move<false>(p,agent,r,ep,4,mp);
        int pos=ep.pos,c=salt_move<false>(p,agent,r,ep,6,mp);
        out[26]=a==DRAGONS && c==DRAGONS && pos==57*SALT_SIZE+43 && ep.pos==pos && mp==6;
        ep.pos=57*SALT_SIZE+41;
        salt_events(p,ep,true);
        out[27]=ep.fired==31 && (ep.orders&268)==268 && ep.m[M_trigger_0]==1;
    } else if(t<24) {
        salt_victory(1,p,ep,mp,false);
        out[28]=!ep.owned(2) && ep.pos==HOME;
        salt_victory(12,p,ep,mp,false);
        out[29]=ep.owned(2) && ep.pos==city_gate[2] && ep.land.area>START_LAND;
        salt_take(p,ep,4,mp);
        int before=p.gold;
        autosell(p,ep);
        out[30]=ep.m[M_sale_count]==1 && p.gold>before && !p.valuables;
        grant_xp(p,ep,1,unit_threshold[p.id(1)],false,false,false);
        out[31]=p.level()==5 && p.skill_level()==4 && skill_offers(p,5);
        choose_skills<true>(p,agent,r,ep,mp);
        out[32]=p.skill_level()==5 && ep.m[M_skill_picks]==1;
        for(int k=0;k<6;k++) grant_xp(p,ep,1,6000,false,false,false);
        out[33]=p.level()==9 && !has_next_form(p.id(1));
        ep.pos=salt_chest[36]+SALT_SIZE+1; // [60,59] is the only walkable neighbour
        out[40]=!salt_pickup(p,ep,mp);
        salt_victory(0,p,ep,mp,false);
        out[41]=!salt_pickup(p,ep,mp) && !ep.m[M_enemy_capital];
        salt_victory(7,p,ep,mp,false);
        out[42]=ep.m[M_enemy_capital] && !(ep.opened&flag64(36)) &&
                salt_pickup(p,ep,mp)==1 && (ep.opened&flag64(36)) && !salt_pickup(p,ep,mp) &&
                p.count(1)==5 && p.count(3)==3;
    } else if(t<28) {
        p.set_xp(0,55);
        out[34]=!salt_transfer(p,ep,p.leader,false) && !salt_transfer(p,ep,SALT_SLOT,true) &&
                salt_transfer(p,ep,0,false) && ep.reserve.exp(0)==55 && ep.reserve.life(0)==64;
        out[35]=salt_transfer(p,ep,0,true) && p.exp(0)==55 && p.life(0)==64 && p.load==2;
        ep.pos=61*SALT_SIZE+3;
        out[36]=salt_enlist(p,ep,0) && p.gold==600 && ep.reserve.id(0)==offer[0] &&
                !salt_transfer(p,ep,0,true);
        ep.reserve.hp.set(0,0);
        ep.reserve.recover(35);
        out[37]=!ep.reserve.life(0) && !salt_restore(p,ep,0);
        ep.temple=true;
        out[38]=salt_restore(p,ep,0) && ep.reserve.life(0)==1 && salt_restore(p,ep,0) &&
                ep.reserve.life(0)>1 && p.gold<600;
        ep.pos=HOME;
        out[43]=ep.peak_load==2 && enlist(p,ep,0) && ep.peak_load==3 && ep.m[M_hired_places]==1;
        out[44]=salt_transfer(p,ep,0,false) && p.load==2 && enlist(p,ep,0) &&
                p.load==3 && ep.peak_load==3 && ep.m[M_hired_places]==1 && ep.m[M_hires]==2;
    } else {
        ep.pos=61*SALT_SIZE+3;
        ep.reserve.hp.set(SALT_SLOT,1);
        ep.mobile[4]=HOME;
        ep.pending_fort=16;
        int g=salt_next_defense(p,ep);
        salt_battle<true>(g,0,true,p,agent,r,ep,mp);
        out[39]=ep.lost && ep.m[M_capital_losses] && p.life(1)==195 && !ep.m[M_retreat_orders];
    }
    // Check the acceleration structures after different combinations of
    // orders, battles, remote kills and movement. The reference uses only
    // original army IDs, live bits and positions, with no ranking tables.
    bool partition=true,lookup=true;
    for(int g=0;g<RUIN_FIRST;g++) {
        int i=salt_mobile_index[g];
        bool alive=ep.remaining.has(g),ordered=i>=0 && (ep.orders&bit(i));
        partition&=bool(ep.stationary.has(g))==(alive && !ordered);
        if(i>=0) partition&=bool(ep.moving&bit(i))==(alive && ordered);
    }
    out[47]=partition;
    for(int at=t;at<NCELLS;at+=32) {
        int contact=-1,nearest=-1,best=255;
        for(int g=0;g<RUIN_FIRST;g++) if(ep.remaining.has(g)) {
            int pos=ep.location(g);
            if(contact<0 && pos==at) contact=g;
            if(salt_fort_of[g]>=0) continue;
            int d=salt_dist(pos,at);
            if(d && d<best) {best=d;nearest=pos;}
        }
        ep.pos=at;
        lookup&=salt_contact(ep,at)==contact && salt_nearest_army(ep)==nearest;
    }
    out[48]=lookup;
    out[60]=ep.written;
    out[61]=agent.size;
}
"""


def device_checks():
    files=("agent.cuh",*march.HEADERS,march.SOURCE)
    body=march.policy_source("\n".join((train.ROOT/name).read_text(encoding="utf-8") for name in files))
    # One device function is called by both winning and losing fixtures.
    # Compiling two inlined copies of each traced combat is very costly.
    body=body.replace("D void salt_battle(", "__device__ __noinline__ void salt_battle(")
    body=body.replace("D void record(", "__device__ __noinline__ void record(")
    src="#define RECORD_MARCH 1\n"+march.tables()+body+PROBE
    gpu=Cuda()
    try:
        p=train.parse(["--arena","march","--stop-at","1"])
        gpu.build(src,[f"-DREST_HP={p.rest_hp}",f"-DCAST_HP={p.cast_hp}"])
        march.upload(gpu)
        # One actor picks the first legal action. A second only defends
        # during the last four siege fixtures, ensuring a real loss.
        pick=march.action_mask().argmax(axis=1).astype(np.int32)
        wait=pick.copy()
        wait[march.LANDMARK:march.LANDMARK+2048]=6
        policy=gpu.upload(np.concatenate([pick,wait]))
        stride=32768*march.TRACE_WORDS*8
        sizes=32*64*4,32*stride,32*2*march.LIMIT*4
        out,trace,path=(gpu.alloc(k) for k in sizes)
        execute=gpu.prepare("salt_probe",1,32,out,policy,trace,path)

        def sample():
            for ptr,n in zip((out,trace,path),sizes,strict=True):
                gpu.clear(ptr,n)
            execute()
            v=gpu.download(out,(32,64))
            if np.any(v[:,60]>=32768):
                raise RuntimeError("Probe log truncated")
            rows=[gpu.download(type(trace)(trace.value+i*stride),(n,march.TRACE_WORDS),np.uint64)
                  for i,n in enumerate(v[:,60])]
            return v,rows,gpu.download(path,(2*march.LIMIT,32),np.uint32)

        v,traces,actions=sample()
        w,repeat,again=sample()
        np.testing.assert_array_equal(v,w)
        np.testing.assert_array_equal(actions,again)
        for left,right in zip(traces,repeat,strict=True):
            np.testing.assert_array_equal(left,right)
        print("Two identical CUDA traces",gpu.name,gpu.build_id,flush=True)
        groups=[(0,32,0,2),(0,8,2,8),(8,12,8,9),(12,16,9,20),
                (16,20,20,28),(20,24,28,34),(24,28,34,39),(28,32,39,40),(20,24,40,43),
                (24,28,43,45),(0,8,45,47),(0,32,47,49)]
        failures=[(i,j) for a,b0,c,d in groups for i in range(a,b0) for j in range(c,d) if v[i,j]!=1]
        if failures:
            for i in sorted({i for i,j in failures}):
                log=traces[i]
                print("case",i,[(int(x[0])&255,int(x[5])&0xffffffff,int(x[5])>>32)
                                for x in log if (int(x[0])&255) in (7,9,16,31,41,51,60,61)])
            raise AssertionError(f"S103 CUDA checks failed (lane, flag) {failures}")
        for i,trace in enumerate(traces):
            picks=trace[(trace[:,0]&255)==24]
            assert len(picks)==v[i,61]
            assert march.action_mask()[picks[:,5]&0xffffffff,picks[:,5]>>32].all()
        print("All 49 S103 checks passed in 32 lanes",flush=True)
    finally:
        gpu.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path)
    args=parser.parse_args()
    march.configure_mission(march.SALTY,days=300,limit=5000,branch_entropy=12.,reward_scale=.05)
    check_board()
    device_checks()
    if args.run:
        import replay80
        meta=march.configure_run(args.run)
        if meta["objective"]!=march.SALTY:
            raise ValueError("Expected an S103 run")
        for mode in ("sampled","greedy"):
            records=list(replay80.record(args.run,mode,0))
            for rec in records:
                stats=rec["stats"]
                assert stats["key_acquired"]>=stats["wins"] and stats["salt_start"]==1
                rows=rec["rows"]
                assert ((rows[:,0]>>20)&8191 < b.N).all()
                if stats["wins"]:
                    pos=(int(rows[-1,0])>>20)&8191
                    assert b.in_area(divmod(pos,b.WIDTH),b.GATE,1)
                    assert ((int(rows[-1,30])>>44)&1) and stats["alive_leader"]
            wins=[rec for rec in records if rec["stats"]["wins"]]
            print(mode,len(records),"replays match GPU counters, actions and masks",
                  "first win",wins[0]["index"] if wins else None,flush=True)
            replay80.save(args.run,records[0])
            if wins and wins[0]["index"]!=0:
                replay80.save(args.run,wins[0])


if __name__=="__main__":
    main()
