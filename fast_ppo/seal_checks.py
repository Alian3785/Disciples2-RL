"""S100 focused map, order, economy, trigger, replay and save comparison checks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cuda_driver import Cuda
import march
import train
import seal_map as b

ROOT=Path(__file__).resolve().parents[1]
OBSERVED=ROOT/"results/disciples-legions-ai-20261231"
FIELDS=("day","gold","wins","rods","research","buildings","losses","arrived","released","ritual",
        "alderic","rod","messenger","gymner","party","level","mine_mask","clan_mines","mana","clan_runes",
        "clan_cast","personal","foes","transitions","illegal","contact","hero_gold","wood","thief","engineer",
        "cities","movement")
N=32
DAYS=85


def check_board():
    assert (b.WIDTH,b.HEIGHT)==(50,50) and b.ORIGINAL==51
    assert b.LEVELS==(0,1,0,0,0,0) and b.HP[1]==150 and b.START_GOLD==450
    assert (b.MAX_BUILD,b.MAX_HERO,b.MAX_SPELL,b.MAX_CITY)==(2,3,2,5)
    assert b.BUILD==sum(1<<j for j in (0,4,5,13,15))
    assert b.NEXT_RANK[b.ID["duke"]] and not b.NEXT_RANK[b.ID["duke"]+2]
    assert b.ACADEMY.lord=="warrior" and b.ACADEMY.flying
    assert len(b.MINES)==10 and len(b.CITIES)==3 and len(b.RUINS)==4 and len(b.CHESTS)==15
    assert b.ORDERS[b.MESSENGER]["move"]==17
    assert len(set(march.EXTRA_COUNTERS))==len(march.EXTRA_COUNTERS)
    assert all(r["level"]<=2 for r in march.MAGIC.rows)
    assert march.MAGIC.allowed.bit_count()==8 and march.MAGIC.trade.bit_count()==2
    assert not (march.MAGIC.allowed & march.MAGIC.trade)
    for i,a in enumerate(b.ORDERS):
        for k,pos in b.ENEMIES[i]:
            assert b.UNITS[k].hp==a["hp"][pos] and b.UNITS[k].level==b.SCENARIO["enemy_initial_levels"][i][pos]
    geo=b.geography()
    land=b.territory()
    assert b.ROD_GROWTH==2
    forbidden=set(map(b.cell,b.SCENARIO["terrain"]["water"]))
    forbidden.update(map(b.cell,b.SCENARIO["land_blocked"]))
    forbidden.update(map(b.cell,b.CAPITAL|b.EMPIRE|set(b.MINERAL)))
    for city in b.SCENARIO["cities"]:
        if not city["neutral"]:
            forbidden.update(map(b.cell,city["footprint"]))
    assert not forbidden.intersection(np.flatnonzero(land["rod_base"]>=0))
    assert not forbidden.intersection(land["rod_soil"])
    for j,mine in enumerate(b.MINERAL):
        approaches=geo["clan_access"][len(b.RUINS)+len(b.SHOPS)+j]
        assert np.all(land["salt_touch"][approaches]==1<<j)
        assert np.all(land["rod_base"][approaches]>=0)
    assert geo["clan_view"].sum()==1248
    # S100FG0000 from an unmodified first morning. The observer run
    # purposely revealed all 2304 cells to the human, so cannot serve here.
    initial=[0]*b.HEIGHT
    initial[2]=initial[18]=((1<<15)-1)<<32
    initial[3:18]=[((1<<17)-1)<<31]*15
    np.testing.assert_array_equal(geo["seal_vision"][b.N],initial)
    assert sum(x.bit_count() for x in initial)==285
    assert not (int(geo["seal_v_groups"][b.N])>>b.GYMNER)&1
    assert b.VISION==dict(capital=6,duke=5,baroness=5,cities=[5,5,5,6,6])
    assert sum(int(x).bit_count() for x in geo["seal_vision"][b.cell((20,20))])==117
    assert march.CONTEXT_ROUTES and not march.WILD_ROUTES
    masks=march.action_mask()[march.GOAL:march.LANDMARK]
    np.testing.assert_array_equal(masks[:,1:8],(np.arange(len(masks))[:,None]>>np.arange(7))&1)
    assert masks[:,[0,8]].all()
    home=b.cell(b.HOME)
    assert (geo["salt_routes"][:,home]<255).all()
    assert all(geo["salt_hops"][home,b.cell(p)]<255 for p in (*b.CHESTS,*b.PLACES[:b.RUIN_FIRST]))
    # Every finite walking route moves to a legal neighbour and pays the
    # terrain of the destination. Verify the Bellman equality for every pair.
    cost=geo["clan_cost"]
    terrain=np.asarray(b.paths.PROFILES[1])[geo["travel_terrain"]]
    for j,(dy,dx) in enumerate(b.MOVES):
        # Checking only the selected step misses a consistent but longer
        # detour. No legal alternative may beat the stored distance.
        possible=np.flatnonzero(geo["salt_movable"] & (1<<j))
        to=possible+dy*b.WIDTH+dx
        assert np.all(cost[:,possible]<=cost[:,to]+terrain[to])
        targets,origins=np.nonzero(geo["clan_next"]==j)
        after=origins+dy*b.WIDTH+dx
        assert np.all(geo["salt_movable"][origins] & (1<<j))
        assert np.all(cost[targets,origins]==cost[targets,after]+terrain[after])
    assert np.all(geo["clan_next"][(cost!=65535)&(cost>0)]<8)
    assert march.action_mask().any(axis=1).all()
    print("S100 formations, caps, spells, fog and weighted paths OK",flush=True)


WATCH=r"""
EXPORT void observe(int *results) {
    int t=threadIdx.x;
    Random r(t,873581);
    Party p;
    Episode ep;
    salt_begin(p,ep);
    int mp=p.moves();
    for(int day=1;day<=85;day++) {
        int *z=results+(t*85+day-1)*32;
        z[0]=ep.nights+1; z[1]=ep.ai_gold; z[2]=ep.m[M_clans_wins]; z[3]=__popc(ep.land.rods);
        z[4]=__popc(ep.ai_known);z[5]=__popc(ep.ai_built); z[6]=ep.m[M_clans_losses];
        z[7]=ep.m[M_messenger_day];z[8]=ep.released;z[9]=ep.ritual;
        z[10]=ep.remaining.has(SEAL_ALDERIC)?ep.location(SEAL_ALDERIC):0;
        z[11]=ep.remaining.has(SEAL_ROD)?ep.location(SEAL_ROD):0;
        z[12]=ep.remaining.has(SEAL_MESSENGER)?ep.location(SEAL_MESSENGER):0;
        z[13]=ep.remaining.has(SEAL_GYMNER)?ep.location(SEAL_GYMNER):0;
        z[14]=z[10]?__popc(seal_living(ep.health(SEAL_ALDERIC))):0;z[15]=ep.m[M_clans_levels];
        z[16]=ep.land.mines();z[17]=ep.land.enemy_mines();z[18]=ep.mana[0];z[19]=ep.ai_mana[3];
        z[20]=ep.ai_cast[3];z[21]=ep.victories;z[22]=ep.remaining.size();z[23]=ep.moves+ep.tactics;
        z[24]=__popc(ep.land.mines()&ep.land.enemy_mines())+(ep.ai_gold<0);
        z[25]=ep.pending|ep.pending_fort;z[26]=p.gold;z[27]=ep.m[M_clans_bags];
        z[28]=ep.remaining.has(SEAL_THIEF)?ep.location(SEAL_THIEF):0;
        z[29]=ep.remaining.has(SEAL_ENGINEER)?ep.location(SEAL_ENGINEER):0;
        z[30]=ep.ai_cities;z[31]=ep.m[M_army_steps];
        if(ep.clear || ep.lost || ep.pending || ep.pending_fort) break;
        salt_night(p,ep,mp,r);
    }
}
"""


def source(tail):
    files=("agent.cuh",*march.HEADERS,march.SOURCE)
    body=march.policy_source("\n".join((train.ROOT/name).read_text(encoding="utf-8") for name in files))
    return march.tables()+body+tail


def probe_gpu(tail, options=()):
    gpu=Cuda()
    try:
        p=train.parse(["--arena","march","--stop-at","1"])
        gpu.build(source(tail),[f"-DREST_HP={p.rest_hp}",f"-DCAST_HP={p.cast_hp}","--diag-suppress=177",*options])
        march.upload(gpu)
    except BaseException:
        gpu.close()
        raise
    print(gpu.name,gpu.build_id,flush=True)
    return gpu


PLANTERS=r"""
EXPORT void seal_planter_modes(int *result,const int *policy) {
    int t=threadIdx.x;
    int *out=result+20*t;
    Random r(t,39815);
    Agent agent{nullptr,policy,1,nullptr,32};
    Party p;
    Episode ep;
    salt_begin(p,ep);
    out[0]=!ep.bar_hp && !ep.remaining.has(SEAL_ROD) && ep.remaining.size()==SEAL_FIRST;

    // Both capitals and the Clans town must keep spreading and paying.
    ep.nights=1;
    ep.advance_land(p);
    clan_land(ep);
    clan_income(ep);
    out[1]=ep.land.area>START_LAND && ep.land.foreign>START_FOREIGN_LAND &&
           p.gold>SALT_GOLD && ep.ai_gold>SEAL_CLAN_GOLD && ep.m[M_mine_gold]>0;

    // Force the hire action when offered. Check the actual policy decision
    // count, costs and movement independently of the preprocessor flags.
    p.gold=BARONESS_COST+ROD_COST;
    out[2]=seal_may_hire(p,ep);
    seal_baroness_offer<false>(p,agent,r,ep);
    out[3]=ep.m[M_baroness_offers];
    out[4]=ep.moves;
    out[5]=ep.m[M_baroness];
    seal_baroness_turn(p,ep);
    out[6]=ep.m[M_rod_count];
    out[7]=ep.land.ours;
    out[8]=p.gold;
    out[9]=ep.m[M_baroness_mp];

    // Half of the lanes also request the Clans hire directly. Others
    // must discover the very same hire through the ordinary economy.
    int i=salt_mobile_index[SEAL_ROD];
    ep.ai_gold=9999;
    bool direct=(t&1) && clan_form(ep,p,i,SEAL_INTHURIC);
    clan_economy(ep,p);
    out[10]=(t&1)?direct:ep.remaining.has(SEAL_ROD);
    out[11]=ep.ai_join;
    out[12]=ep.m[M_clans_hires];
    int tile=36*SALT_SIZE+12;
    seal_activate(ep,SEAL_ROD,tile);
    out[13]=ep.remaining.has(SEAL_ROD);
    ep.visible_mines=bit(5);
    ep.order[i]=FREE_ORDER;
    ep.mobile[i]=tile;
    out[14]=clan_choose(ep,p,i,false).action==AI_MINE;
    ep.ai_gold=ROD_COST;
    ClanTask mine;mine.action=AI_MINE;mine.id=5;
    clan_interact(ep,p,i,mine);
    out[15]=ep.m[M_clans_rods];
    out[16]=ep.land.rods;
    out[17]=ep.ai_gold;
    // Supplying a synthetic active party must not bypass the switch.
    ep.bar_hp=100;ep.bar_at=44*SALT_SIZE+5;ep.bar_mp=BARONESS_MP;
    p.gold=ROD_COST;
    out[18]=seal_bar_plant(p,ep,8);
    out[19]=p.gold;
}
"""


def check_planter_modes():
    for mode in march.PLANTER_MODES:
        march.configure_mission(march.SEAL,100,planters=mode)
        agent=int(mode in ("both","agent"))
        ai=int(mode in ("both","ai"))
        checks=dict(start=1,forts_and_income=1,can_hire=agent,offers=agent,decisions=agent,
                    baroness=agent,rods=agent,ours=agent<<4,gold=(1-agent)*(b.BARONESS_COST+b.ROD_COST),
                    movement=agent*b.BARONESS["movement"],clan_hire=ai,clan_join=13+(ai<<1),
                    clan_hires=2+ai,clan_activation=ai,clan_target=ai,clan_rods=ai,
                    theirs=ai<<5,clan_gold=(1-ai)*b.ROD_COST,bar_plant=agent,bar_gold=(1-agent)*b.ROD_COST)
        expected=np.array(list(checks.values()),np.int32)
        gpu=probe_gpu(PLANTERS,("--Ofast-compile=max","-w"))
        try:
            policy=gpu.upload(np.ones(march.STATES,np.int32))
            dest=gpu.alloc(N*expected.nbytes)
            gpu.prepare("seal_planter_modes",1,N,dest,policy)()
            values=gpu.download(dest,(N,len(expected)),np.int32)
            errors=np.argwhere(values!=expected)
            if len(errors):
                raise AssertionError((mode,[(int(t),list(checks)[j],int(values[t,j]),int(expected[j]))
                                            for t,j in errors[:12]]))
            print(f"S100 {mode}: {len(expected)} planter checks in {N} CUDA lanes OK",flush=True)
        finally:
            gpu.close()


def comparison(values,folder,observed=OBSERVED):
    """Compare like-for-like morning observations, without averaging tile IDs,
    masks, missing arrivals or padded days after an episode ended."""
    rows={}
    if (observed/"days.csv").is_file():
        with (observed/"days.csv").open(encoding="utf-8-sig") as file:
            for row in list(csv.reader(file,delimiter=";"))[1:]:
                assert int(row[0])==int(row[1])+1
                rows[int(row[0])]=row
    fields={"gold":2,"wins":8,"rods":9,"research":11,"buildings":10}
    with (folder/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.writer(file,delimiter=";")
        # The original contains three service building IDs after turn 1.
        # Compare actual ID totals separately from simulated branch purchases.
        w.writerow(("day","episodes","game_gold","cuda_gold","game_wins","cuda_wins",
                    "game_rods","cuda_rods","game_spells","cuda_spells","game_all_building_ids",
                    "cuda_military_buildings","messenger_arrival_rate","mean_arrival_turn",
                    "giants_released_rate","ritual_rate","cuda_losses"))
        for day in range(1,values.shape[1]+1):
            morning=values[:,day-1]
            active=morning[morning[:,0]==day]
            if not len(active):
                continue
            data=dict(zip(FIELDS,active.T,strict=True))
            pairs=[]
            for name,col in fields.items():
                pairs.extend((rows[day][col] if day in rows else "",data[name].mean()))
            arrived=data["arrived"][data["arrived"]>0]
            w.writerow((day,len(active),*pairs,len(arrived)/len(active),
                        arrived.mean() if len(arrived) else "",data["released"].mean(),
                        data["ritual"].mean(),data["losses"].mean()))


def compare_positions(values,folder,observed):
    """Compare SG and third-party movement separately from economy totals."""
    data=observed/"stacks.csv"
    if not data.is_file():
        return
    fields={"alderic":b.ALDERIC,"rod":b.ROD,"messenger":b.MESSENGER,
            "gymner":b.GYMNER,"thief":b.THIEF,"engineer":b.ENGINEER}
    sites=(b.SCENARIO["capital"],b.HOSTILE,*b.SCENARIO["cities"])
    gates={s["source_id"]:(s["position"][1]-1,s["position"][0]-1) for s in sites}
    original={}
    with data.open(encoding="utf-8-sig") as file:
        for r in list(csv.reader(file,delimiter=";"))[1:]:
            # The SG position inside a settlement can refer to the building
            # origin. March uses the entrance for all armies in a settlement.
            original[int(r[0]),r[1]]=gates.get(r[8],(int(r[6]),int(r[7])))
    with (folder/"routes.csv").open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.writer(file,delimiter=";")
        w.writerow(("day","stack","role","game_x","game_y","cuda_first_x","cuda_first_y",
                    "cuda_present","cuda_total","exact_positions","mean_chebyshev_distance"))
        for day in range(1,min(21,values.shape[1])+1):
            morning=values[:,day-1]
            for name,g in fields.items():
                observed_at=original.get((day,b.IDS[g]))
                tiles=morning[:,FIELDS.index(name)]
                sample=tiles[tiles!=0]
                first=(int(tiles[0]%b.WIDTH)-1,int(tiles[0]//b.WIDTH)-1) if tiles[0] else ("","")
                exact=avg=""
                if observed_at and len(sample):
                    x,y=observed_at
                    dist=np.maximum(abs(sample%b.WIDTH-1-x),abs(sample//b.WIDTH-1-y))
                    exact=int(np.count_nonzero(dist==0))
                    avg=round(float(dist.mean()),4)
                w.writerow((day,b.IDS[g],name,*(observed_at or ("","")),*first,
                            len(sample),np.count_nonzero(morning[:,0]),exact,avg))


def watch(gpu,folder,observed=OBSERVED):
    size=N*DAYS*len(FIELDS)*4
    buf=gpu.alloc(size)
    run=gpu.prepare("observe",1,N,buf)
    def sample():
        gpu.clear(buf,size)
        run()
        return gpu.download(buf,(N,DAYS,len(FIELDS)),np.int32)
    values=sample()
    np.testing.assert_array_equal(values,sample())
    folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/"observer.npy",values)
    comparison(values,folder,observed)
    compare_positions(values,folder,observed)
    for day in (1,2,3,4,5,6,8,10,13,15,17,19,21,30,31,40,50,85):
        z=values[:,day-1,:]
        z=z[z[:,0]==day]
        if not len(z):
            continue
        print(day,*(f"{key}={z[:,FIELDS.index(key)].mean():.2f}" for key in
            ("gold","wins","rods","research","buildings","losses","ritual","personal","illegal")),
            f"arrivals={np.count_nonzero(z[:,7])}/{len(z)}",
            *(f"{key}={int(z[0,FIELDS.index(key)])%50-1},{int(z[0,FIELDS.index(key)])//50-1}" for key in ("alderic","rod","messenger","gymner")))
    assert (values[:,:21,0]==np.arange(1,22)).all()
    assert not values[:,:,21].any() and not values[:,:,23:25].any()
    assert (values[:,1,1]==90).all()
    # Casualties are stochastic. Check the formation itself before combat
    # in the fixtures, then the typical number of survivors separately.
    assert np.median(values[:,1,14])==4
    assert (values[:,1,19]==75).all() and (values[:,1,20]==38).all()
    assert not values[:,:30,9].any()
    return values


FIXTURES=r"""
EXPORT void fixtures(int *result,const int *policy,u32 *path) {
    int t=threadIdx.x;
    Random r(t,39815);
    Agent agent{nullptr,policy,1,path+t,32};
    Party p;
    Episode ep;
    salt_begin(p,ep);
    int mp=p.moves();
    int *out=result+t*32;
    out[0]=ep.m[M_seal_start] && mp==20 && p.gold==450 && p.count(1)==2 && p.count(3)==1 &&
           p.capacity()==3 && ep.mana[0]==25 && ep.remaining.size()==SEAL_FIRST;
    if(t<4) {
        out[1]=!salt_transfer(p,ep,SALT_SLOT,true) && salt_transfer(p,ep,0,true) &&
               salt_transfer(p,ep,2,true) && p.load==3 && p.gold==450 &&
               !salt_transfer(p,ep,3,true) && ep.reserve.load==1;
        out[2]=salt_transfer(p,ep,2,false) && salt_transfer(p,ep,3,true) && p.load==2 && p.gold==450;
        p.gold=9999;
        int mask=0;
        for(int i=0;i<MAX_HOUSES;i++) if(can_build(p,i)) mask|=bit(i);
        out[3]=mask==SALT_BUILD && !(hire_mask(p,ep)&bit(3));
        p.built=bit(0);
        for(int n=0;n<4;n++) {
            grant_xp(p,ep,0,5000,false,false,false);
            grant_xp(p,ep,1,5000,false,false,false);
            if(p.skill_level()<p.level()) choose_skills<true>(p,agent,r,ep,mp);
        }
        out[4]=unit_level[p.id(0)]==2 && p.level()==3 && p.skill_level()==3 && ep.m[M_skill_picks]==2;
        for(int n=0;n<5;n++) ep.mana[n]=9999;
        out[5]=__popc(funds(ep,learn_funds))==8 && __popc(funds(ep,cast_funds))==10 &&
               !(funds(ep,learn_funds)&YOLAN_MASK) && !ep.tower && !ep.temple;
        ep.captured=1;
        ep.levels=(ep.levels&~7)|5;
        improve_towns<false>(p,agent,r,ep);
        out[6]=ep.town_level(0)==5 && !ep.m[M_town_upgrades];
    } else if(t<8) {
        ep.nights=23;seal_day(p,ep);
        out[1]=!ep.released;
        ep.nights=24;seal_day(p,ep);
        out[2]=ep.released && ep.order[salt_mobile_index[SEAL_GIANT1]]==FREE_ORDER;
        ep.nights=28;seal_day(p,ep);
        out[3]=ep.order[salt_mobile_index[SEAL_GYMNER]]==STAND_ORDER;
        ep.nights=29;seal_day(p,ep);
        out[4]=ep.m[M_march_order] && !ep.ritual && ep.order[salt_mobile_index[SEAL_GYMNER]]==DEFEND_ZONE_ORDER;
        ep.nights=84;seal_day(p,ep);
        out[5]=!ep.lost;
        ep.nights=35;
        int i=salt_mobile_index[SEAL_GYMNER];
        ep.mobile[i]=SEAL_RITUAL;
        clan_arrival(ep,p,i);
        u64 h=ep.health(SEAL_GYMNER);
        clan_arrival(ep,p,i);
        out[6]=ep.ritual && ep.m[M_ritual_day]==36 && ep.health(SEAL_GYMNER)==h &&
               lane(h,0)==280 && lane(h,1)==35 && lane(h,2)==85;
        ep.nights=83;seal_day(p,ep);
        out[7]=!ep.lost;
        ep.nights=84;seal_day(p,ep);
        out[8]=ep.lost && !ep.clear && ep.m[M_ritual_fail]==1;
    } else if(t<12) {
        for(int k=0;k<NCELLS;k++) if(salt_trigger[k]&1) {ep.pos=k;break;}
        seal_triggers(p,ep);seal_triggers(p,ep);
        out[1]=p.life(1)==135 && ep.m[M_blizzard]==1;
        ep.pos=salt_origin[SEAL_VALKYRIE];
        seal_triggers(p,ep);
        out[2]=!ep.remaining.has(SEAL_VALKYRIE);
        ep.nights=29;seal_day(p,ep);seal_triggers(p,ep);
        out[3]=ep.remaining.has(SEAL_VALKYRIE) && ep.m[M_valkyrie]==1 && ep.location(SEAL_VALKYRIE)!=ep.pos;
        ep.pos=SEAL_TELEPORT;
        seal_triggers(p,ep);seal_triggers(p,ep);
        out[4]=ep.m[M_ambush]==1 && ep.location(SEAL_SOUTH)!=salt_origin[SEAL_SOUTH];
        salt_victory(SEAL_MESSENGER,p,ep,mp,false);
        out[5]=!ep.released && !ep.arrived && !ep.clear && ep.m[M_messenger_killed]==1;
        salt_victory(SEAL_GYMNER,p,ep,mp,false);
        out[6]=ep.clear && !ep.lost && ep.victories==2 && ep.m[M_gymner_contact];
    } else if(t<16) {
        clan_economy(ep,p);
        out[1]=ep.ai_gold==90 && ep.ai_join==3 && ep.parties[0]==clan_tpl[0] &&
               ep.parties[1]==clan_tpl[1] && ep.layouts[0]==clan_slot[0];
        out[2]=__popc(seal_living(ep.health(MIZRAEL)))==2 &&
               __popc(seal_living(ep.health(SEAL_CITY_GUARD)))==1;
        out[3]=ep.remaining.has(SEAL_ROD) && !ep.remaining.has(SEAL_THIEF) && !ep.remaining.has(SEAL_ENGINEER);
        ep.nights=1;clan_economy(ep,p);
        out[4]=ep.ai_gold==90 && __popc(seal_living(ep.health(MIZRAEL)))==4 && ep.ai_mana[3]==112;
        ep.ai_built=7;
        clan_progress(ep,0,2000);
        out[5]=unit_level[lane(ep.roster(SEAL_ALDERIC),0)]==2 &&
               unit_number[lane(ep.roster(SEAL_ALDERIC),1)]==37 &&
               unit_number[lane(ep.roster(SEAL_ALDERIC),2)]==34 &&
               unit_number[lane(ep.roster(SEAL_ALDERIC),3)]==27;
        ep.mobile[0]=city_gate[0]+SALT_SIZE;
        out[6]=!ep.defense(SEAL_ALDERIC) && ep.defense(MIZRAEL)==50;
        ep.ai_gold=9999;clan_economy(ep,p);
        out[7]=ep.order[2]==ASSIST_ORDER && ep.order[3]==ASSIST_ORDER && ep.ai_join==15;
        out[8]=clan_choose(ep,p,2,false).action==AI_ASSIST && clan_choose(ep,p,3,false).action==AI_ASSIST;
    } else if(t<20) {
        p.gold=299;
        out[1]=!seal_hire_baroness(p,ep) && p.gold==299;
        p.gold=450;
        out[2]=seal_hire_baroness(p,ep) && ep.bar_hp==100 && ep.bar_mp==20 && ep.bar_at==HOME && p.gold==150;
        p.gold=9999;
        out[3]=!seal_hire_baroness(p,ep) && p.gold==9999 && ep.m[M_baroness]==1;
        int j=seal_bar_nearest(ep,ep.rod_targets(1)),dest=seal_bar_destination(ep,j);
        out[4]=j==4 && clan_distance(HOME,dest)==20;
        // The blocker is beyond the remaining movement budget. She must
        // wait at the origin rather than walk up to it or switch targets.
        ep.bar_mp=8;
        seal_activate(ep,SEAL_SOUTH,dest);
        seal_baroness_turn(p,ep);
        out[5]=ep.bar_at==HOME && ep.bar_mp==8 && ep.m[M_baroness_blocks] && !ep.land.ours;
        seal_remove(ep,SEAL_SOUTH);
        seal_baroness_turn(p,ep);
        out[6]=ep.bar_at!=HOME && ep.bar_at!=dest && ep.m[M_baroness_mp]<=8 && !ep.land.ours;
        ep.bar_mp=BARONESS_MP;
        seal_baroness_turn(p,ep);
        out[7]=(ep.land.ours&bit(j)) && ep.m[M_rod_count]==1 && p.gold==9849 && ep.m[M_rod_cost]==450;
        out[8]=seal_bar_nearest(ep,ep.rod_targets(1))!=j && ep.m[M_baroness_mp]<=28 && !ep.moves;
    } else if(t<24) {
        seal_hire_baroness(p,ep);
        int j=4;
        ep.bar_at=clan_access_tile(HOME,SALT_GATE+j);
        ep.plant_rod(j,ep.bar_at,2);
        bool broke=t<22;
        if(broke) {
            p.gold=ROD_COST-1;
            seal_baroness_turn(p,ep);
        }
        out[1]=!ep.land.ours && ep.land.rods==(broke?0:bit(j)) && p.gold==ROD_COST-broke &&
               ep.land.owner(seal_mine_pos[j])==2 && (ep.land.enemy_mines()&bit(j)) &&
               ep.m[M_baroness_wait_gold]==broke && ep.m[M_rods_removed]==broke && !ep.m[M_rod_count];
        p.gold=ROD_COST;
        seal_baroness_turn(p,ep);
        out[2]=!ep.land.rods && ep.land.ours==bit(j) && p.gold==0 && ep.m[M_rod_replaced]==!broke &&
               ep.m[M_rods_removed]==1 && ep.land.rod_count==1;
        out[3]=(ep.land.mines()&bit(j)) && !(ep.land.enemy_mines()&bit(j)) && ep.m[M_rod_count]==1;
        ep.advance_land(p);
        out[4]=ep.mana[0]==100 && p.gold==150 && ep.m[M_rod_income]==MINE_INCOME &&
               ep.land.owner(seal_mine_pos[j])==1 && ep.land.owner(ep.rod_at[j])==1;
        ep.bar_hp=1;
        for(int k=0;k<12 && ep.bar_hp;k++) clan_intercept(ep,p,r,salt_mobile_index[SEAL_GYMNER]);
        out[5]=!ep.bar_hp && ep.m[M_baroness_dead]==1 && !ep.lost && ep.land.ours==bit(j);
        p.gold=300;ep.nights=1;
        out[6]=seal_hire_baroness(p,ep) && p.gold==0 && ep.bar_at==HOME && ep.bar_hp==100 && ep.m[M_baroness]==2;
    } else if(t<28) {
        int i=salt_mobile_index[SEAL_MESSENGER];
        ep.mobile[i]=SEAL_COURIER_DEST;
        clan_arrival(ep,p,i);
        out[1]=ep.arrived && ep.released && ep.order[i]==STAND_ORDER;
        out[2]=ep.order[salt_mobile_index[SEAL_GIANT2]]==FREE_ORDER;
        out[3]=!ep.remaining.has(SEAL_THIEF) && !ep.remaining.has(SEAL_BIRD);
        ep.pos=ep.location(SEAL_GYMNER)+SALT_SIZE;
        out[4]=clan_choose(ep,p,salt_mobile_index[SEAL_GYMNER],true).action==AI_WAIT;
        out[5]=clan_choose(ep,p,salt_mobile_index[SEAL_ESCORT1],true).action==AI_DUKE;
        out[6]=!ep.moves && !ep.victories;
    } else {
        p.gold=3000;
        ep.nights=5;
        seal_hire_baroness(p,ep);
        seal_baroness_turn(p,ep);
        out[1]=ep.m[M_baroness_mp]==20 && ep.bar_mp==0 && ep.land.ours==bit(4);
        out[2]=ep.m[M_rod_count]==1 && ep.bar_at==ep.rod_at[4] && ep.pos==HOME;
        int i=salt_mobile_index[SEAL_ROD];
        ep.mobile[i]=ep.rod_at[4];
        ep.bar_at=HOME;
        ClanTask task;task.id=4;task.action=AI_MINE;
        bool removed=true;
        if(t<30) {
            ep.ai_gold=0;
            clan_interact(ep,p,i,task);
            removed=!ep.land.rods && !ep.land.ours && ep.land.owner(seal_mine_pos[4])==1 &&
                    !ep.ai_gold && !ep.ai_spent && ep.m[M_rod_lost]==1 &&
                    !ep.m[M_clans_rods] && !ep.m[M_clans_stolen_mines];
        }
        ep.ai_gold=ROD_COST;
        clan_interact(ep,p,i,task);
        out[3]=removed && ep.land.rods==bit(4) && !ep.land.ours && !ep.ai_gold && ep.m[M_rod_lost]==1 &&
               ep.m[M_clans_rods]==1 && ep.m[M_clans_stolen_mines]==1 && ep.ai_spent==ROD_COST;
        ep.land.claim(seal_mine_pos[4],1);
        out[4]=(ep.land.mines()&bit(4)) && !(ep.land.enemy_mines()&bit(4)) && !ep.land.rod_mines;
        ep.pos=ep.rod_at[4];
        salt_pickup(p,ep,mp);
        out[5]=!ep.land.rods && (ep.land.mines()&bit(4)) && mp==0;
    }
}
EXPORT void seal_rod_checks(int *result) {
    int *out=result+32*threadIdx.x;
    Party p;
    Episode ep;
    salt_begin(p,ep);
    // The first Clans rod in the S100 SGs (days 4, 5 and 6). Coordinates
    // here use the same one-tile border as the map, unlike the SG files.
    int at=36*SALT_SIZE+12, j=5, i=salt_mobile_index[SEAL_ROD];
    ep.ai_gold=ROD_COST;
    ep.mobile[i]=at;
    ClanTask task;task.id=j;task.action=AI_MINE;
    clan_interact(ep,p,i,task);
    out[0]=ep.land.foreign==START_FOREIGN_LAND+11 && ep.land.owner(at)==2 &&
           ep.land.owner(at-2)==2 && ep.land.owner(at+2)==2 &&
           ep.land.enemy_mines()==(CLAN_MINES|bit(j)) && !ep.ai_gold;
    ep.grow_rods(ep.land.rods,2);
    out[1]=ep.land.foreign==START_FOREIGN_LAND+13 && ep.land.owner(35*SALT_SIZE+13)==2 &&
           ep.land.owner(35*SALT_SIZE+14)==2;
    ep.grow_rods(ep.land.rods,2);
    out[2]=ep.land.foreign==START_FOREIGN_LAND+15 && ep.land.owner(34*SALT_SIZE+13)==2 &&
           ep.land.owner(37*SALT_SIZE+14)==2;
    // A competing town skips the occupied ring until the Duke breaks the
    // rod. Removing it cannot repaint the mine by itself.
    ep.land.grow(3,NCELLS,1);
    out[3]=ep.land.owner(at)==2 && ep.land.owner(seal_mine_pos[j])==2;
    ep.pos=at;
    int mp=p.moves();
    salt_pickup(p,ep,mp);
    out[4]=!ep.land.rods && ep.land.owner(at)==2 && (ep.land.enemy_mines()&bit(j)) && !mp;
    ep.land.grow(3,NCELLS,1);
    out[5]=ep.land.owner(at)==1 && (ep.land.mines()&bit(j)) && !(ep.land.enemy_mines()&bit(j));

    // Plant on the death-mana approach. The gold mine two rows farther
    // north changes hands only after the next day's two-cell expansion.
    seal_hire_baroness(p,ep);
    ep.bar_at=44*SALT_SIZE+5;
    out[6]=!seal_bar_plant(p,ep,2) && p.gold==ROD_COST && ep.land.owner(ep.bar_at)==0;
    int area=ep.land.area;
    ep.land.claim(ep.bar_at,1); // The centre still triggers mine contact on friendly soil.
    out[7]=seal_bar_plant(p,ep,8) && ep.land.area==area+11 && ep.land.owner(ep.bar_at)==1 &&
           !(ep.land.mines()&bit(2)) && ep.land.rod_mines==bit(8) && !p.gold;
    ep.advance_land(p);
    out[8]=(ep.land.mines()&bit(2)) && ep.land.ours==bit(8) && ep.land.rod_mines==(bit(8)|bit(2)) &&
           p.gold==200 && ep.mana[2]==MINE_INCOME && ep.m[M_rod_income]==2*MINE_INCOME && ep.m[M_mines_gained]==2;
    // Take both mine tiles without changing the rod. Neither its presence
    // nor its original target can force another payment or a second charge.
    ep.land.claim(seal_mine_pos[2],2);
    ep.land.claim(seal_mine_pos[8],2);
    ep.notebook|=flag64(N_BAGS+8);
    out[9]=!(ep.rod_targets(1)&bit(8)) && !seal_bar_plant(p,ep,8) && p.gold==200 &&
           ep.m[M_rod_count]==1 && !ep.land.rod_mines;
    ep.advance_land(p);
    out[10]=p.gold==350 && ep.mana[2]==MINE_INCOME && ep.m[M_rod_income]==2*MINE_INCOME &&
            ep.land.ours==bit(8) && (ep.land.enemy_mines()&(bit(8)|bit(2)))==(bit(8)|bit(2));

    // Two nearby Clans rods, placed on days 5 and 7. A protected ring
    // changes the frontier order even beyond the blocked tiles (SG day 11).
    ep.land=Territory{};
    ep.plant_rod(2,41*SALT_SIZE+6,2);
    ep.grow_rods(ep.land.rods,2);
    ep.grow_rods(ep.land.rods,2);
    ep.plant_rod(8,44*SALT_SIZE+5,2);
    for(int day=8;day<=11;day++) ep.grow_rods(ep.land.rods,2);
    out[11]=ep.land.foreign==START_FOREIGN_LAND+42 && ep.land.owner(39*SALT_SIZE+5)==2 &&
            ep.land.owner(39*SALT_SIZE+7)==2 && ep.land.owner(44*SALT_SIZE+8)==2 &&
            ep.land.owner(46*SALT_SIZE+4)==2 && ep.land.owner(47*SALT_SIZE+5)==0;
    for(int day=12;day<=21;day++) ep.grow_rods(ep.land.rods,2);
    out[12]=ep.land.foreign==START_FOREIGN_LAND+82 && ep.land.owner(39*SALT_SIZE+2)==2 &&
            ep.land.owner(40*SALT_SIZE+1)==2 && ep.land.owner(47*SALT_SIZE+8)==2 &&
            ep.land.owner(47*SALT_SIZE+1)==2;

    // Days 18 and 19: the Clans gain the Legions' mana and gold mines.
    // The capital takes two exposed tiles back, but cannot spread through
    // the mana mine's occupied ring to the tiles immediately beyond it.
    ep.land=Territory{};
    ep.land.grow(0,NCELLS);
    ep.plant_rod(4,19*SALT_SIZE+38,2);
    ep.land_step(0);
    out[13]=ep.land.mines()==bit(0) && ep.land.owner(19*SALT_SIZE+39)==2 &&
            ep.land.owner(20*SALT_SIZE+38)==2;
    ep.nights=17;
    clan_land(ep);
    ep.plant_rod(0,8*SALT_SIZE+44,2);
    ep.land_step(0);
    out[14]=!ep.land.mines() && ep.land.owner(8*SALT_SIZE+43)==1 && ep.land.owner(9*SALT_SIZE+44)==1 &&
            ep.land.rod_count==2 && ep.land.rod_order[0]==4 && ep.land.rod_order[1]==0;

    // The Clans can remember a mine but must see its rod to target the
    // exact tile. An attempt from a distance cannot remove or replace it.
    ep.land=Territory{};
    ep.visible_mines=bit(4);
    ep.remaining.lo&=~SEAL_CLANS;
    seal_activate(ep,SEAL_ROD,EMPIRE_GATE);
    ep.order[i]=FREE_ORDER;
    int tile=19*SALT_SIZE+38,approach=clan_access_tile(EMPIRE_GATE,SALT_GATE+4);
    ep.plant_rod(4,tile,1);
    ClanTask hidden=clan_choose(ep,p,i,false);
    ep.ai_gold=ROD_COST;
    clan_interact(ep,p,i,hidden);
    out[15]=!clan_sees_tile(ep,tile) && hidden.action==AI_MINE && hidden.to==approach && approach!=tile &&
            ep.land.ours==bit(4) && !ep.land.rods && ep.ai_gold==ROD_COST;
    ep.mobile[i]=tile-1;
    ep.land.claim(seal_mine_pos[4],2);
    ClanTask seen=clan_choose(ep,p,i,false);
    out[16]=clan_sees_tile(ep,tile) && seen.action==AI_MINE && seen.to==tile;
    ep.mobile[i]=tile;
    clan_interact(ep,p,i,seen);
    out[17]=!ep.land.ours && !ep.land.rods && ep.ai_gold==ROD_COST && ep.land.owner(seal_mine_pos[4])==2;
    // The Baroness also removes a visible hostile rod on a friendly
    // mine without buying a redundant replacement or waiting for gold.
    ep.land=Territory{};
    ep.plant_rod(4,tile,2);
    ep.land.claim(seal_mine_pos[4],1);
    ep.bar_at=tile;ep.bar_mp=BARONESS_MP;
    ep.stationary.lo=0;ep.moving=0;
    ep.notebook=flag64(N_BAGS+4);
    ep.discover(tile);
    p.gold=0;
    seal_baroness_turn(p,ep);
    out[18]=!ep.land.rods && !ep.land.ours && !p.gold && !ep.m[M_baroness_wait_gold] &&
            ep.land.owner(seal_mine_pos[4])==1;

    // Neither passive planter can make a rod untouchable by idling on it.
    // Let the Clans run out of work, then have the Baroness replace it.
    Random r(threadIdx.x,89);
    ep.land=Territory{};
    ep.plant_rod(4,tile,2);
    ep.bar_at=HOME;
    seal_activate(ep,SEAL_ROD,tile);
    ep.visible_mines=(1<<SALT_MINES)-1;
    for(int k=0;k<SALT_MINES;k++) ep.land.claim(seal_mine_pos[k],2);
    clan_turn(ep,p,r,i,false);
    out[19]=clan_range(ep.mobile[i],tile)==2 && ep.land.rods==bit(4) && ep.m[M_army_steps]==2;
    ep.bar_at=tile;ep.bar_mp=BARONESS_MP;
    p.gold=ROD_COST;
    seal_baroness_turn(p,ep);
    out[20]=ep.land.ours==bit(4) && !ep.land.rods && ep.m[M_rod_replaced]==1 && !p.gold &&
            salt_beside(tile,ep.bar_at) && ep.bar_mp==BARONESS_MP-tile_cost[4+travel_terrain[ep.bar_at]];
}
EXPORT void seal_post_checks(int *result,const int *policy,u32 *path) {
    int t=threadIdx.x,*out=result+32*t;
    Random r(t,991);
    Agent agent{nullptr,policy,1,path+t,32};
    Party p;
    Episode ep;
    salt_begin(p,ep);
    int mp=p.moves(),f=t%N_TOWNS;
    out[0]=p.count(1)==2 && p.count(3)==1 && !salt_transfer(p,ep,SALT_SLOT,true);
    out[1]=!seal_town_hire(p,ep,f,0) && !seal_town_take_mask(p,ep,f);
    salt_capture(p,ep,f,mp);
    int stock=p.count(1),gold=p.gold;
    out[2]=ep.owned(f) && seal_town_hire(p,ep,f,0) && p.gold==gold-price[0];
    Party &guard=ep.towns[f];
    int i=first(guard.live());
    if(i<0) return;
    guard.hp.set(i,0);
    out[3]=!seal_town_take_mask(p,ep,f) && !seal_town_take(p,ep,f,i);
    guard.hp.set(i,17);guard.set_xp(i,41);
    ep.pos=HOME;
    out[4]=!seal_town_take(p,ep,f,i) && !seal_town_offers(p,ep,f);
    clan_capture(ep,p,f);
    out[5]=ep.owned(f) && !ep.lost;
    ep.pos=city_gate[f];
    int dest=salt_transfer_slot(guard,p,i,true);
    out[6]=dest>=0 && seal_town_take_mask(p,ep,f)==bit(i) && seal_town_take(p,ep,f,i) &&
        !guard.load && !guard.id(i) && !guard.exp(i) && p.id(dest)==offer[0] &&
        p.life(dest)==17 && p.exp(dest)==41 && p.gold==gold-price[0] &&
        !seal_town_take(p,ep,f,i) && mp==p.moves() && ep.m[M_town_transfers]==1;
    ep.pos=HOME;
    clan_capture(ep,p,f);
    out[7]=!ep.owned(f) && !ep.lost && !seal_town_take_mask(p,ep,f);
    salt_capture(p,ep,f,mp);
    out[8]=ep.owned(f) && ep.m[M_town_captures]==1 && p.count(1)==stock &&
           seal_town_hire(p,ep,f,0);
    ep.pos=HOME;
    guard.hp.set(first(guard.live()),1);
    int attacker=SEAL_ESCORT1,index=salt_mobile_index[attacker];
    clan_engage(ep,p,r,index,false,f);
    out[9]=salt_next_defense(p,ep)==attacker && ep.defense_town==f && ep.defending &&
           ep.defender_armor==city_rest[ep.town_level(f)];
    int hp=p.life(p.leader);
    salt_battle<false>(attacker,0,true,p,agent,r,ep,mp);
    out[10]=!ep.lost && hp==p.life(p.leader) && ep.reserve.life(SALT_SLOT)==900 &&
            ep.defense_town<0 && !ep.defending && ep.m[M_town_defenses]==1 &&
            ep.m[M_town_losses]==1 && !ep.owned(f) && !guard.load;
}
"""


FOG=r"""
EXPORT void fog_fixtures(int *result,const int *policy,u32 *path) {
    int t=threadIdx.x, *out=result+t*32;
    Random r(t,39815);
    Agent agent{nullptr,policy,1,path+t,32};
    Party p;
    Episode ep;
    salt_begin(p,ep);
    int targets[9],other[9],mp=p.moves();
    int s=seal_menu(p,ep,targets);
    out[0]=ep.surveyed==285 && ep.mines_known()==17 && ep.posts==1 && legal[s]==269;
    out[1]=!ep.visible(SEAL_GYMNER) && targets[QUEST]<0 && !ep.near_boss() && !ep.near_empire();
    out[2]=ep.armies_visible()==(7ull<<27) && (ep.notebook&32767)==3 && !ep.site_known(0);
    NavTrial before,after;
    nav_describe(before,p,ep,s,targets);
    int planned=salt_target(ARMY,p,ep);
    int hidden=(24+(t%12))*SALT_SIZE+8+t%18;
    seal_activate(ep,SEAL_GYMNER,hidden);
    ep.ritual=true;
    ep.opened|=flag64(6);
    ep.land.rods|=bit(1);
    ep.rod_at[1]=seal_mine_pos[1]+1;
    seal_remove(ep,RUIN_FIRST);
    ep.refresh_sight(p);
    int second=seal_menu(p,ep,other);
    nav_describe(after,p,ep,second,other);
    bool same=second==s && before.party==after.party;
    for(int i=0;i<9;i++) same&=targets[i]==other[i] && before.options[i]==after.options[i];
    out[3]=same && planned==salt_target(ARMY,p,ep) && !ep.rods_visible();
    ep.learned=BOOK_DAMAGE|BOOK_SUMMON;
    for(int j=0;j<5;++j) ep.mana[j]=500;
    int cast=magic_window<false>(p,agent,r,ep,PLAN_MAGIC,SEAL_GYMNER,mp);
    out[4]=!cast && !ep.moves && !ep.m[M_cast_steps] && !ep.m[M_spell_casts];
    int start=ep.surveyed;
    ep.pos=hidden+1;
    ep.discover(ep.pos);ep.refresh_sight(p);
    int seen=seal_menu(p,ep,other);
    out[5]=ep.surveyed>start && (legal[seen]&bit(QUEST)) && other[QUEST]==hidden &&
           ep.near_boss() && ep.m[M_gymner_first_day]==1;
    int opened=ep.surveyed;
    ep.pos=HOME;
    ep.discover(HOME);ep.refresh_sight(p);
    out[6]=ep.surveyed==opened && ep.explored(hidden) && !ep.visible(SEAL_GYMNER) &&
           !(legal[seal_menu(p,ep,other)]&bit(QUEST)) && other[QUEST]<0 && !ep.near_boss();
    seal_hire_baroness(p,ep);
    ep.bar_at=hidden+1;
    ep.discover(ep.bar_at);ep.refresh_sight(p);
    out[7]=ep.visible(SEAL_GYMNER) && salt_target(QUEST,p,ep)==hidden;
    ep.bar_hp=0;
    out[8]=!ep.visible(SEAL_GYMNER) && salt_target(QUEST,p,ep)<0 && ep.explored(hidden);
    ep.captured=1;
    ep.sync_posts();
    int town=city_gate[0];
    seal_activate(ep,SEAL_GYMNER,town);
    out[9]=ep.visible(SEAL_GYMNER) && ep.explored(town) && ep.posts==3;
    ep.levels=(ep.levels&~7)|4;
    ep.sync_posts();
    out[10]=ep.posts==17 && ep.visible(SEAL_GYMNER);
    ep.captured=0;
    ep.sync_posts();
    out[11]=!ep.visible(SEAL_GYMNER) && ep.explored(town) && !(legal[seal_menu(p,ep,other)]&bit(QUEST));
    ep.pos=town+1;ep.discover(ep.pos);ep.refresh_sight(p);
    seal_activate(ep,SEAL_GYMNER,salt_origin[SEAL_GYMNER]);
    out[12]=!ep.visible(SEAL_GYMNER) && salt_target(QUEST,p,ep)<0 && !ep.near_boss();
    ep.pos=HOME;
    int bag=salt_chest[6];
    ep.opened&=~flag64(6);ep.discover(bag);
    ep.opened|=flag64(6);ep.refresh_sight(p);
    out[13]=bool(ep.notebook&flag64(6));
    ep.discover(bag);
    out[14]=!(ep.notebook&flag64(6));
    // Chart a route, but keep the new blocker beyond every *current*
    // sight source. The Baroness stops when she can first see it.
    ep.land.rods=0;
    ep.land.resources=((1<<SALT_MINES)-1)&~bit(3);
    ep.bar_hp=100;ep.bar_at=HOME;ep.bar_mp=20;
    ep.stationary.lo=0;
    ep.moving=0;
    for(int y=1;y<SALT_SIZE-1;y++) ep.chart[y]=(1ull<<(SALT_SIZE-1))-2;
    ep.notebook|=flag64(N_BAGS+3);
    seal_activate(ep,SEAL_SOUTH,986);
    out[15]=!ep.sees(986) && seal_bar_path(ep).stop==6;
    seal_baroness_turn(p,ep);
    out[16]=ep.sees(986) && ep.bar_at==740 && ep.bar_mp==6 && ep.m[M_baroness_blocks]==1;
    // Take one known tile off the shared shortcut. Both planners must
    // find a legal route with no peek into that tile.
    ep.stationary.lo=0;ep.moving=0;ep.bar_at=HOME;
    ep.chart[14]&=~flag64(40);
    int dest=clan_access_tile(HOME,SALT_GATE+3);
    BarPath detour=seal_bar_path(ep);
    bool valid=detour.mine==3 && detour.stop>20;
    int at=HOME;
    for(int j=0;j<15;++j) {
        at+=delta[(detour.dirs>>(3*j))&7];
        valid&=ep.explored(at);
    }
    out[17]=valid && seal_chart_step(ep,dest)<8;
    // The same Duke step in 32 alternative worlds must pay exactly for
    // new terrain, including when a hidden target moves in the other direction.
    ep.bar_hp=0;
    ep.surveyed=285;
    for(int y=0;y<SALT_SIZE;++y) ep.chart[y]=seal_vision[NCELLS*SALT_SIZE+y];
    ep.pos=838;
    ep.discover(ep.pos);
    int was=ep.surveyed;
    seal_activate(ep,SEAL_GYMNER,hidden);
    agent.append(s,0,0);
    int contact=seal_move<true>(p,agent,ep,5,mp);
    out[18]=contact<0 && ep.pos==887 && ep.surveyed>was && !ep.visible(SEAL_GYMNER) &&
            (int(agent.last)>>REWARD_SHIFT)==2*(ep.surveyed-was)-4;
    int mapped=ep.surveyed;
    agent.append(s,0,0);
    seal_move<true>(p,agent,ep,2,mp);
    out[19]=ep.pos==838 && ep.surveyed==mapped && (int(agent.last)>>REWARD_SHIFT)==-4;
    ep.pos=hidden+1;
    p.hp.set(p.leader,0);
    ep.refresh_sight(p);
    out[20]=!ep.eyes && !ep.sees(hidden) && salt_target(QUEST,p,ep)<0 && ep.surveyed==mapped;
    p.hp.set(p.leader,150);
    ep.refresh_sight(p);
    out[21]=ep.eyes && ep.sees(hidden) && ep.surveyed>mapped && salt_target(QUEST,p,ep)==hidden;
}
"""


def fixtures(gpu):
    legal=march.action_mask()
    assert legal[4096:4352,:2].all() and not legal[4096:4352,2:].any()
    policy=gpu.upload(legal.argmax(axis=1).astype(np.int32))
    path=gpu.alloc(N*2*march.LIMIT*4) # actions and conditional skill / spell choices
    dest=gpu.alloc(N*32*4)
    run=gpu.prepare("fixtures",1,N,dest,policy,path)
    run()
    values=gpu.download(dest,(N,32),np.int32)
    lengths=(7,9,7,9,9,7,7,6)
    failed=[(i,j) for i in range(N) for j in range(lengths[i//4]) if values[i,j]!=1]
    if failed:
        raise AssertionError(f"Failed fixture (lane, field) {failed}")
    print(f"S100 {sum(lengths)-7} assertions in {N} CUDA lanes OK",flush=True)
    gpu.clear(dest,N*32*4)
    gpu.prepare("seal_rod_checks",1,N,dest)()
    errors=np.argwhere(gpu.download(dest,(N,32),np.int32)[:,:21]!=1)
    if len(errors):
        raise AssertionError(f"Failed rod checks {errors[:12].tolist()}")
    print(f"S100 21 rod and resource checks in {N} CUDA lanes OK",flush=True)
    gpu.clear(dest,N*32*4)
    for base,bits in ((5120,5),(5632,6)):
        masks=1+2*(np.arange(512)&((1<<bits)-1))
        np.testing.assert_array_equal(legal[base:base+512],(masks[:,None]>>np.arange(9))&1)
    gpu.prepare("seal_post_checks",1,N,dest,policy,path)()
    errors=np.argwhere(gpu.download(dest,(N,32),np.int32)[:,:11]!=1)
    if len(errors):
        raise AssertionError(f"Failed settlement checks {errors[:12].tolist()}")
    print(f"S100 11 settlement checks in {N} CUDA lanes OK",flush=True)
    gpu.clear(dest,N*32*4)
    gpu.prepare("fog_fixtures",1,N,dest,policy,path)()
    checks=gpu.download(dest,(N,32),np.int32)
    errors=np.argwhere(checks[:,:22]!=1)
    if len(errors):
        raise AssertionError(f"Failed fog fixtures {errors[:12].tolist()}")
    print(f"S100 22 vision checks in {N} CUDA lanes OK",flush=True)


def bar_route(row,origin):
    """Independent, multi-source Dijkstra using only the recorded chart."""
    from heapq import heappop,heappush
    geo=b.geography()
    allowed=b.territory()["rod_base"]>=0
    occupied=(int(row[19])|int(row[56])>>32)&1023
    known=(int(row[61])>>len(b.CHESTS))&1023
    rods=int(row[62])>>32&1023
    targets=rods if rods and int(row[8])>>48<b.ROD_COST else (known&~occupied)|rods
    chart=list(map(int,row[66:66+b.HEIGHT]))
    edges=[dy*b.WIDTH+dx for dy,dx in b.MOVES]
    def explored(at):
        return chart[at//b.WIDTH]>>(at%b.WIDTH)&1
    best,queue={},[]
    for j,m in enumerate(b.MINERAL):
        if not targets&(1<<j):
            continue
        rod=int(row[57+j//4])>>(16*(j%4))&65535
        for edge in edges:
            end=b.cell(m)+edge
            if rods&(1<<j) and rod!=end:
                continue
            if explored(end) and geo["salt_movable"][end] and allowed[end]:
                heappush(queue,(0,j,end,end))
    while queue:
        cost,j,end,at=heappop(queue)
        if at in best:
            continue
        best[at]=(cost,j,end)
        if at==origin:
            break
        total=cost+b.paths.PROFILES[1][geo["travel_terrain"][at]]
        for i,edge in enumerate(edges):
            prev=at+edge
            if prev not in best and int(geo["salt_movable"][at])&(1<<i) and explored(prev):
                heappush(queue,(total,j,end,prev))
    cost,j,end=best[origin]
    assert j==int(row[5])&0xffffffff and (int(row[56])>>28)&15==j+1
    assert end==int(row[5])>>32 and (int(row[0])&255)==86
    path=[origin]
    while path[-1]!=end:
        pos=path[-1]
        for i,edge in enumerate(edges):
            to=pos+edge
            if not int(geo["salt_movable"][pos])&(1<<i) or to not in best:
                continue
            price=b.paths.PROFILES[1][geo["travel_terrain"][to]]
            if best[to]==(cost-price,j,end):
                cost-=price
                path.append(to)
                break
        else:
            raise AssertionError(f"Bad baroness route at {pos}")
    return path


def visible_at(row,tile,bar=None):
    """Reconstruct sight independently, including support from friendly forts."""
    geo=b.geography()
    view=int(row[62])
    if int(geo["seal_post"][tile]) & (view&255):
        return True
    y,x=divmod(tile,b.WIDTH)
    if view&256:
        duke=(int(row[0])>>20)&8191
        if int(geo["seal_vision"][duke,y])>>x&1:
            return True
    return bar is not None and bool(int(geo["seal_vision"][bar,y])>>x&1)


def obstruction(row,path,bar=None):
    """Inspect known forts and the enemies visible at the current step."""
    geo=b.geography()
    remaining,moving=int(row[7]),int(row[30])>>32
    towns=int(row[19])>>41
    foes={}
    for i,g in enumerate(b.MOBILE):
        if moving&(1<<i):
            tile=(int(row[34+i//4])>>(16*(i%4)))&65535
            foes[tile]=g
            remaining&=~(1<<g)
    for g,spot in enumerate(b.PLACES):
        if remaining&(1<<g):
            tile=b.cell(spot)
            pair=int(geo["salt_at"][tile])
            if g+1 in (pair&255,pair>>8):
                foes[tile]=g
    bar=path[0] if bar is None else bar
    foes={tile:g for tile,g in foes.items() if visible_at(row,tile,bar)}
    if path[0] in foes:
        return ("occupied",path[0],foes[path[0]])
    for current,after in zip(path,path[1:]):
        if after in foes:
            return ("occupied",after,foes[after])
        f=int(geo["salt_fort"][after])-1
        if 0<=f<=len(b.CITIES) and not towns&(1<<f):
            return ("town",after,f)
        for dy,dx in b.MOVES:
            tile=after+dy*b.WIDTH+dx
            if tile not in foes or geo["salt_fort"][tile]:
                continue
            diff=abs(tile-current)
            if diff in (1,b.WIDTH-1,b.WIDTH,b.WIDTH+1):
                return ("zone",tile,foes[tile])
    if path[-1] in foes:
        return ("occupied",path[-1],foes[path[-1]])
    return None


def check_walk(row,origin,left):
    geo=b.geography()
    path=bar_route(row,origin)
    current=origin
    for i,after in enumerate(path[1:]):
        if obstruction(row,path[i:],current):
            return current,left,True
        price=b.paths.PROFILES[1][geo["travel_terrain"][after]]
        if price>left:
            break
        left-=price
        current=after
    return current,left,False


def verify_sight(record):
    events=record["rows"]
    codes=events[:,0]&255
    counts=record["stats"]
    steps=events[codes==24]
    routes=steps[:,23]==1
    assert routes.sum()==counts["nav_choices"]
    state=steps[:,5]&0xffffffff
    for x,s in zip(steps[routes],state[routes],strict=True):
        tile=int(x[63])
        if tile==0xffffffff:
            continue
        if tile>=b.N:
            tile=b.cell(b.SITES_AT[tile-b.N])
        assert int(x[66+tile//b.WIDTH])>>(tile%b.WIDTH)&1
        if 4352<=s<4608 or (march.GOAL<=s<march.LANDMARK and int(x[5])>>32 in (1,2)):
            bar=int(x[64])
            assert visible_at(x,tile,(bar&4095) if bar>>12 else None)
    goals=(state>=march.GOAL)&(state<march.LANDMARK)
    assert goals.sum()==counts["goals"]
    active=0
    for x,s,pr in zip(steps[goals],state[goals],record["probs"][goals],strict=True):
        bar=int(x[64])
        at=int(x[65])
        seen=visible_at(x,at,(bar&4095) if bar>>12 else None)
        assert seen==bool(int(x[60])>>b.GYMNER&1)
        legal=seen and bool(int(x[62])&256)
        assert bool(march.inputs()[1][int(s)]&2)==legal
        if not legal:
            assert pr[1]==0. and int(x[26])==0 and int(x[5])>>32!=1
        if int(x[5])>>32==1:
            assert legal and int(x[63])==at
        active+=legal
    assert active==counts["quest_offers"] and not counts["quest_errors"] and not counts["plan_errors"]
    assert np.count_nonzero(steps[goals,5]>>32==1)==counts["goal_1"]
    assert np.count_nonzero((state>=4864)&(state<5120))==counts["scout_orders"]
    for x in events[codes==38]:
        target=int(x[5])>>32
        if target<len(b.PLACES):
            assert int(x[60])>>target&1
    snapshots=events[np.isin(codes,[0,2,7,17,41,48,80,81,85])]
    chart=snapshots[:,66:66+b.HEIGHT]
    np.testing.assert_array_equal(chart[0],b.geography()["seal_vision"][b.N])
    assert not np.any(chart[:-1]&~chart[1:])
    assert sum(int(x).bit_count() for x in chart[-1])==counts["explored"]


def verify_replay(record):
    """Audit the independent party from recorded states, not the PPO action log."""
    events=record["rows"]
    codes=events[:,0]&255
    counts=record["stats"]
    verify_sight(record)
    for code,name in ((80,"baroness"),(82,"rod_count"),(83,"baroness_blocks"),
                      (84,"baroness_wait_gold"),(85,"baroness_fights")):
        assert np.count_nonzero(codes==code)==counts[name],name
    assert counts["rod_cost"]==b.BARONESS_COST*counts["baroness"]+b.ROD_COST*counts["rod_count"]
    assert int(events[-1,5])&0xffffffff==counts["wins"]
    assert (int(events[-1,0])>>8)&4095==counts["nights"]+1
    assert counts["wins"]==counts[f"defeat_{b.GYMNER}"]+counts["ritual_kill"]
    alive=False
    where=b.cell(b.HOME)
    last_day=-1
    deaths=replaced=spent=0
    # Event 86 stores planning data. A mine index is disjoint from the
    # garrison IDs used by the Clans' recruitment event.
    assert min(b.MIZRAEL,b.CITY_GUARD)>=len(b.MINES)
    plans=(codes==86)&((events[:,5]&0xffffffff)<len(b.MINES))
    stops=0
    for row in events[((codes>=80)&(codes<=85))|plans]:
        packed=int(row[56])
        pos,hp,mp=packed&4095,(packed>>12)&1023,(packed>>22)&63
        ours,theirs=(packed>>32)&1023,(packed>>44)&1023
        assert not ours&theirs
        code,day=int(row[0])&255,(int(row[0])>>8)&4095
        j=int(row[5])&0xffffffff
        if day!=last_day:
            left=b.BARONESS["movement"]
            last_day=day
        if code==80:
            assert not alive and pos==b.cell(b.HOME) and hp==b.BARONESS["max_hp"]
            alive=True
        else:
            assert alive
            if code==86:
                assert (pos,mp)==(where,left)
                end,remain,halt=check_walk(row,where,left)
                stops+=halt
            if code==81 and j==len(b.MINES):
                geo=b.geography()
                assert int(b.territory()["salt_touch"][where])&ours
                assert any(where+dy*b.WIDTH+dx==pos and int(geo["salt_movable"][where])>>d&1
                           for d,(dy,dx) in enumerate(b.MOVES))
                end,remain=pos,left-b.paths.PROFILES[1][geo["travel_terrain"][pos]]
            if code in (81,83,84):
                assert (end,remain)==(pos,mp), (record["mode"],record["index"],day,end,remain,pos,mp)
            if code==83:
                assert halt
            if code==81:
                used=left-remain
                assert 0<used<=left and left-used==mp, (record["mode"],record["index"],day,
                                                        where,pos,used,left,mp,int(row[6]),packed)
                spent+=used
                left=mp
            else:
                assert pos==where
            if code==82:
                y,x=divmod(pos,b.WIDTH)
                my,mx=b.MINERAL[j]
                assert max(abs(my-y),abs(mx-x))==1 and ours&(1<<j)
                replaced+=int(row[6])
            if code==84:
                assert int(row[8])>>48<b.ROD_COST
            if code==85 and not hp:
                deaths+=1
                alive=False
        assert bool(hp)==alive
        where=pos
    assert deaths==counts["baroness_dead"] and replaced==counts["rod_replaced"]
    assert spent==counts["baroness_mp"]
    assert stops==counts["baroness_blocks"]
    assert alive==bool(counts["baroness_survived"])


def check_navigation(record,weights):
    """Recompute the contextual categorical from the logged human features."""
    events=record["rows"]
    steps=events[events[:,0]&255==24]
    routed=steps[:,23]==1
    nav=steps[routed]
    if not len(nav):
        return 0.
    s=(nav[:,5]&0xffffffff).astype(int)
    bank=np.searchsorted(march.PHASES,s,side="right")-1
    w1,w2=weights[0][bank],weights[1][bank]
    h=np.tanh(np.einsum("ni,nij->nj",march.features()[s],w1))
    logits=np.einsum("ni,nij->nj",h,w2[:,:,:9])
    packed=(nav[:,24:34,None]>>np.array([0,8,16,24],np.uint64))&255
    own=packed[:,0].astype(np.float32)
    own/=[8,255,24,24]
    own[:,2:]-=1
    options=packed[:,1:].astype(np.float32)
    options[:,:,:2]-=128
    options/=[24,24,12,64]
    context=w2[:,:20,12:]
    logits+=np.einsum("ni,nai->na",own,context[:,:9])
    logits+=np.sum(options*(context[:,9:18]+context[:,18:19]),axis=-1)
    cross=options*own[:,None,[1,2,0,1]]
    logits+=np.sum(cross*context[:,19:20],axis=-1)
    logits[~march.action_mask()[s]]=-np.inf
    raw=np.exp(logits-logits.max(axis=1,keepdims=True))
    actual=record["probs"][routed]
    expected=raw/raw.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=2e-6)
    return float(np.max(np.abs(actual-expected)))


def replays(folder):
    """Replay two aligned holdout warps and save one illustrative trace per mode."""
    import replay80
    if json.loads((folder/"clock.json").read_bytes())["objective"]!=march.SEAL:
        raise ValueError("S100 run expected")
    with np.load(folder/"agent.npz",allow_pickle=False) as data:
        weights=data["w1"],data["w2"]
    for mode in ("sampled","greedy"):
        first=list(replay80.record(folder,mode,0))
        max_error=0.
        for item,repeat in zip(first,replay80.record(folder,mode,0),strict=True):
            verify_replay(item)
            max_error=max(max_error,check_navigation(item,weights))
            for name in ("rows","moves","probs"):
                np.testing.assert_array_equal(item[name],repeat[name])
            assert item["stats"]==repeat["stats"]
        def rank(item):
            s=item["stats"]
            return (s["wins"],s["baroness"]>0,s["rod_replaced"]>0,s["baroness_dead"]>0,
                    s["baroness"]>1,s["rod_count"],-s["nights"])
        example=max(first,key=rank)
        path=replay80.save(folder,example)
        print(mode,len(first),"matched, decisions",sum(len(item["moves"]) for item in first),
              "wins",sum(item["stats"]["wins"] for item in first),"route probability max error",max_error,
              "example",path,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-planters",action="store_true",help="Only test all four planter configurations")
    parser.add_argument("--output",type=Path,default=ROOT/"results/broken-seal-development")
    parser.add_argument("--observed",type=Path,default=OBSERVED,help="Folder with days.csv from SG analysis")
    parser.add_argument("--run",type=Path,help="Also cross-check two recorded warps from a finished S100 run")
    args=parser.parse_args()
    if args.check_planters:
        check_planter_modes()
        raise SystemExit(0)
    # These legacy scenario fixtures explicitly exercise both planter scripts.
    march.configure_mission(march.SEAL,100,planters="both")
    check_board()
    gpu=probe_gpu(WATCH+FIXTURES+FOG)
    try:
        fixtures(gpu)
        watch(gpu,args.output,args.observed)
    finally:
        gpu.close()
    if args.run:
        replays(args.run)
