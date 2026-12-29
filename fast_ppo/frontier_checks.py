"""Short targeted GPU checks for the 48x48 rules. No training or JAX imports."""
from pathlib import Path
import numpy as np
from cuda_driver import Cuda
import frontier as f
import frontier_map as board

# Invoke actual device functions with constructed boundary states, including
# non-default layouts which a high-win policy might almost never visit.
PROBES = r"""
EXPORT void cases(int *out, const int *fallback) {
    if(threadIdx.x) return;
    Episode ep;
    Party p;
    Random rng(17,89);
    Agent agent{nullptr,fallback,1,nullptr,0};
    int c=0;
    #define CHECK(x) out[c++]=((x)?0:__LINE__)
    CHECK(mitigated(25,50)==13);
    CHECK(mitigated(100,35,true)==33);
    CHECK(mitigated(100,85,true)==10);
    CHECK(mitigated(99,95)==10);
    CHECK(mitigated(10,30)==7);
    CHECK(mitigated(0,30)==0);
    Combat paladin(26,p);
    CHECK(paladin.sword(1,3)==1 && paladin.sword(4,3)==0);
    CHECK(paladin.sword(0,2)==2);
    paladin.wound(0,25,ep);
    CHECK(lane(paladin.foes,0)==157 && lane(paladin.foes,1)==40);
    CHECK(paladin.targets(1)==23);
    CHECK(p.capacity()==3 && !hire_mask(p,ep));
    p.place(1,2,100,647);
    CHECK(!hire_mask(p,ep));
    grant_xp(p,ep,1,5,false);
    CHECK(p.level()==3 && p.capacity()==4 && p.life(1)==180);
    CHECK(hire_mask(p,ep)==2);
    ep.pos=HOME+1;
    CHECK(!hire_mask(p,ep));
    ep.pos=HOME;
    CHECK(!enlist(p,ep,2));
    p.place(1,6,0,1234);
    CHECK(p.capacity()==5 && !p.alive() && p.price_mp()==4);
    CHECK(hire_mask(p,ep)==2);
    CHECK(swap_pair(p,ep,0,5) && !swap_pair(p,ep,5,0));
    CHECK(!enlist(p,ep,3) && hire_mask(p,ep)==23);
    p.shrine=1;
    CHECK(hire_mask(p,ep)==31);
    CHECK(enlist(p,ep,2) && p.id(0)==22 && p.id(3)==0 && !p.vacant());
    CHECK(p.life(0)==90 && p.gold==320 && !hire_mask(p,ep));
    CHECK(!swap_pair(p,ep,3,0) && !treat(p,ep,4,3));
    CHECK(swap_pair(p,ep,3,4) && p.large()==2 && p.id(4)==0 && p.leader==0);
    CHECK(p.id(3)==12 && p.exp(0)==1234 && !p.alive());
    CHECK(treat(p,ep,4,0) && p.life(0)==1 && p.price_mp()==2);
    CHECK(!treat(p,ep,4,0) && potion_count(p,4)==2);
    CHECK(treat(p,ep,1,0) && p.life(0)==51 && potion_count(p,1)==2);
    CHECK(swap_pair(p,ep,0,2) && !swap_pair(p,ep,0,3) && p.life(2)==51 && p.exp(2)==1234);
    p.recover(0);
    CHECK(p.swaps==0 && p.used==0 && p.life(2)==96);
    CHECK(!treat(p,ep,5,4));
    p.place(1,22,0,40);
    ep.pos=HOME+1;
    CHECK(!treat(p,ep,6,1));
    ep.pos=HOME;
    CHECK(treat(p,ep,6,1) && p.life(1)==1 && p.exp(1)==40 && p.gold==220);
    CHECK(treat(p,ep,5,1) && p.gold==131 && p.life(1)==90);
    p.place(0,10,40);
    p.gold=5;
    CHECK(treat(p,ep,5,0) && p.gold==1 && p.life(0)==42);
    CHECK(!treat(p,ep,5,0));
    Combat test(9,p);
    hit<false>(test,p,agent,ep,1,100,false);
    CHECK(p.life(1)==30);
    test.defending=2;
    hit<false>(test,p,agent,ep,1,50,false);
    CHECK(p.life(1)==15);
    CHECK(test.active==47 && test.foe_slots(3)==3 && test.targets(1)==7);
    Turns order;
    order.start(test,p,rng);
    CHECK(order.regular==7);
    order.wait(0);
    order.wait(3);
    CHECK(order.at(7)==0 && order.at(8)==3);
    CHECK((legal[tactical_id(0,test,p,1,false,false)]&128)!=0);
    CHECK((legal[tactical_id(0,test,p,1,false,true)]&128)==0);
    // A three-cell enemy line with a two-cell troll has three actual targets.
    p=Party{};
    Combat troll(23,p);
    CHECK(troll.foe_slots(7)==7 && troll.sword(0,7)==3 && troll.sword(2,7)==6);
    attack(4,0,0,troll,p,rng,ep);
    CHECK(lane(troll.foes,1)>=330 && lane(troll.foes,1)<=350);
    Combat dragon(DRAGONS,p);
    attack(4,0,0,dragon,p,rng,ep);
    CHECK(lane(dragon.foes,0)==600);
    // The test policy always chooses retreat. The slot stays targetable
    // through the next opponent attack and only then finishes retreat.
    turn<false>(0,false,0,order,dragon,p,agent,rng,ep);
    CHECK(dragon.fleeing==1 && (dragon.active&1) && !dragon.escaped);
    dragon.share=200;
    hit<false>(dragon,p,agent,ep,0,10,false);
    turn<false>(0,false,1,order,dragon,p,agent,rng,ep);
    CHECK(dragon.escaped==1 && !(dragon.active&1) && p.life(0)==110);
    CHECK(p.exp(0)==94 && p.id(0)==8);
    ep=Episode{};
    p=Party{};
    int result=battle<false>(0,p,agent,rng,ep);
    CHECK(result==0 && ep.m[M_retreats]==1 && ep.m[M_escaped]>0 && p.hp && (ep.remaining&1));
    Combat again(0,p);
    CHECK(lane(again.foes,0)==200 && again.active==p.live());
    ep.pos=26*48+16;
    CHECK(collect_bags(p,ep)==4 && p.claw() && !collect_bags(p,ep));
    Combat equipped(0,p);
    CHECK(equipped.hero_attack(1,p)==70 && equipped.speed(1,p)==75);
    ep.pos=10*48+24;
    CHECK(collect_bags(p,ep)==1 && potion_count(p,4)==5 && !collect_bags(p,ep));
    ep.pos=37*48+17;
    CHECK(collect_bags(p,ep)==2 && potion_count(p,4)==7 && !collect_bags(p,ep));

    // Test the same move function that the rollouts use, including the
    // final fractional movement point and a post-retreat second contact.
    p=Party{};
    ep=Episode{};
    int mp=7;
    ep.pos=24*48+21;
    CHECK(enter_tile(p,ep,25*48+21,mp)==0 && ep.pos==25*48+21 && mp==5);
    CHECK(enter_tile(p,ep,25*48+22,mp)==0 && ep.pos==25*48+21 && mp==5);
    CHECK(enter_tile(p,ep,26*48+21,mp)==0 && ep.pos==25*48+21 && mp==5);
    CHECK(enter_tile(p,ep,24*48+21,mp)==-1 && mp==3);
    ep.remaining&=~1ull;
    CHECK(enter_tile(p,ep,25*48+21,mp)==-1 && mp==1);
    CHECK(enter_tile(p,ep,26*48+21,mp)==-1 && mp==0);
    // Death still consumes leadership and blocks a large hire.
    ep.pos=HOME;
    p.place(1,6,225);
    p.place(0,8,0);
    CHECK(p.vacant()==2 && !(hire_mask(p,ep)&4));
    p.place(2,8,74,63);
    CHECK(swap_pair(p,ep,0,5) && p.life(5)==0 && p.id(5)==8);
    CHECK(p.vacant()==2 && (hire_mask(p,ep)&4));
    CHECK(enlist(p,ep,4) && p.id(0)==25 && !p.id(3));
    p.pit=1;
    grant_xp(p,ep,0,500,false);
    CHECK(p.id(0)==26 && p.life(0)==270 && !p.vacant() && !p.id(3));
    CHECK(swap_pair(p,ep,3,2) && p.id(2)==26 && p.id(3)==8 && p.life(0)==74 && p.exp(0)==63);
    // Actual armored blow on the occupied half and one AOE per real entity.
    Combat splash(DRAGONS,p);
    int saved=p.life(2);
    enemy_turn<false>(0,0,splash,p,agent,rng,ep);
    CHECK(saved-p.life(2)<=65 && p.life(5)==0 && p.id(5)==0);
    CHECK(p.life(3)==0 && p.id(3)==8);
    Combat big(36,p);
    CHECK(big.enemy(0)==24 && big.protected_damage(0,100)==35);
    big.enemy_guard=1;
    CHECK(big.protected_damage(0,100)==18);
    big.imp=1;
    CHECK(big.protected_damage(0,100)==50 && big.strength(0)==30);
    // Armor from a city belongs to its two defending formations only.
    ep=Episode{};
    p=Party{};
    Combat outside(CITY_FIRST,p),inside(CAMPS,p);
    CHECK(outside.protected_damage(0,100)==90 && inside.protected_damage(0,100)==90);
    Combat fortified(CITY_FIRST+1,p),garrison(CAMPS+1,p);
    CHECK(fortified.protected_damage(0,100)==80 && garrison.protected_damage(0,100)==80);
    CHECK(fortified.armor(0,p)==0);
    // The enemy master should fill both complete columns with large units
    // and the sole single cell with a single-slot unit.
    Combat master(MASTER,p);
    CHECK(alive_enemies(master.foes)==1 && master.slot(0)==4);
    enemy_turn<false>(0,0,master,p,agent,rng,ep);
    CHECK(ep.m[M_summons]==3 && ep.m[M_large_summons]==2);
    CHECK(master.foe_slots(alive_enemies(master.foes))==23 && master.summoned==14);
    CHECK(unit_size[master.enemy(1)]==2 && unit_size[master.enemy(2)]==1);
    CHECK(unit_size[master.enemy(3)]==2 && lane(master.foes,3)==unit_hp[master.enemy(3)]);
    CHECK(!summon(master,rng,ep) && master.sword(1,15)==14);
    CHECK((legal[tactical_id(1,master,p,14,false,false)]&63)==14);
    int actions=ep.enemy_actions;
    enemy_turn<false>(1,0,master,p,agent,rng,ep);
    CHECK(ep.enemy_actions==actions);
    master.fresh=0;
    Turns master_queue;
    master_queue.start(master,p,rng);
    CHECK(master_queue.regular==8);
    master.wound(3,1000,ep);
    master.credit(15);
    CHECK(!master.share && !lane(master.foes,3));
    CHECK(summon(master,rng,ep)==1 && unit_size[master.enemy(3)]==2);
    CHECK(master.fresh==8 && lane(master.foes,3)==unit_hp[master.enemy(3)]);
    master.wound(0,999,ep);
    master.credit(15);
    CHECK(!master.foes && master.share==1085/4);
    // Armor potions on a large creature cannot target its second cell.
    // The cap applies before defending. Swapping and leveling carry the buff.
    ep=Episode{};
    p=Party{};
    p.place(1,6,225);
    CHECK(swap_pair(p,ep,0,5) && enlist(p,ep,2));
    p.inv+=2u<<16;
    CHECK(!drink(p,ep,0,3) && drink(p,ep,0,0) && !drink(p,ep,0,0));
    CHECK(potion_count(p,5)==1 && p.buffs(0)==1 && !p.buffs(3));
    Combat plated(0,p);
    CHECK(plated.armor(0,p)==90);
    hit<false>(plated,p,agent,ep,0,100,false);
    CHECK(p.life(0)==80);
    CHECK(swap_pair(p,ep,3,4) && !p.buffs(0) && p.buffs(1)==1 && p.large()==2);
    p.spire=1;
    grant_xp(p,ep,1,400,false);
    CHECK(p.id(1)==23 && p.buffs(1)==1 && !p.buffs(4));
    p.recover(0);
    Combat rested(0,p);
    CHECK(!p.elixirs && rested.armor(1,p)==60);
    Combat elite(ELITE,p);
    CHECK(alive_enemies(elite.foes)==15 && elite.foe_slots(15)==23);
    CHECK(legal[tactical_id(1,elite,p,15,false,false)]==64+128+256+15);
    // The top bit must survive the 65 other battles. No adjacency attack.
    ep=Episode{};
    p=Party{};
    CHECK(MIZRAEL==63 && BATTLES==66 && __popcll(ep.remaining)==64);
    CHECK(defenders(MIZRAEL,ep)==MIZRAEL && legal[CAPITAL_ID+255]==3);
    Combat guardian(MIZRAEL,p);
    CHECK(guardian.enemy(0)==U_MIZRAEL && guardian.slot(0)==1 && lane(guardian.foes,0)==900);
    CHECK(guardian.fortification==50 && guardian.protected_damage(0,100)==10);
    CHECK(guardian.strength(0)==250 && guardian.enemy_speed(0)==90 && guardian.role(0)==2);
    CHECK(guardian.armor(1,p)==0);
    int ap=20;
    ep.pos=EMPIRE_GATE+2*48;
    CHECK(enter_tile(p,ep,EMPIRE_GATE+48,ap)==-1 && ep.near_empire());
    CHECK(enter_tile(p,ep,EMPIRE_GATE,ap)==MIZRAEL && ep.pos==EMPIRE_GATE+48);
    p.place(1,1,0);
    CHECK(enter_tile(p,ep,EMPIRE_GATE,ap)==-1 && ep.pos==EMPIRE_GATE+48);
    p=Party{};
    for(int j=0;j<MIZRAEL;j++){
        victory(j,defenders(j,ep),ep);
        if(j>=CITY_FIRST) victory(j,defenders(j,ep),ep);
    }
    CHECK(!ep.clear && ep.victories==65 && ep.remaining==flag64(MIZRAEL));
    victory(MIZRAEL,MIZRAEL,ep);
    CHECK(ep.clear && !ep.remaining && ep.victories==66 && ep.pos==EMPIRE_GATE);
    ep=Episode{};
    victory(MIZRAEL,MIZRAEL,ep);
    CHECK(!ep.clear && ep.victories==1 && __popcll(ep.remaining)==63);
    out[255]=c;
}
"""

def rules():
    base=Path(__file__).parent
    core=f.tables()+"\n".join((base/x).read_text(encoding="utf-8") for x in
                              ("agent.cuh",*f.HEADERS,f.SOURCE))+"\n"
    gpu=Cuda()
    try:
        gpu.build(core+PROBES, ["-DREST_HP=96","-DCAST_HP=80","--diag-suppress=177"])
        f.upload(gpu)
        output=gpu.alloc(256*4)
        greedy=gpu.upload(np.full(f.STATES,8,dtype=np.int32))
        gpu.prepare("cases",1,32,output,greedy)()
        result=gpu.download(output,256)
        lines=(core+PROBES).splitlines()
        errors=[(i+1,lines[n-1]) for i,n in enumerate(result[:result[-1]]) if n]
        if errors or result[-1]<40:
            raise RuntimeError(f"Failed probes {errors}")
        print(f"{result[-1]} GPU checks passed on {gpu.name}")
    finally:
        gpu.close()

def paths():
    g=board.geography()
    # Independently follow every compass one step. Repetition strictly decreases
    # distance until the goal's activation region, including all eight diagonals.
    for i,goal in enumerate(board.GOALS):
        d=g['distance'][i]
        src=np.flatnonzero(~g['blocked'] & (d>0))
        a=g['bearing'][i,src]
        delta=np.array([y*board.WIDTH+x for y,x in board.MOVES[:8]])
        if np.any((g['legal'][src]>>a)&1==0) or np.any(d[src+delta[a]]!=d[src]-1):
            raise ValueError(f"Unreachable {i} {goal}")
    free=np.flatnonzero(~g["blocked"])
    packed=g["field"][:,free]
    facing=g["bearing"][:,free]
    if not np.array_equal(facing,(packed>>13)&7):
        raise ValueError("Invalid compass")
    gate=board.cell(board.EMPIRE_GATE)
    empire=list(map(board.cell,board.EMPIRE-{board.EMPIRE_GATE}))
    if g['blocked'][gate] or not g['blocked'][empire].all():
        raise ValueError("Imperial capital must occupy 24 cells and a gate")
    if list(np.flatnonzero(g['zone']==board.MIZRAEL))!=[gate]:
        raise ValueError("The guardian only defends the gate")
    near=free[g["distance"][board.MIZRAEL,free]==1]
    incoming=g["bearing"][board.MIZRAEL,near]
    if not np.all((g["gates"][near]>>(2*incoming)&3)==3) or not np.all(g["danger"][near]==board.MIZRAEL):
        raise ValueError("Imperial gate access or preparation window is missing")
    for r in range(8):
        d=np.asarray(board.TURN)[facing,r]
        if np.any((((packed<<1)|1)>>r)&1 != ((g["legal"][free]>>d)&1)):
            raise ValueError("Direction mask mismatch")
        src=free[(g["legal"][free]>>r)&1!=0]
        expected=1+g["distance"][:,src+delta[r]].astype(int)-g["distance"][:,src]
        if not np.array_equal(expected,(g["field"][:,src]>>(16+2*r))&3):
            raise ValueError("Distance cost mismatch")
    for j,(a,b) in enumerate(board.RANK_GROUPS):
        distance=g["distance"][a:b].T
        decoded=np.zeros_like(distance)
        for i in range(5):
            code=g["ranks"][:,j,i,None]>>np.arange(b-a)
            decoded+=((1-(code&1))*(16>>i)).astype(np.uint8)
        if not np.array_equal(np.argsort(decoded),np.argsort(distance,kind="stable")):
            raise ValueError("Rank or tie break mismatch")
    for k,tiles in (("trainer",board.LESSONS),("shop",board.COUNTER)):
        if set(np.flatnonzero(g[k]))!=set(map(board.cell,tiles)):
            raise ValueError(f"{k} interaction tiles mismatch")
    for j,c in enumerate(board.CITIES):
        if list(np.flatnonzero(g["zone"]==board.CITY_FIRST+j))!=[board.cell(c.gate)]:
            raise ValueError("Cities require direct engagement")
    print("All",board.GOAL_COUNT,"goals reachable, including cities and the Imperial gate")

if __name__=="__main__":
    paths()
    rules()
