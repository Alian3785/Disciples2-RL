"""Observations, masks, training counters and CUDA inputs for the 48x48 arena."""
from functools import lru_cache
import hashlib
import numpy as np

from expedition import M_COST, C_COST, OPTIONS, PATHS
import frontier_map as board

NAME = "frontier"
SOURCE = "frontier.cu"
HEADERS = ("frontier_party.cuh","frontier_battle.cuh")
SQUADS = board.SQUADS
MAX_DAYS = 195
LIMIT = 5000
MAX_MAP_STEPS = MAX_BATTLE_STEPS = LIMIT
PATH_BYTES = 4
COMBAT_HEAD = 0
COMBAT_OUTPUTS = 9
# Each range is a finite set of observations of one decision. Unused rows
# still have a valid mask. No Cartesian product of phases or game states.
MOVE = 0
GOAL = MOVE+256*8
LANDMARK = GOAL+512*16
FIELD = LANDMARK+512*16
SLOT = FIELD+256*36
HIRE = SLOT+64*7*9
TONIC = HIRE+64
SHOP = TONIC+256
TRAINER = SHOP+384  # 11 x 4 x 2 possible stocks, four gold brackets
BUILD = TRAINER+((5**6+63)//64)*64  # six slots, unavailable or 4..7 gold per XP
COPY = BUILD+64*4*10
CAPITAL = COPY+256
NAV = CAPITAL+256
STATES = NAV+64*7*32
PHASES = (MOVE,GOAL,LANDMARK,FIELD,SLOT,HIRE,TONIC,SHOP,TRAINER,BUILD,COPY,CAPITAL,NAV)
BANKS = len(PHASES)
assert all(a%64==0 for a in (*PHASES,STATES))
assert STATES<=65536

EXTRA_COUNTERS = (
    "upgrades","houses","spent","swaps","waits","retreat_orders","escaped","retreats","forced",
    "potion_50","potion_100","potion_200","potion_life","temple_heal","temple_revive",
    "temple_cost","bag0","bag1","artifact","bag3","bag4","bag5","bag6","bag7","artifact_hits","returns","hires","big_hires",
    "hire_0","hire_1","hire_2","hire_3","hire_4","leadership_4","leadership_5","duke_levels",
    "deaths","armored_victories","armored_damage_blocked","large_victories","dragon_wins",
    "white_wins","blue_wins","black_wins","dragon_encounters","goals","walks","field_orders",
    "decision_limit","loss_start","loss_middle","loss_heavy","loss_outer","loss_boss",
    "early","middle","heavy","outer","bosses","repeat_battles","full_formation",
    "alive_leader","battle_count","move_toward","xp","big_kills","big_hits",
    "first_recruit_win","revival_win","chest_win","artifact_win","boss_ready","sword_blocked",
    "hire_cost","potion_healed","temple_healed","first_promotion","paladins","fire_casters",
    "swapped_win","waited_win","retreated_win","paid_win","level_six_win",
    "guard0","guard1","city0","city1","city_hires","city_revives","city_heals",
    "master_wins","elite_wins","master_fights","elite_fights","loss_master","loss_elite","loss_city",
    "summons","large_summons","merchant_visits","purchases","buy_healing","buy_invulnerability",
    "buy_accuracy","shop_cost","use_invulnerability","use_accuracy","use_strength","use_speed",
    "elite_ready","elite_ready_wins","buffed_fights","buffed_wins","elite_entry_count",
    "trainer_visits","lessons","training_xp","training_cost","hero_lessons",
    "empire_goals","mizrael_episodes","mizrael_fights","mizrael_wins","loss_mizrael",
    "mizrael_retreats","mizrael_first_wins","mizrael_first_level","mizrael_first_units",
    "mizrael_first_incubi","mizrael_first_armor","mizrael_first_armored_incubi",
    "mizrael_first_accuracy_incubi","mizrael_first_protected_pair","mizrael_first_damage",
    "mizrael_peak_damage","mizrael_rounds","mizrael_half","mizrael_last","other_clear",
    "end_incubi","end_knights","end_two_incubi","wins_two_incubi",
)

def extra_metrics(a,n):
    defeated_by_kind=("early","middle","heavy","outer","bosses","guard0","guard1",
                      "city0","city1","master_wins","elite_wins","mizrael_wins")
    losses=("loss_start","loss_middle","loss_heavy","loss_outer","loss_boss","loss_master",
            "loss_elite","loss_city","loss_mizrael")
    purchases=[a["buy_"+k] for k in board.WARES]
    if not (a["defeated"]==sum(a[k] for k in defeated_by_kind)
            and a["lost"]==sum(a[k] for k in losses)
            and all(a["wins"]<=a[f"city{i}"]<=a[f"guard{i}"]<=n for i in range(2))
            and a["wins"]<=a["master_wins"]<=min(n,a["master_fights"])
            and a["wins"]<=a["elite_wins"]<=min(n,a["elite_fights"])
            and a["wins"]<=a["mizrael_wins"]<=a["mizrael_half"]<=a["mizrael_episodes"]<=min(n,a["mizrael_fights"])
            and a["wins"]<=a["other_clear"]<=n
            and a["mizrael_last"]<=min(a["other_clear"],a["mizrael_episodes"])
            and a["loss_mizrael"]+a["mizrael_wins"]<=a["mizrael_episodes"]
            and a["mizrael_retreats"]+a["loss_mizrael"]+a["mizrael_wins"]<=a["mizrael_fights"]
            and a["mizrael_first_wins"]<=a["mizrael_episodes"]*(len(SQUADS)-1)
            and a["mizrael_first_damage"]<=a["mizrael_peak_damage"]<=board.UNITS[board.ID[board.GUARDIAN_KEY]].hp*a["mizrael_episodes"]
            and a["mizrael_first_armored_incubi"]<=min(a["mizrael_first_incubi"],a["mizrael_first_armor"])
            and a["wins_two_incubi"]<=min(a["wins"],a["end_two_incubi"])
            and a["elite_ready_wins"]<=min(a["elite_ready"],a["elite_wins"])
            and a["elite_ready"]<=a["elite_fights"] and a["elite_entry_count"]<=6*a["elite_fights"]
            and a["elite_wins"]-a["elite_ready_wins"]<=a["elite_fights"]-a["elite_ready"]
            and a["large_summons"]<=a["summons"]
            and a["hires"]==sum(a[f"hire_{i}"] for i in range(5))
            and a["hires"]+a["big_hires"]<=a["leadership_4"]+a["leadership_5"]
            and a["bosses"]==sum(a[k] for k in ("dragon_wins","blue_wins","white_wins","black_wins"))
            and all(a[k]<=n for k in ("bag0","bag1","artifact","bag3","bag4","bag5","bag6","bag7"))
            and a["spent"]<=400*n+100*a["nights"]
            and sum(purchases)==a["purchases"]
            and all(q<=n*s for q,s in zip(purchases,board.STOCK,strict=True))
            and sum(q*c for q,c in zip(purchases,board.COSTS,strict=True))==a["shop_cost"]
            and a["shop_cost"]+a["temple_cost"]+a["hire_cost"]+a["training_cost"]<=a["spent"]
            and a["hero_lessons"]<=a["lessons"]<=a["training_xp"]
            and 4*a["training_xp"]<=a["training_cost"]<=7*a["training_xp"]
            and a["city_hires"]<=a["hires"] and a["city_revives"]<=a["temple_revive"]
            and a["deaths"]-a["temple_revive"]-a["potion_life"]==4*n+a["hires"]-a["survivors"]
            and a["map"]+a["battle"]<=LIMIT*n):
        raise RuntimeError(f"Inconsistent frontier totals: {a}")
    consumed=("potion_50","potion_100","potion_200","potion_life",
              "use_invulnerability","use_accuracy","use_strength","use_speed")
    for i,k in enumerate(consumed):
        found=sum(a[f"bag{j}"]*loot[i] for j,loot in enumerate(board.LOOT) if j!=2)
        bought=a.get("buy_"+board.POTIONS[i],0)
        if a[k]>n*board.INITIAL[i]+found+bought:
            raise RuntimeError(f"Inventory accounting mismatch for {board.POTIONS[i]}")
    reached=max(1,a["mizrael_episodes"])
    return dict(beat_mizrael=a["mizrael_wins"]/n,reached_mizrael=a["mizrael_episodes"]/n,
                cleared_others=a["other_clear"]/n,mizrael_damage=a["mizrael_peak_damage"]/reached,
                mizrael_entry=a["mizrael_first_wins"]/reached,mizrael_armor=a["mizrael_first_armor"]/reached,
                mizrael_incubi=a["mizrael_first_incubi"]/reached,
                mizrael_protected_pair=a["mizrael_first_protected_pair"]/reached,
                lessons=a["lessons"]/n,training_xp=a["training_xp"]/n,cities=(a["city0"]+a["city1"])/n,merchant_purchases=a["purchases"]/n,
                beat_master=a["master_wins"]/n,beat_elite=a["elite_wins"]/n,
                invulnerability_used=a["use_invulnerability"]/n,houses=a["houses"]/n,upgrades=a["upgrades"]/n,beat_dragon=a["dragon_wins"]/n,
                beat_black=a["black_wins"]/n,level=a["duke_levels"]/n,
                hires=a["hires"]/n,revivals=(a["potion_life"]+a["temple_revive"])/n,
                artifact=a["artifact"]/n,waits=a["waits"]/n,swaps=a["swaps"]/n,
                retreats=a["retreats"]/n,decision_limit=a["decision_limit"]/n)


@lru_cache(maxsize=1)
def inputs():
    # Each phase uses its own MLP. A constant input and 24 context features per row.
    x=np.zeros((STATES,32),np.float32)
    allowed=np.zeros(STATES,np.uint16)
    def rows(start,end,phase):
        x[start:end,phase]=2.
        return x[start:end],np.arange(end-start),allowed[start:end]
    def bits(f,start,value,width):
        f[:,start:start+width]=(value[:,None]>>np.arange(width))&1

    f,q,m=rows(MOVE,GOAL,0)
    m[:]=(q&255)|256
    bits(f,8,m,8)
    f[:,8:16]*=.25
    severity=(q>>8)&3
    f[q,16+severity]=1.
    f[:,20]=q>>10
    f[:,21]=1-(q>>10)
    f[:,24]=severity/3.
    f[:,25]=1.-f[:,24]
    f[:,26]=(severity>0)&((q>>10)==1)
    f[:,27]=(severity==0)
    for start,end,phase in ((GOAL,LANDMARK,1),(LANDMARK,FIELD,2)):
        f,q,m=rows(start,end,phase)
        m[:]=np.maximum(q&511,1)
        bits(f,8,m,9)
        bits(f,17,q>>9,4)
        f[:,21]=1-((q>>9)&1)
    f,q,m=rows(FIELD,SLOT,3)
    m[:]=1+2*(q&255)
    bits(f,8,m>>1,8)
    flags=q>>8
    f[q,16+flags%3]=1  # health bands
    f[:,19]=(flags//3)%2
    f[q,20+flags//6]=1 # field, settlement, shop, trainer, special encounter
    f[:,26]=(m&14)!=0
    f[:,27]=(m&16)!=0
    f,q,m=rows(SLOT,HIRE,4)
    m[:]=np.maximum(q&63,1)
    bits(f,8,m,6)
    f[q,14+(q//64)%7]=1
    f[q,21+q//448]=1
    f,q,m=rows(HIRE,TONIC,5)
    m[:]=np.maximum(q&31,1)
    bits(f,8,m,5)
    f[:,13]=q>>5  # choose between paid healing and paid revival
    f,q,m=rows(TONIC,SHOP,6)
    m[:]=np.maximum(q&15,1)
    bits(f,8,m,4)
    bits(f,12,q>>4,4)
    f,q,m=rows(SHOP,TRAINER,7)
    stock=np.column_stack((q%11,(q//11)%4,(q//44)%2))
    cash=np.array([0,*sorted(board.COSTS)])[np.minimum(q//88,3)]
    prices=np.asarray(board.COSTS)
    buy=(stock>0)&(cash[:,None]>=prices)
    # Only open this submenu if at least one product is available. The upper
    # padding rows in this bank cannot be addressed by any episode.
    m[:]=np.maximum((buy*(1<<np.arange(3))).sum(1),1)
    f[:,8:11]=buy
    f[:,11:14]=stock/np.asarray(board.STOCK)
    f[:,14:17]=prices/1000.
    f[:,17]=cash/max(prices)
    f,q,m=rows(TRAINER,BUILD,0)
    # Base-5 slot digits 1..4 encode exact prices 4..7. The menu exposes
    # every eligible slot, including the leader and front of a large unit.
    digits=(q[:,None]//(5**np.arange(6)))%5
    eligible=digits>0
    m[:]=np.maximum((eligible*(1<<np.arange(6))).sum(1),1)
    f[:,8:14]=eligible
    f[:,14:20]=np.where(eligible,(digits+3)/10.,0.)
    f,q,m=rows(BUILD,COPY,0)
    m[:]=1+2*(q&63)
    bits(f,8,m>>1,6)
    f[q,14+((q>>6)&3)]=1
    f[q,18+q//256]=1
    f,q,m=rows(COPY,CAPITAL,1)
    # Six allies, enemy submenu, skip. Enemy list uses the second half.
    m[:]=np.where(q<128,(q&127)|128,np.maximum(1,q&63))
    bits(f,8,m,8)
    f[:,16]=q>=128
    # Destination 7 opens this menu only when both capitals are reachable.
    # Flags encode the condition of our army, inventory and clearance milestones.
    f,q,m=rows(CAPITAL,NAV,3)
    m[:]=3
    bits(f,8,q,8)
    f[:,16:24]=1-f[:,8:16]
    f,q,m=rows(NAV,STATES,2)
    # Six distinct enemies, defend, wait once, withdraw. AOE uses one attack.
    flags=q//448
    m[:]=(q&63)|64|256|(128*(1-(flags&1)))
    bits(f,8,m,6)
    f[q,14+((q>>6)%7)]=1.  # lethal target or top priority, 0 if unreachable
    bits(f,21,flags,5)
    f[:,27]=(m&63)!=0
    f[:,28]=(m&63)==0
    f[:,29]=1-f[:,25]
    f[:,30]=1-f[:,21]
    f[:,31]=1.
    return x,allowed

def features():
    return inputs()[0]

def action_mask():
    return (inputs()[1][:,None]&(1<<np.arange(9)))!=0

def buffers():
    geo=board.geography()
    return dict(legal=inputs()[1],site_at=geo["site"],zone_at=geo["zone"],
                pickups=geo["bags"],field=geo["field"],ranks=geo["ranks"],
                shop_access=geo["shop"],trainer_access=geo["trainer"],gated_steps=geo["gates"],danger_at=geo["danger"])

def upload(gpu):
    for name,data in buffers().items():
        gpu.upload_global(name,data)

def signature(source):
    """Include uploaded map data and features, not only the NVRTC binary."""
    digest=hashlib.sha256(source.encode())
    digest.update(features().tobytes())
    for data in buffers().values():
        digest.update(data.tobytes())
    return digest.hexdigest()

def tables():
    pack=board.pack
    u=board.UNITS
    geo=buffers()
    const=dict(STATES=STATES,TRAJECTORY=LIMIT,NAV=NAV,STATE_BITS=16,
               GOAL_ID=GOAL,LANDMARK_ID=LANDMARK,FIELD_ID=FIELD,SLOT_ID=SLOT,HIRE_ID=HIRE,
               TONIC_ID=TONIC,SHOP_ID=SHOP,TRAINER_ID=TRAINER,BUILD_ID=BUILD,COPY_ID=COPY,CAPITAL_ID=CAPITAL,
               HOME=board.cell(board.HOME),DAYS=MAX_DAYS,CAMPS=len(board.CAMPS),NCELLS=board.N,
               DRAGONS=board.DRAGONS,MASTER=board.MASTER,ELITE=board.ELITE,CITY_FIRST=board.CITY_FIRST,
               MIZRAEL=board.MIZRAEL,U_MIZRAEL=board.ID[board.GUARDIAN_KEY],
               EMPIRE_GATE=board.cell(board.EMPIRE_GATE),EMPIRE_ARMOR=board.EMPIRE_ARMOR,
               BATTLES=len(SQUADS),VETERAN_LEVEL=board.VETERAN_LEVEL,
               N_BAGS=len(board.CHESTS),RANK_STRIDE=5*len(board.RANK_GROUPS),
               N_SMALL=len(board.SMALL_POOL),N_LARGE=len(board.LARGE_POOL),
               GATE_GOAL=board.GOAL_COUNT-3,SHOP_GOAL=board.GOAL_COUNT-2,TRAINER_GOAL=board.GOAL_COUNT-1,
               COUNTER_N=len(EXTRA_COUNTERS),START_INVENTORY=pack(board.INITIAL,4),
               START_STOCK=pack(board.STOCK,4))
    for k in ("occultmaster","acolyte","vampire","wight","shadow"):
        const["U_"+k.upper()]=board.ID[k]
    out=[f"#define FRONTIER 1\n#define POLICY_BANKS {BANKS}\n",
         "constexpr int "+", ".join(f"{k}={v}" for k,v in const.items())+";\n",
         "enum Metrics {"+", ".join("M_"+k for k in EXTRA_COUNTERS)+"};\n"]
    for name,arr in geo.items():
        typ={1:"unsigned char",2:"unsigned short",4:"unsigned int"}[arr.itemsize]
        out.append(f'extern "C" {{ __device__ {typ} {name}[{arr.size}]; }}\n')
    def lut(name,values,typ="int"):
        items=",".join(str(int(v)) for v in values)
        out.append(f"__device__ __constant__ {typ} {name}[]={{"+items+"};\n")
    lut("delta",(dy*board.WIDTH+dx for dy,dx in board.MOVES[:8]))
    lut("bank_first",PHASES)
    lut("tile_bank",np.searchsorted(PHASES,np.arange(0,STATES,64),side="right")-1)
    lut("rotate_action",(a for row in board.TURN for a in row))
    lut("bag_items",(pack(q,4) for q in board.LOOT),"unsigned")
    lut("shop_item",(board.POTIONS.index(k) for k in board.WARES))
    lut("shop_price",board.COSTS)
    lut("training_price",board.TRAINING_PRICES)
    lut("city_gate",(board.cell(k.gate) for k in board.CITIES))
    lut("city_bonus",(5+5*k.level for k in board.CITIES))
    lut("pool_small",board.SMALL_POOL)
    lut("pool_large",board.LARGE_POOL)
    lut("unit_lower",board.LOWER)
    for field in ("damage","initiative","accuracy"):
        lut("boost_"+field,(round(1.3*getattr(v,field)) for v in u))
    for source in ("weapon","death","mind","earth","poison"):
        lut("unit_immune_"+source,(bool(v.key and source in board._data[v.key]["immunities"]) for v in u))
    lut("unit_weapon",(bool(v.key and board._data[v.key]["attack_type"]=="weapon") for v in u))
    lut("unit_death",(bool(v.key and board._data[v.key]["attack_type"]=="death") for v in u))
    lut("offer",board.OFFERS)
    lut("price",board.PRICES)
    lut("m_cost",(100*v for v in M_COST))
    lut("c_cost",(100*v for v in C_COST))
    lut("branch",(pack(p,4) for p in PATHS))
    lut("advance_c",(n for options in OPTIONS for n in options))
    lut("g_cost",(0,300,750))
    lut("d_cost",(0,300,750,2250))
    lut("region_end",(b for a,b in board.REGIONS))
    for field in ("hp","threshold","damage","accuracy","armor","size","role","level","initiative",
                  "exp","heal","revive","regen","fire","fire_immune","fire_ward","mind_ward"):
        lut("unit_"+field,(getattr(v,field) for v in u))
    lut("enemy_id",(pack([idx for idx,pos in camp],8) for camp in board.ENEMIES),"unsigned long long")
    lut("enemy_slot",(pack([pos for idx,pos in camp],4) for camp in board.ENEMIES))
    lut("enemy_health",(pack([u[idx].hp for idx,pos in camp],10) for camp in board.ENEMIES),"unsigned long long")
    lut("enemy_splash",(any(u[idx].role==2 for idx,pos in camp) for camp in board.ENEMIES))
    lut("enemy_large",(any(u[idx].size==2 for idx,pos in camp) for camp in board.ENEMIES))
    lut("enemy_armored",(i>=board.CITY_FIRST or any(u[idx].armor>0 for idx,pos in camp) for i,camp in enumerate(board.ENEMIES)))
    return "".join(out)
