"""Observations, masks, training counters and CUDA inputs for the Legions march."""
from functools import lru_cache
import hashlib
import numpy as np

from expedition import M_COST, C_COST, OPTIONS, PATHS
import march_map as board

NAME = "march"
OBJECTIVE = "clear"
OBJECTIVES = ("clear", "mizrael")


def set_objective(name):
    """Select one mission per process, before compiling either backend."""
    if name not in OBJECTIVES:
        raise ValueError(f"Unknown march objective: {name}")
    global OBJECTIVE
    OBJECTIVE = name


def configure_run(folder):
    """Use the same victory condition for CPU proposals and GPU rollouts."""
    import json
    settings = json.loads((folder/"clock.json").read_text(encoding="utf-8"))
    configure_mission(settings.get("objective", "clear"), settings.get("days", 360),
                      settings.get("limit", 9600), settings.get("min_wins", 0),
                      settings.get("observations","standard"))
    return settings

SOURCE = "march.cu"
HEADERS = ("march_party.cuh","march_battle.cuh")
SQUADS = board.SQUADS
# Paired horizon comparison against the same actor is in march_limits.py.
MAX_DAYS = 360
LIMIT = 9600
MAX_MAP_STEPS = MAX_BATTLE_STEPS = LIMIT
MIN_WINS = 0
OBSERVATIONS = "standard"


def configure_mission(objective, days=360, limit=9600, min_wins=0, observations="standard"):
    """Set one immutable set of mission parameters before building either backend."""
    if not (1 <= days <= 4095 and 32 <= limit <= 32768):
        raise ValueError("Days must be in [1,4095], decisions in [32,32768]")
    if not 0 <= min_wins < len(SQUADS) or (objective != "mizrael" and min_wins):
        raise ValueError("A win threshold is only supported for the Mizrael mission (0..79)")
    global MAX_DAYS, LIMIT, MAX_MAP_STEPS, MAX_BATTLE_STEPS, MIN_WINS, OBSERVATIONS
    if observations not in ("standard","economy") or (observations=="economy" and objective!="mizrael"):
        raise ValueError("Economy observations require a guardian mission")
    if observations != OBSERVATIONS:
        OBSERVATIONS=observations
        inputs.cache_clear()
        _static_buffers.cache_clear()
    set_objective(objective)
    MAX_DAYS = days
    LIMIT = MAX_MAP_STEPS = MAX_BATTLE_STEPS = limit
    MIN_WINS = min_wins

PATH_BYTES = 4
COMBAT_HEAD = 0
COMBAT_OUTPUTS = 9
# Each range is a finite set of observations of one decision. Unused rows
# still have a valid mask. No Cartesian product of phases or game states.
MOVE = 0
# Rows 0..2047 retain the original compass. Four additional blocks
# describe a detour, an enemy ahead and a critically depleted party.
GOAL = MOVE+256*24
LANDMARK = GOAL+512*16
FIELD = LANDMARK+512*16
SLOT = FIELD+256*36
HIRE = SLOT+64*7*11
TONIC = HIRE+64*13
SHOP = TONIC+128*16
TRAINER = SHOP+1792
BUILD = TRAINER+128
COPY = BUILD+128*4*10
CAPITAL = COPY+256
NAV = CAPITAL+256
EQUIP = NAV+64*7*32
USE = EQUIP+512
SPECIAL = USE+3200
STATES = SPECIAL+128
PHASES = (MOVE,GOAL,LANDMARK,FIELD,SLOT,HIRE,TONIC,SHOP,TRAINER,BUILD,COPY,CAPITAL,NAV,EQUIP,USE,SPECIAL)
BANKS = len(PHASES)
assert all(a%64==0 for a in (*PHASES,STATES))
assert STATES<=65536

EXTRA_COUNTERS = (
    "upgrades","houses","spent","swaps","waits","retreat_orders","escaped","retreats","forced",
    "potion_50","potion_100","potion_200","potion_life","temple_heal","temple_revive",
    "temple_cost","bag0","bag1","artifact","bag3","bag4","bag5","bag6","bag7","artifact_hits","returns","hires","big_hires",
    "hire_0","hire_1","hire_2","hire_3","hire_4","hire_5","leadership_4","leadership_5","duke_levels",
    "deaths","armored_victories","armored_damage_blocked","large_victories","dragon_wins",
    "white_wins","blue_wins","black_wins","red_wins","dragon_encounters","goals","walks","field_orders",
    "decision_limit","loss_start","loss_middle","loss_heavy","loss_outer","loss_boss",
    "early","middle","heavy","outer","bosses","repeat_battles","full_formation",
    "alive_leader","battle_count","move_toward","xp","big_kills","big_hits",
    "first_recruit_win","revival_win","chest_win","artifact_win","boss_ready","sword_blocked",
    "hire_cost","potion_healed","temple_healed","first_promotion","paladins","fire_casters",
    "swapped_win","waited_win","retreated_win","paid_win","level_six_win",
    "guard0","guard1","city0","city1","city_hires","city_revives","city_heals",
    "master_wins","elite_wins","master_fights","elite_fights","loss_master","loss_elite","loss_city",
    "summons","large_summons","merchant_visits","purchases","buy_healing","buy_invulnerability",
    "buy_accuracy","buy_strength","buy_iron_skin","shop_cost","use_invulnerability","use_accuracy","use_strength","use_speed",
    "use_swiftness","use_vigor","use_iron_skin","ruin0","ruin1","ruin_income","merc_visits","equipped",
    "combat_50","combat_100","combat_200","combat_life","combat_hp","combat_user","combat_saves",
    "initial_recruits","initial_load","rankups","degraded","last_loss","damage_done","item_wins","merc_wins",
    *(f"built_{i}" for i in range(len(board.BUILDINGS))),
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
                      "city0","city1","master_wins","elite_wins","mizrael_wins","ruin0","ruin1")
    losses=("loss_start","loss_middle","loss_heavy","loss_outer","loss_boss","loss_master",
            "loss_elite","loss_city","loss_mizrael")
    purchases=[a["buy_"+k] for k in board.WARES]
    required = a["wins"] if OBJECTIVE == "clear" else 0
    if OBJECTIVE == "mizrael" and a["wins"] != a["mizrael_wins"]:
        raise RuntimeError("The Mizrael mission must finish exactly on his defeat")
    if not (a["defeated"]==sum(a[k] for k in defeated_by_kind)
            and a["lost"]==sum(a[k] for k in losses)
            and all(required<=a[f"city{i}"]<=a[f"guard{i}"]<=n for i in range(2))
            and required<=a["master_wins"]<=min(n,a["master_fights"])
            and required<=a["elite_wins"]<=min(n,a["elite_fights"])
            and a["wins"]<=a["mizrael_wins"]<=a["mizrael_half"]<=a["mizrael_episodes"]<=min(n,a["mizrael_fights"])
            and required<=a["other_clear"]<=n
            and a["mizrael_last"]<=min(a["other_clear"],a["mizrael_episodes"])
            and a["loss_mizrael"]+a["mizrael_wins"]<=a["mizrael_episodes"]
            and a["mizrael_retreats"]+a["loss_mizrael"]+a["mizrael_wins"]<=a["mizrael_fights"]
            and MIN_WINS*a["mizrael_episodes"]<=a["mizrael_first_wins"]<=a["mizrael_episodes"]*(len(SQUADS)-1)
            and a["mizrael_first_damage"]<=a["mizrael_peak_damage"]<=board.UNITS[board.ID[board.GUARDIAN_KEY]].hp*a["mizrael_episodes"]
            and a["mizrael_first_armored_incubi"]<=min(a["mizrael_first_incubi"],a["mizrael_first_armor"])
            and a["wins_two_incubi"]<=min(a["wins"],a["end_two_incubi"])
            and a["elite_ready_wins"]<=min(a["elite_ready"],a["elite_wins"])
            and a["elite_ready"]<=a["elite_fights"] and a["elite_entry_count"]<=6*a["elite_fights"]
            and a["elite_wins"]-a["elite_ready_wins"]<=a["elite_fights"]-a["elite_ready"]
            and a["large_summons"]<=a["summons"]
            and a["hires"]==sum(a[f"hire_{i}"] for i in range(6))
            and a["hires"]+a["big_hires"]<=3*n+a["leadership_4"]+a["leadership_5"]
            and a["bosses"]>=sum(a[k] for k in ("dragon_wins","blue_wins","white_wins","black_wins","red_wins"))
            and all(a[k]<=n for k in ("bag0","bag1","artifact","bag3","bag4","bag5","bag6","bag7"))
            and a["spent"]<=400*n+100*a["nights"]+a["ruin_income"]
            and sum(purchases)==a["purchases"]
            and all(q<=n*s for q,s in zip(purchases,board.STOCK,strict=True))
            and sum(q*c for q,c in zip(purchases,board.COSTS,strict=True))==a["shop_cost"]
            and a["shop_cost"]+a["temple_cost"]+a["hire_cost"]+a["training_cost"]<=a["spent"]
            and a["hero_lessons"]<=a["lessons"]<=a["training_xp"]
            and 4*a["training_xp"]<=a["training_cost"]<=7*a["training_xp"]
            and a["city_hires"]<=a["hires"] and a["city_revives"]<=a["temple_revive"]
            and a["deaths"]-a["temple_revive"]-a["potion_life"]==n+a["hires"]-a["survivors"]
            and a["ruin_income"]==sum(a[f"ruin{i}"]*q[0] for i,q in enumerate(board.RELICS))
            and all(required<=a[f"ruin{i}"]<=n for i in range(2))
            and a["hire_5"]<=n and a["merc_wins"]<=a["hire_5"]
            and a["initial_load"]<=3*n and a["initial_recruits"]<=a["hires"]
            and a["houses"]==sum(a[f"built_{i}"] for i in range(len(board.BUILDINGS)))
            and all(a[f"built_{i}"]<=n for i in range(len(board.BUILDINGS)))
            and a["spent"]==a["shop_cost"]+a["temple_cost"]+a["hire_cost"]+a["training_cost"]+
                sum(a[f"built_{i}"]*b["gold"] for i,b in enumerate(board.BUILDINGS))
            and a["hire_cost"]==sum(a[f"hire_{i}"]*v for i,v in enumerate(board.PRICES))
            and a["combat_user"]<=n and a["item_wins"]<=a["combat_user"]
            and a["combat_user"]<=sum(a["combat_"+k] for k in ("50","100","200","life"))<=a["equipped"]
            and a["equipped"]<=n+a["nights"]
            and all(a["combat_"+k]<=a["potion_"+k] for k in ("50","100","200","life"))
            and a["map"]+a["battle"]<=LIMIT*n):
        raise RuntimeError(f"Inconsistent frontier totals: {a}")
    consumed=("potion_50","potion_100","potion_200","potion_life",
              "use_invulnerability","use_accuracy","use_strength","use_speed","use_swiftness","use_vigor","use_iron_skin")
    for i,k in enumerate(consumed):
        found=sum(a[f"bag{j}"]*loot[i] for j,loot in enumerate(board.LOOT) if j!=2)
        found+=sum(a[f"ruin{j}"] for j,(_,idx) in enumerate(board.RELICS) if idx==i)
        bought=a.get("buy_"+board.POTIONS[i],0)
        if a[k]>n*board.INITIAL[i]+found+bought:
            raise RuntimeError(f"Inventory accounting mismatch for {board.POTIONS[i]}")
    reached=max(1,a["mizrael_episodes"])
    return dict(ruins=(a["ruin0"]+a["ruin1"])/n,mercenary=a["hire_5"]/n,
                combat_potions=sum(a["combat_"+k] for k in ("50","100","200","life"))/n,
                combat_revives=a["combat_life"]/n,combat_users=a["combat_user"]/n,
                starting_load=a["initial_load"]/n,rankups=a["rankups"]/n,
                beat_mizrael=a["mizrael_wins"]/n,reached_mizrael=a["mizrael_episodes"]/n,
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
    contact=(q>>10)&1
    f[:,20]=contact
    f[:,21]=1-contact
    detour=q>=2048
    weak=q>=4096
    f[:,22]=detour
    f[:,23]=weak
    f[:,28]=weak & (contact==1)
    f[:,29]=detour & ~weak & (contact==1)
    f[:,30]=weak & (contact==0)
    f[:,31]=detour & ~weak & (contact==0)
    f[:,24]=severity/3.
    f[:,25]=1.-f[:,24]
    f[:,26]=(severity>0)&(contact==1)
    f[:,27]=(severity==0)
    if OBSERVATIONS=="economy":
        # At our own gate the primary compass direction is legal. The low
        # seven bits hold the other directions, the next four encode gold.
        # The capital observation is used while the Duke is below level III.
        home=q>=4096
        m[home]=257+2*(q[home]&127)
        f[home,8:]=0
        bits(f,8,m,8)
        f[:,8:16]*=.25
        f[home,23]=1.
        cash=(q[home]-4096)//128
        f[home,28]=cash/15.
        f[home,30]=1.-cash/15.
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
    m[:]=np.maximum(q&63,1)
    bits(f,8,m,6)
    c=q>>6
    f[:,14]=(c==12)
    f[q,15+c%6]=1
    f[:,21]=c>=6
    f[:,22]=c<6
    f,q,m=rows(TONIC,SHOP,6)
    m[:]=np.maximum(q&127,1)
    bits(f,8,m,7)
    bits(f,15,q>>7,4)
    f,q,m=rows(SHOP,TRAINER,7)
    stock=np.column_stack((q%11,(q//11)%4,(q//44)%2,(q//88)%2,(q//176)%2))
    cash=np.array([0,*sorted(set(board.COSTS))])[np.minimum(q//352,4)]
    prices=np.asarray(board.COSTS)
    buy=(stock>0)&(cash[:,None]>=prices)
    m[:]=np.maximum((buy*(1<<np.arange(5))).sum(1),1)
    f[:,8:13]=buy
    f[:,13:18]=stock/np.asarray(board.STOCK)
    f[:,18:23]=prices/1000.
    f[:,23]=cash/max(prices)
    f,q,m=rows(TRAINER,BUILD,0)
    m[:]=np.maximum(q&63,1)
    bits(f,8,m,6)
    f[:,14]=q>>6
    f,q,m=rows(BUILD,COPY,0)
    m[:]=1+2*(q&127)
    bits(f,8,m>>1,7)
    f[q,15+((q>>7)&3)]=1
    f[q,19+q//512]=1
    f,q,m=rows(COPY,CAPITAL,1)
    # Six allies, enemy submenu, skip. Enemy list uses the second half.
    m[:]=np.where(q<128,(q&127)|128,np.maximum(1,q&63))
    bits(f,8,m,8)
    f[:,16]=q>=128
    # Destination 7 opens this menu only when both capitals are reachable.
    # In the guardian mission the last two flags describe experienced allies,
    # otherwise they encode two clearance milestones.
    f,q,m=rows(CAPITAL,NAV,3)
    m[:]=3
    bits(f,8,q,8)
    f[:,16:24]=1-f[:,8:16]
    f,q,m=rows(NAV,EQUIP,2)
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
    # Equip one of four kinds. Zero always defers without consuming a dose.
    f,q,m=rows(EQUIP,USE,5)
    m[:]=1+2*(q&15)
    bits(f,8,q,4)
    bits(f,12,q>>4,5)
    # Choose the normal tactical menu, left hand or right hand.
    f,q,m=rows(USE,SPECIAL,6)
    m[:]=1+2*(q&3)
    left,right=(q//4)%5,(q//20)%5
    f[q,8+left]=1
    f[q,13+right]=1
    bits(f,18,q,2)
    bits(f,20,q//100,5)
    f[:,25]=((q&1)>0)&(left==4)
    f[:,26]=((q&2)>0)&(right==4)
    f[:,27]=((q&1)>0)&(left<4)
    f[:,28]=((q&2)>0)&(right<4)
    f,q,m=rows(SPECIAL,STATES,7)
    m[:]=np.maximum(q&15,1)
    bits(f,8,q,7)
    return x,allowed

def features():
    return inputs()[0]

def action_mask():
    return (inputs()[1][:,None]&(1<<np.arange(9)))!=0

SOURCES = ("weapon","fire","death","earth","mind","air","water","life")
def element(name):
    return 1<<SOURCES.index(name) if name in SOURCES else 0
def unit_arrays():
    out={}
    def table(name,values):
        values=list(values)
        if min(values)<0 or max(values)>=65536:
            raise ValueError(f"{name} outside unsigned range")
        out[name]=np.asarray(values,np.uint8 if max(values)<256 else np.uint16)
    u=board.UNITS
    meta=[board._data.get(v.key,{}) for v in u]
    for field in ("hp","threshold","damage","accuracy","armor","size","role","level","initiative",
                  "exp","heal","revive","regen","base","number","secondary","chance"):
        table("unit_"+field,(getattr(v,field) for v in u))
    for name,key in (("primary","attack_class"),("second","secondary_attack_class"),
                     ("twice","double_attack"),("reach","attack_reach")):
        table("unit_"+name,(v.get(key,0) for v in meta))
    for name,key in (("source","attack_type"),("source2","secondary_attack_type")):
        table("unit_"+name,(element(v.get(key,"")) for v in meta))
    for name,key in (("ward","protections"),("immune","immunities")):
        table("unit_"+name,(sum(element(k) for k in v.get(key,())) for v in meta))
    table("unit_antitoxin",(12 in v.get("attack_class_immunities",()) or "poison" in v.get("immunities",()) for v in meta))
    table("unit_lower",board.LOWER)
    table("training_price",board.TRAINING_PRICES)
    table("next_rank",board.NEXT_RANK)
    for j in range(2):
        pairs=[list(board.TRANSITIONS.get(i,()))+[(0,0)]*2 for i in range(len(u))]
        table("next_build"+str(j),(row[j][0].bit_length() for row in pairs))
        table("next_type"+str(j),(row[j][1] for row in pairs))
    return out

# The two rollout constraints and the gate are shared read-only by all
# episodes in a launch. Changing one setting must not force a new JIT build.
def buffers():
    base = _static_buffers()
    if not MIN_WINS:
        return base
    return dict(base, mission_settings=np.array([MIN_WINS, MAX_DAYS, LIMIT], np.uint32))


@lru_cache(maxsize=1)
def _static_buffers():
    geo=board.geography()
    return dict(legal=inputs()[1],site_at=geo["site"],zone_at=geo["zone"],
                pickups=geo["bags"],field=geo["field"],ranks=geo["ranks"],
                shop_access=geo["shop"],trainer_access=geo["trainer"],merc_access=geo["merc"],gated_steps=geo["gates"],danger_at=geo["danger"], **unit_arrays())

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
    const=dict(STATES=STATES,TRAJECTORY=LIMIT,NAV=NAV,STATE_BITS=16,
               GOAL_ID=GOAL,LANDMARK_ID=LANDMARK,FIELD_ID=FIELD,SLOT_ID=SLOT,HIRE_ID=HIRE,
               TONIC_ID=TONIC,SHOP_ID=SHOP,TRAINER_ID=TRAINER,BUILD_ID=BUILD,COPY_ID=COPY,CAPITAL_ID=CAPITAL,
               EQUIP_ID=EQUIP,USE_ID=USE,SPECIAL_ID=SPECIAL,
               HOME=board.cell(board.HOME),DAYS=MAX_DAYS,CAMPS=len(board.CAMPS),NCELLS=board.N,
               DRAGONS=board.DRAGONS,MASTER=board.MASTER,ELITE=board.ELITE,CITY_FIRST=board.CITY_FIRST,
               RUIN_FIRST=board.RUIN_FIRST,MIZRAEL=board.MIZRAEL,U_MIZRAEL=board.ID[board.GUARDIAN_KEY],
               EMPIRE_GATE=board.cell(board.EMPIRE_GATE),EMPIRE_ARMOR=board.EMPIRE_ARMOR,
               BATTLES=len(SQUADS),VETERAN_LEVEL=board.VETERAN_LEVEL,
               N_BAGS=len(board.CHESTS),RANK_STRIDE=5*len(board.RANK_GROUPS),
               GATE_GOAL=board.GOAL_COUNT-4,SHOP_GOAL=board.GOAL_COUNT-3,TRAINER_GOAL=board.GOAL_COUNT-2,
               MERC_GOAL=board.GOAL_COUNT-1, COUNTER_N=len(EXTRA_COUNTERS),
               START_INVENTORY=pack(board.INITIAL,4),START_STOCK=pack(board.STOCK,4))
    const["MIZRAEL_ONLY"] = int(OBJECTIVE == "mizrael")
    const["ECONOMY_VIEW"] = int(OBSERVATIONS=="economy")
    if MIN_WINS:
        const.pop("DAYS")
        const.pop("TRAJECTORY")
    else:
        const["MIZRAEL_MIN_WINS"] = 0
    const.update({"S_"+n.upper():element(n) for n in SOURCES})
    const["U_OCCULTMASTER"]=board.ID["occultmaster"]
    const["U_SMALL_IMP"]=board.NUM[5034]
    const["U_LARGE_IMP"]=board.NUM[6004]
    out=[f"#define FRONTIER 1\n#define POLICY_BANKS {BANKS}\n",
         "constexpr int "+", ".join(f"{k}={v}" for k,v in const.items())+";\n",
         "enum Metrics {"+", ".join("M_"+k for k in EXTRA_COUNTERS)+"};\n"]
    for name,arr in buffers().items():
        typ={1:"unsigned char",2:"unsigned short",4:"unsigned int"}[arr.itemsize]
        out.append(f'extern "C" {{ __device__ {typ} {name}[{arr.size}]; }}\n')
    if MIN_WINS:
        for index,key in enumerate(("MIZRAEL_MIN_WINS","DAYS","TRAJECTORY")):
            out.append(f"#define {key} (int(mission_settings[{index}]))\n")
    def lut(name,values,typ="int"):
        items=",".join(str(int(v))+("ull" if typ=="unsigned long long" else "") for v in values)
        out.append(f"__device__ __constant__ {typ} {name}[]={{"+items+"};\n")
    lut("delta",(dy*board.WIDTH+dx for dy,dx in board.MOVES[:8]))
    lut("bank_first",PHASES)
    lut("tile_bank",np.searchsorted(PHASES,np.arange(0,STATES,64),side="right")-1)
    lut("rotate_action",(a for row in board.TURN for a in row))
    lut("bag_items",(pack(q,4) for q in board.LOOT),"unsigned")
    lut("shop_item",(board.POTIONS.index(k) for k in board.WARES))
    lut("shop_price",board.COSTS)
    lut("city_gate",(board.cell(k.gate) for k in board.CITIES))
    lut("city_bonus",(5+5*k.level for k in board.CITIES))
    lut("ruin_gold",(g for g,_ in board.RELICS))
    lut("ruin_loot",(i for _,i in board.RELICS))
    lut("offer",board.OFFERS)
    lut("price",board.PRICES)
    lut("construction_cost",(v["gold"] for v in board.BUILDINGS))
    lut("requires_bits",board.REQUIRES)
    lut("conflicts",board.BLOCKS)
    # Columns in these tables are legal branches, not preselected decisions.
    lut("advance_c",(n for options in OPTIONS for n in options))
    lut("caster_house",(-1,4,5,7,6,8,10,9,11,12))
    lut("pit_left",(15,16,17,19,20,-1,-1,-1))
    lut("pit_right",(-1,-1,18,-1,21,-1,-1,-1))
    lut("region_end",(b for a,b in board.REGIONS))
    lut("enemy_id",(pack([idx for idx,pos in camp],10) for camp in board.ENEMIES),"unsigned long long")
    lut("enemy_slot",(pack([pos for idx,pos in camp],4) for camp in board.ENEMIES))
    lut("enemy_health",(pack([u[idx].hp for idx,pos in camp],10) for camp in board.ENEMIES),"unsigned long long")
    lut("enemy_large",(any(u[idx].size==2 for idx,pos in camp) for camp in board.ENEMIES))
    lut("enemy_armored",((board.CITY_FIRST<=i<board.RUIN_FIRST or i==board.MIZRAEL or i>=len(board.CAMPS))
                         or any(u[idx].armor>0 for idx,pos in camp) for i,camp in enumerate(board.ENEMIES)))
    for size in (1,2):
        pools=[tuple(k for k in board.SUMMONS.get(v.number,()) if u[k].size==size) for v in u[:max(board.NUM.values())+1]]
        # Up to six possible small units fit in 60 bits.
        if max(map(len,pools))>6:
            raise ValueError("Summon pool overflow")
        lut(f"conjure{size}",(pack(q,10) for q in pools),"unsigned long long")
        lut(f"conjure_count{size}",map(len,pools),"unsigned char")
    return "".join(out)
