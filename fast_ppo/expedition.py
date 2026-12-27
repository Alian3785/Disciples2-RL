"""Independent 25-encounter scenario. No imports from the full simulator."""
from itertools import permutations, product

import numpy as np

from scenario import MOVES, pack

NAME = "expedition"
SOURCE = "expedition.cu"
WIDTH = HEIGHT = 32
N = WIDTH * HEIGHT
MAX_DAYS = 90
MAX_ROUNDS = 12
STARTS = ((5,5),(5,6),(6,5),(6,6))
# Row, column. The last three camps include two mixed armies and a dragon.
PLACES = (
    (2,2),(2,8),(2,14),(8,2),(8,8),(8,14),(14,2),
    (2,21),(2,29),(8,21),(8,29),(16,8),(14,15),(14,22),(14,29),
    (21,2),(21,8),(21,15),(21,22),(29,2),(29,8),(29,15),
    (24,28),(28,24),(30,30),
)
# name, max hp, base damage, initiative, XP on death, project catalogue key.
# Only the dragon has accuracy other than 80, an area attack and fire immunity.
FOES = {
    "-": ("—",0,0,20,0,None),
    "g": ("Гоблин",50,15,30,5,"goblin"),
    "a": ("Гоблин-лучник",40,15,50,10,"goblin_archer"),
    "s": ("Скваер",100,25,50,20,"squire"),
    "o": ("Орк",200,55,40,90,"orc"),
    "k": ("Рыцарь",150,50,50,60,"knight"),
    "t": ("Титан",250,60,50,120,"titan"),
    "v": ("Ветеран",250,80,40,160,"g000uu0038"),
    "b": ("Варвар",250,80,40,160,"g000uu5040"),
    "c": ("Вождь варваров",275,100,40,220,"g000uu5132"),
    "w": ("Дикий гигант",310,100,30,250,"g000uu6012"),
    "T": ("Тролль",350,120,40,335,"g000uu5116"),
    "D": ("Зелёный дракон",600,60,40,1030,"g000uu5123"),
}
SQUADS = (
    "gsg","-o-","-o-","ss-","-o-","-o-","-o-",
    "-v-","gt-","-b-","-w-","-c-","gvg","-v-","-w-",
    "gbg","gc-","-w-","-v-","gcg","gw-","-c-",
    "gTg","vkg","-D-",
)
# Level, health, damage and xp rules are fixed for this stand-alone course.
# Rows contain (name, HP, damage, next XP, catalogue key).
MELEE = (
    ("Одержимый",120,25,95,"possessed"),
    ("Берсерк",170,50,550,"berserker"),
    ("Тёмный паладин",220,75,1050,"dark_paladin"),
    ("Адский рыцарь",270,100,1725,"infernal_knight"),
)
REAR = (
    ("Сектант",45,15,75,"cultist"),
    ("Колдун",75,30,500,"warlock"),
    ("Демонолог",105,45,1325,"demonologist"),
    ("Пандемонеус",135,60,2250,"pandemoneus"),
    ("Модеус",170,75,3100,"modeus"),
)
LEADER = tuple(("Герцог",150+15*k,(50+10*k if k<4 else 112),150+500*k,"duke")
               for k in range(5))
TREE = (MELEE, LEADER, MELEE, REAR)
# Gold is represented in hundreds. M is the height of the single warrior
# branch. C is the last chosen caster building. Codes 0 mean nothing built.
START_GOLD = 4
M_BUILDINGS = ("","Нечестивый портал","Башня душ","Идол Бетрезена")
C_BUILDINGS = ("","Аббатство оккультизма","Дворец Порока","Тёмное святилище",
               "Крепость душ","Дворец Греха","Алтарь","Зал Обмана","Высокий храм",
               "Святыня поклонения")
M_COST = (0,2,5,15)
C_COST = (0,2,2,5,5,5,15,15,15,30)
OPTIONS = ((1,2),(3,4),(5,0),(6,7),(0,0),(8,0),(9,0),(0,0),(0,0),(0,0))
PATHS = ((0,),(0,1),(0,2),(0,1,3),(0,1,4),(0,2,5),(0,1,3,6),(0,1,3,7),
         (0,2,5,8),(0,1,3,6,9))
# Corresponding formats are indexed by the actual form and not the last building.
FORMS = (REAR[0],REAR[1],("Ведьма",75,0,600,"witch"),REAR[2],
         ("Двойник",120,30,500,"doppelganger"),("Колдунья",115,50,1400,"sorceress"),
         REAR[3],("Инкуб",135,0,1125,"incubus"),("Суккуб",145,0,1500,"succubus"),REAR[4])
SPEEDS = (40,20,30,50,80)
FORM_SPEED = (40,40,20,40,80,20,40,20,20,40)
FORM_ACC = (80,80,80,80,100,80,80,65,40,80)
BLD_COUNTERS = tuple(f"built_m{i}" for i in range(1,4))+tuple(f"built_c{i}" for i in range(1,10))

def build_mask(m,c,gold,alive):
    a,b=OPTIONS[c]
    result=8
    if alive&1 and m<3 and M_COST[m+1]<=gold:
        result|=1
    if alive&2 and a and C_COST[a]<=gold:
        result|=2
    if alive&2 and b and C_COST[b]<=gold:
        result|=4
    return result

def build_rows():
    for alive in range(4):
        for m in range(4):
            for c in range(10):
                for gold in range(31):
                    yield m,c,gold,alive,build_mask(m,c,gold,alive)


REGIONS = ((0,7),(7,22),(22,25))
MAX_MAP_STEPS = 13*MAX_DAYS
MAX_BATTLE_STEPS = (4*MAX_ROUNDS+1)*len(SQUADS)
PATH_BYTES = 4
EDGE_TYPES = 9
GRID = 9**3*3*2*EDGE_TYPES
NAV = GRID+64*len(SQUADS)
FIGHT = len(SQUADS)*4*4*27
WITCH = 2*27*len(SQUADS)
BUILD = 31*10*4*4
STATES = NAV+FIGHT+WITCH+BUILD
EXTRA_COUNTERS = (
    "xp","upgrades","all_third","all_alive_third","leader_alive",
    "dragon_encounters","dragon_wins","troll_wins","chief_wins",
    "dragon_alive","dragon_at_third","dragon_damage","dragon_before_all",
    "timeouts_in_battle","enemies_early","enemies_mid",
    *(f"level_sum_{k}" for k in range(4)),
    *(f"third_{k}" for k in range(4)),
    *(f"alive_{k}" for k in range(4)),
    "houses","spent","missed_xp","build_decisions",*BLD_COUNTERS,
    *(f"form_{i}" for i in range(10)),
)


def extra_metrics(a,n):
    if not (a["wins"]<=a["dragon_wins"]<=a["dragon_encounters"]<=n
            and 0<=a["upgrades"]<=sum(len(t)-1 for t in TREE)*n
            and a["defeated"]==sum(a[k] for k in ("enemies_early","enemies_mid","dragon_wins","troll_wins","chief_wins"))
            and a["upgrades"]==sum(a[f"level_sum_{i}"] for i in range(4))-4*n):
        raise RuntimeError(f"Inconsistent progression or encounter totals: {a}")
    if not (a["houses"]==sum(a[k] for k in BLD_COUNTERS)
            and a["spent"]<=100*(n*START_GOLD+a["nights"])
            and sum(a[f"form_{i}"] for i in range(10))==n):
        raise RuntimeError("Building totals inconsistent")
    dragons=a["dragon_encounters"] or 1
    return dict(houses=a["houses"]/n,spent=a["spent"]/n,missed_xp=a["missed_xp"]/n,
                builds={k:a[k]/n for k in BLD_COUNTERS},
                forms={FORMS[i][0]:a[f"form_{i}"]/n for i in range(10)},xp=a["xp"]/n,upgrades=a["upgrades"]/n,all_third=a["all_third"]/n,
                all_alive_third=a["all_alive_third"]/n,leader_alive=a["leader_alive"]/n,
                third=[a[f"third_{i}"]/n for i in range(4)],
                alive=[a[f"alive_{i}"]/n for i in range(4)],
                levels=[a[f"level_sum_{i}"]/n for i in range(4)],
                reach_dragon=a["dragon_encounters"]/n,beat_dragon=a["dragon_wins"]/n,
                beat_troll=a["troll_wins"]/n,beat_chief=a["chief_wins"]/n,
                dragon_win_if_reached=a["dragon_wins"]/dragons,dragon_mean_alive=a["dragon_alive"]/dragons,
                dragon_all_third=a["dragon_at_third"]/dragons,
                dragon_mean_damage=a["dragon_damage"]/dragons,dragon_not_last=a["dragon_before_all"]/dragons,
                early=a["enemies_early"]/n,mid=a["enemies_mid"]/n)


def edge(y,x):
    return int(x==0)+2*int(x==WIDTH-1)+3*int(y==0)+6*int(y==HEIGHT-1)


def legal_moves():
    return [[a for a,(dy,dx) in enumerate(MOVES) if 0<=x+dx<WIDTH and 0<=y+dy<HEIGHT]
            for y in (1,0,HEIGHT-1) for x in (1,0,WIDTH-1)]


def initiative(group,speed,imp):
    return (50,50,50,speed)+tuple((50 if c in "twTD" else 30)
        if imp&(1<<i) and c!="-" else FOES[c][3] for i,c in enumerate(group))


def orders(ranks):
    tiers=sorted(set(ranks),reverse=True)
    branches=[list(permutations(k for k,v in enumerate(ranks) if v==t)) for t in tiers]
    return [pack(sum(ids,()),3) for ids in product(*branches)]


def geography():
    # Static, sorted bearings, not routes. There is no action or target choice here.
    zone=[]; borders=[]; directions=[]
    for pos in range(N):
        y,x=divmod(pos,WIDTH)
        borders.append(edge(y,x))
        touching=0
        for start,end in REGIONS:
            items=[]
            for j in range(start,end):
                r,c=PLACES[j]
                dy,dx=r-y,c-x
                distance=max(abs(dx),abs(dy))
                if distance<=1:
                    touching|=1<<j
                heading=1+MOVES.index(((dy>0)-(dy<0),(dx>0)-(dx<0))) if distance else 0
                items.append((distance,abs(dx)+abs(dy),j,heading))
            directions.extend(k|(a<<5) for _,_,k,a in sorted(items))
        if touching.bit_count()>1 or (touching and (y,x) in STARTS):
            raise ValueError("Contact zones must be separate, with safe starts")
        zone.append(touching)
    return borders,zone,directions


def tables():
    borders,zone,bearings=geography()
    if not(len(PLACES)==len(SQUADS)==25 and all(len(g)==3 for g in SQUADS)):
        raise ValueError("Expected 25 three-slot formations")
    if any(not (0<=y<HEIGHT and 0<=x<WIDTH) for y,x in PLACES):
        raise ValueError("Outside the map")
    moves=legal_moves()
    out=[f"""#define EXTRA_ACTIONS 1
constexpr int GRID={GRID}, BUILD_ID={NAV+FIGHT+WITCH}, WITCH_ID={NAV+FIGHT};
constexpr int START_GOLD={START_GOLD};
constexpr int STATE_BITS=16, TRAJECTORY={MAX_MAP_STEPS+MAX_BATTLE_STEPS};
constexpr int CELLS={EDGE_TYPES}, NAV={NAV}, STATES={STATES}, WIDTH={WIDTH};
constexpr int DAYS={MAX_DAYS}, ROUNDS={MAX_ROUNDS};
"""]
    def arr(name,vals,typ="unsigned"):
        out.append(f"__device__ const {typ} {name}[]={{"+",".join(str(int(v)) for v in vals)+"};\n")
    arr("valid",[sum(1<<a for a in m) for m in moves])
    arr("num_moves",map(len,moves))
    arr("choices",[pack(m,4) for m in moves],"unsigned long long")
    arr("delta",[r*WIDTH+c for r,c in MOVES],"int")
    arr("starts",[y*WIDTH+x for y,x in STARTS])
    arr("edge_id",borders,"unsigned char")
    arr("zone",zone)
    arr("bearing",bearings,"unsigned short")
    arr("front_mask",[3 if g[2]=="a" else 7 for g in SQUADS])
    arr("foe_hp",[pack((FOES[k][1] for k in g),10) for g in SQUADS])
    arr("foe_damage",[pack(FOES[k][2] for k in g) for g in SQUADS])
    arr("foe_xp",[FOES[k][4] for g in SQUADS for k in g])
    arr("large_mask",[sum((k in 'twTD')<<j for j,k in enumerate(g)) for g in SQUADS])
    arr("base_init",[pack(FOES[c][3] for c in g) for g in SQUADS])
    orders_for=[initiative(g,speed,imp) for speed in SPEEDS for g in SQUADS for imp in range(8)]
    unique=list(dict.fromkeys(orders_for))
    arr("schedule",[unique.index(r) for r in orders_for])
    permutations_by_group=[orders(r) for r in unique]
    arr("norders",map(len,permutations_by_group))
    arr("order_base",[sum(map(len,permutations_by_group[:k])) for k in range(len(permutations_by_group))])
    arr("turns",sum(permutations_by_group,[]))
    for j,key in ((1,"hp_limit"),(2,"power"),(3,"xp_next")):
        arr(key,[chain[min(level,len(chain)-1)][j] for chain in TREE for level in range(5)])
    arr("max_rank",[len(t)-1 for t in TREE])
    arr("build_legal",[m[-1] for m in build_rows()],"unsigned char")
    arr("m_cost",M_COST)
    arr("c_cost",C_COST)
    arr("option",[k for pair in OPTIONS for k in pair])
    arr("branch",[pack(row,4) for row in PATHS])
    arr("form_speed",FORM_SPEED)
    arr("form_acc",FORM_ACC)
    for k,j in (("cap",1),("strength",2),("threshold",3)):
        arr("form_"+k,[f[j] for f in FORMS])
    return "".join(out)


def features():
    x=np.zeros((STATES,32),dtype=np.float32)
    # Live inputs are compact bearings to the closest formation in each of
    # three bands, a health indicator, and the rank of the frontline.
    m=x[:GRID]
    code=np.arange(GRID)//EDGE_TYPES
    for band in range(3):
        choice=(code//(9**band))%9
        yx=np.asarray(((0,0),)+MOVES[:8])[choice]
        base=band*6
        m[:,base]=choice!=0
        m[:,base+1]=yx[:,1]
        m[:,base+2]=yx[:,0]
        m[:,base+3]=yx[:,1]*yx[:,0]
        m[:,base+4]=np.abs(yx[:,1])
        m[:,base+5]=np.abs(yx[:,0])
    health=(code//729)%2
    stage=code//1458
    m[:,18]=health
    m[np.arange(GRID),19+stage]=1
    m[:,22]=stage/2
    m[:,23]=(code%9==0)
    m[:,24]=(code//9%9==0)
    m[:,25]=(code//81%9==0)
    m[:,26]=health*(stage==0)
    m[:,27]=health*(stage==1)
    m[:,28]=health*(stage==2)
    m[:,30]=1

    b=x[NAV:NAV+FIGHT]
    kind,hp=np.divmod(np.arange(FIGHT),27)
    actor,health=np.divmod(kind,4)
    group,who=np.divmod(actor,4)
    idx=np.arange(FIGHT)
    b[idx,who]=1
    for i in range(3):
        cat=hp//(3**i)%3
        b[idx,4+3*i+cat]=1
        b[:,13+i]=np.array([FOES[g[i]][2] for g in SQUADS])[group]*(cat>0)/120
        b[:,16+i]=np.array([FOES[g[i]][1] for g in SQUADS])[group]*(cat>0)/350
        b[:,19+i]=np.array([g[i]=="a" for g in SQUADS])[group]*(cat>0)
    b[:,22]=group==24
    b[:,23]=health&1
    b[:,24]=health>>1
    b[:,25]=who==3
    b[:,26]=(who==3)&(group==24)
    b[:,27]=(health==3)
    b[:,28]=(group>=22)
    b[:,29]=(group<7)
    b[:,30]=-1
    extras=x[GRID:NAV]
    for j in range(6):
        extras[:,j]=(np.arange(len(extras))>>j)&1
    extras[:,29:31]=[1,-1]
    wc=x[NAV+FIGHT:-BUILD]
    wc[:]=np.repeat(b.reshape(25,16,27,32)[:,12:13],2,axis=1).reshape(-1,32)
    wc[:,29]=2
    wc[:,28]=(np.arange(WITCH)//27)%2
    for i,(m,c,gold,alive,bits) in enumerate(build_rows()):
        row=x[STATES-BUILD+i]
        row[m]=1
        row[4+c]=1
        row[14]=gold/30
        row[15]=bool(alive&1)
        row[16]=bool(alive&2)
        row[17]=bool(bits&1)
        row[18]=bool(bits&2)
        row[19]=bool(bits&4)
        row[20]=m/3
        row[21]=len(PATHS[c])/5
        row[22]=m==0
        row[23]=c==0
        row[24]=m<2
        row[25]=len(PATHS[c])<3
        row[30]=2
    x[:,31]=1
    return x


def action_mask():
    bits=np.array([sum(1<<a for a in m) for m in legal_moves()])
    out=np.zeros((STATES,9),dtype=bool)
    out[:GRID]=np.tile((bits[:,None]&(1<<np.arange(9)))!=0,(GRID//EDGE_TYPES,1))
    out[GRID:NAV]=(((np.arange(NAV-GRID)%64)|64)[:,None]&(1<<np.arange(9)))!=0
    state,code=np.divmod(np.arange(FIGHT),27)
    grp,who=np.divmod(state//4,4)
    live=(code%3!=0).astype(int)+2*(code//3%3!=0)+4*(code>=9)
    front=live&np.asarray([3 if g[2]=="a" else 7 for g in SQUADS])[grp]
    targets=np.where(front,front,live)
    near=targets&np.asarray([3,7,6,0])[who]
    mask=np.where(who==3,1,np.where(near,near,targets))
    out[NAV:NAV+FIGHT,:3]=(mask[:,None]&(1<<np.arange(3)))!=0
    out[NAV:,3]=True
    code=np.arange(WITCH)%27
    for j in range(3):
        out[NAV+FIGHT:-BUILD,j]=code//(3**j)%3!=0
    out[-BUILD:]=((np.asarray([a[-1] for a in build_rows()])[:,None]&(1<<np.arange(9)))!=0)
    return out


def greedy_policy(model):
    raw=np.tanh(features()@model["w1"])@model["w2"]
    z=raw[:,:9].copy()
    z[NAV:,:4]=raw[NAV:,10:14]
    return np.argmax(np.where(action_mask(),z,-np.inf),axis=1)
