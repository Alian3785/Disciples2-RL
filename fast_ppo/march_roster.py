"""Campaign rosters. Source numbers are the last four digits of GUnits.
The two neutral versions of a unit can have different powers. Keep both IDs.
No unit, leader or map is read from the previous training checkpoint.
"""
from collections import Counter
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.append(str(ROOT.parent))
from stoix.envs.number_grid_lords import LORDS, STARTING_PARTIES
from stoix.envs.number_grid_terrain_data import FLYING_HERO_IDS
from stoix.envs import number_grid_hero_skills as skills

DATA = ROOT.parent / "stoix/envs/data"
_data = json.loads((DATA/"units.json").read_text(encoding="utf-8-sig"))
GAME = {int(v["game_id"][-4:]): k for k,v in _data.items()}
assert len(GAME) == len(_data)
def source(num):
    return _data[GAME[num]]

# Category 8 is a capital guardian. Subrace 11 includes the non-leader
# mermaid, triton, kraken and sea serpent, not just WATER_ONLY leaders.
GUARDS = {n for n in GAME if source(n)["game_data"]["UNIT_CAT"] == "8"}
WATER = {n for n in GAME if source(n)["game_data"]["SUBRACE"] == "11" or
         source(n)["game_data"]["WATER_ONLY"] == "T"}
# Uther, Nidhogg, Asteroth, Bone Lord, Elven Queen, Drega Zul and
# the quest bosses in Rise of the Elves, including their leader doubles.
BOSSES = {n+d for n in (6001,6002,6010,6011,6017,6018,6020,6021,
                        8001,8002,8003,8004,8006,8007,8008,8049,8050) for d in (0,100) if n+d in GAME}
ELIGIBLE = set(GAME) - GUARDS - WATER - BOSSES
GUARDIAN_KEY = GAME[3001]
MERCENARY = 5017
# Stable codes for the actor, 1..7 are the first seven levels of the Duke.
# Everything else is allocated by game ID (including all other Legions branches).
START = (52,53,54,166,62,63,67,64,171,68,66,65,173,172,55,56,167,57,58,59,61,69,
         5017,60,168,169,170)
BASES = set(ELIGIBLE) | {3001}
assert set(START) <= BASES
KEYS = [GAME[n] for n in (*START,*sorted(BASES-set(START)-{70}))]
# Home hires are ordered by field role. Slot 3 needs its own building.
# The sixth option is the separate, single goblin at the mercenary camp.
FACTIONS = {
    "legions": (70, (52,62,55,69,57)),
    "undead_hordes": (96, (86,78,80,92,93)),
    "empire": (19, (1,11,6,18,8)),
    "elves": (8009, (8014,8031,8018,8029,8025)),
    "mountain_clans": (44, (36,29,26,43,33)),
}
# Use the reference formation only to identify the leader and its slot.
# March always starts solo. The ruler and the leader can be chosen separately.
def starting_hero(formation):
    (entry,) = [(int(_data[k]["game_id"][-4:]), pos) for pos,k in enumerate(formation)
                if k and _data[k].get("hero")]
    return entry

LEADERS = {fac:{kind:starting_hero(slots) for kind,slots in choices.items()}
           for fac,choices in STARTING_PARTIES.items()}
HEROES = {n for heroes in LEADERS.values() for n,_ in heroes.values()}
assert len(HEROES)==15 and HEROES <= BASES
def hero_name(n):
    return re.sub("[^a-z0-9]+","_",source(n)["english_name"].lower()).strip("_")

def leader_spec(faction,lord,hero="auto"):
    if lord not in LORDS:
        raise ValueError(f"Unknown lord {lord}")
    query=hero.lower().replace("-","_")
    for kind,(n,slot) in LEADERS[faction].items():
        v=source(n)
        if ((hero=="auto" and kind==lord) or
                query in (hero_name(n),GAME[n],v["game_id"].lower(),v["name"].lower(),str(n))):
            return n,slot
    names=", ".join(hero_name(n) for n,_ in LEADERS[faction].values())
    raise ValueError(f"Choose one of {names} for {faction}, got {hero}")
_BLUEPRINTS=json.loads((DATA/"buildings.json").read_text(encoding="utf-8-sig"))["factions"]
MAX_HOUSES=22

def tree(faction):
    hero,offers=FACTIONS[faction]
    assert source(hero)["faction"]==faction and source(hero)["role"]=="melee"
    found={}
    for line,root in enumerate(offers):
        todo=[root]
        while todo:
            n=todo.pop()
            v=source(n)
            assert v["faction"]==faction and n not in found
            found[n]=line
            for key in v["upgrades"]:
                child=_data[key]
                assert child["size"]==v["size"]
                todo.append(int(child["game_id"][-4:]))
    return found

FAMILY={fac:tree(fac) for fac in FACTIONS}
PLAYABLE=set().union(*FAMILY.values(),HEROES,{MERCENARY})
TERMINAL={n for n in PLAYABLE if not source(n)["upgrades"]}


class Unit(NamedTuple):
    key: str
    name: str
    level: int
    hp: int
    damage: int
    accuracy: int
    armor: int
    initiative: int
    role: int
    size: int
    exp: int
    threshold: int
    heal: int
    revive: int
    regen: int
    secondary: int
    chance: int
    number: int
    base: int
    price: int

PRICETABLE=json.loads((DATA/"training_prices.json").read_text(encoding="utf-8-sig"))
def stat(num,level,base):
    v=source(num)
    growth=v["growth"]
    def amounts(bound):
        return max(0,min(level,bound)-v["level"]),max(0,level-max(v["level"],bound))
    early,late=amounts(growth["threshold"])
    def value(key,i):
        return v[key]+growth["early"][i]*early+growth["late"][i]*late
    def secondary(key,i):
        return v[key]+growth["secondary_early"][i]*early+growth["secondary_late"][i]*late
    price=0
    if num in PLAYABLE:
        native,bound,initial,a,b=PRICETABLE[v["game_id"].lower()]
        first,last=amounts(bound)
        price=initial+first*a+last*b
    return Unit(GAME[num], "Людоед" if num==5015 else ("Дух Фенрира" if num==190 else v["name"]),level,
        min(9999,value("max_hp",0)),min(300,value("damage",1)),
        min(100,value("accuracy",2)),min(90,value("armor",3)),
        min(150,value("initiative",4)),{"melee":0,"ranged":1,"area":2,"healer":3}[v["role"]],v["size"],
        v["exp_kill"]+early*growth["kill_early"]+late*growth["kill_late"],
        v["exp_required"]+early*growth["required_early"]+late*growth["required_late"],
        v["heal_gold_per_hp"],v["revive_gold"],v["regeneration"],
        min(300,secondary("secondary_damage",0)),min(100,secondary("secondary_accuracy",1)),
        num,base,price)

def catalogue():
    units=[Unit("","—",*([0]*18))]
    ids={70:1}
    indices={}
    def append(n,level):
        ident=len(units)
        ids.setdefault(n,ident)
        units.append(stat(n,level,ids[n]))
        indices[n,level]=ident
    for level in range(1,8):
        append(70,level)
    for k in KEYS:
        v=_data[k]
        append(int(v["game_id"][-4:]),v["level"])
    for n in sorted(TERMINAL):
        for level in range(8 if n==70 else source(n)["level"]+1,100):
            append(n,level)
    assert max(ids.values())<1024 and len(units)<65535
    assert all(units[ids[n]].hp<1024 for n in ELIGIBLE)
    assert all(0<u.price for u in units if u.number in PLAYABLE)
    return tuple(units),ids,indices

UNITS, NUM, LEVELS = catalogue()
ID = {GAME[n]:i for n,i in NUM.items()}
NEXT_RANK = tuple(LEVELS.get((v.number,v.level+1),0) for v in UNITS)
LOWER = tuple(ID.get(_data[v.key]["lower_form"],0) if v.key else 0 for v in UNITS)
TRAINING_PRICES=tuple(v.price for v in UNITS)

@lru_cache(maxsize=15)
def hero_ranks(n,lord):
    # Apply each skill once, at the relevant promotion, before further growth.
    # The unmodified level-one rows are also used by neutral patrols.
    v=source(n)
    keys=("max_hp","damage","accuracy","armor","initiative")
    stats=[v[k] for k in keys]
    g=v["growth"]
    bonuses=[*v["level_bonuses"],skills.might_bonus(dict(lord_type=lord))]
    ranks={}
    for level in range(v["level"]+1,100):
        inc=g["early" if level<=g["threshold"] else "late"]
        stats=[a+b for a,b in zip(stats,inc,strict=True)]
        for bonus in bonuses:
            if bonus["level"]==level:
                i=keys.index(bonus["stat"])
                value=stats[i]*bonus["multiplier"]+bonus["bonus"]
                stats[i]=int(value+.5) if bonus["rounding"]=="half_up" else round(value)
        stats[2]=min(stats[2],100)
        idx=LEVELS[n,level]
        ranks[idx]=UNITS[idx]._replace(hp=min(9999,stats[0]),damage=min(300,stats[1]),
            accuracy=stats[2],armor=min(90,stats[3]),initiative=min(150,stats[4]))
    return ranks

class Academy:
    """Five lines, two possible choices at a fork and one build per day."""
    def __init__(self,faction,lord="warrior",choice="auto"):
        _,roots=FACTIONS[faction]
        hero,self.slot=leader_spec(faction,lord,choice)
        self.lord=lord
        self.flying=source(hero)["game_id"].lower() in FLYING_HERO_IDS
        self.temple=next(v["gold"] for v in _BLUEPRINTS[faction]["buildings"] if v["name"]=="Храм")
        self.hero=NUM[hero]
        self.offers=tuple(NUM[n] for n in (*roots,MERCENARY))
        self.prices=tuple(int(source(n)["recruit_cost"][1:5]) for n in (*roots,MERCENARY))
        self.buildings=tuple(x for x in _BLUEPRINTS[faction]["buildings"]
                             if x["branch"] in range(5) and x["unit"])
        assert len(self.buildings)<=MAX_HOUSES
        idx={v["name"]:i for i,v in enumerate(self.buildings)}
        orig={v["original_id"]:i for i,v in enumerate(self.buildings)}
        self.requires=tuple(sum(1<<idx[k] for k in v["requires"]) for v in self.buildings)
        self.blocks=tuple(sum(1<<idx[k] for k in v["blocks"]) for v in self.buildings)
        self.hire_gate=orig[source(roots[3])["recruit_building"]]
        self.transitions={}
        self.line=[0]*len(UNITS)
        # 0 means no building, indices 1..22 are one-based; five extra
        # parents represent recruitment roots without prerequisites.
        links=[[] for _ in range(MAX_HOUSES+5)]
        links[MAX_HOUSES+3].append(self.hire_gate)
        for n,line in FAMILY[faction].items():
            v=source(n)
            self.line[NUM[n]]=line+1
            if not v["upgrades"]: continue
            parent=(orig[v["upgrade_building"]] if n!=roots[line]
                    else self.hire_gate if line==3 else MAX_HOUSES+line)
            for key in v["upgrades"]:
                house=orig[_data[key]["upgrade_building"]]
                if parent<MAX_HOUSES:
                    assert self.requires[house]&(1<<parent)
                links[parent].append(house)
                self.transitions.setdefault(NUM[n],[]).append((1<<house,ID[key]))
        assert sorted(i for row in links for i in row)==list(range(len(self.buildings)))
        self.options=[]
        self.forks={}
        for parent,row in enumerate(links):
            assert len(row)<=2
            # Keep the more advanced melee and support paths easy to identify.
            row.sort()
            if len(row)==2:
                assert self.blocks[row[0]]&(1<<row[1]) and self.blocks[row[1]]&(1<<row[0])
                self.forks[parent]=len(self.forks)
            self.options.append(tuple(q+1 for q in row)+(0,)*(2-len(row)))
        assert len(self.forks)<=10
        self.fork_codes=[self.forks.get(i,0) for i in range(len(links))]
        self.movement=source(hero)["movement"]
        self.pathfinding=round(self.movement*skills.PATHFINDING_PERCENT/100)
        self.capacity=source(hero)["leadership"]-1
        assert self.capacity==3

@lru_cache(maxsize=45)
def academy(faction,lord,choice):
    return Academy(faction,lord,choice)

ACADEMIES={key:academy(key,"warrior","auto") for key in FACTIONS}
assert ACADEMIES["legions"].offers==(8,12,22,29,25,30)

# Each item is a list of compatible occupants. Small melee fighters take
# the front, small ranged/support the rear, large ones take a whole column.
# Assign centre, left and right in that order. Never silently drop a fighter.
def squad(row, units=UNITS, numbers=NUM):
    if not row or len({source(n)["faction"] for n in row})!=1:
        raise ValueError(f"Mixed or empty squad {row}")
    large,front,back=[],[],[]
    for n in row:
        v=units[numbers[n]]
        (large if v.size==2 else front if not v.role else back).append(numbers[n])
    order=(1,0,2)
    if len(large)+max(len(front),len(back))>3:
        raise ValueError(f"Overlapping formation {row}")
    slots=list(zip(large,order))
    columns=order[len(large):]
    slots+=list(zip(front,columns))
    slots.extend((k,j+3) for k,j in zip(back,columns))
    assert len(slots)==len(row)
    return tuple(sorted(slots,key=lambda x:x[1]))

# Armies are arranged by origin. Difficulty and map placement are separate.
# A leader flag alone does not make a new species. Prefer the standard
# combatant for both the neutral copies and the elven/Legions duplicates.
def variant(n):
    if 5100<=n<=5139: return n-100
    if 5200<=n<=5380: return n-5200
    if n==7050: return 50
    if 8100<=n<8200 or 6100<=n<=6121: return n-100
    if 105<=n<=107: return n-30
    return n

VARIANTS = {n:variant(n) for n in ELIGIBLE if n!=variant(n)}
KINDS = {variant(n) for n in ELIGIBLE}
assert KINDS<=ELIGIBLE
EMPIRE_PATROLS = (
    (23,8),(4,5,20,9,16),(19,24,10,12),(18,21,152),
    (25,22,17),(14,15,157,150,13,153),
)
LEGION_PATROLS = (
    (52,62),(74,55,71,63),(57,67,171),(70,75,56),
    (53,58,68,72),(69,76,73),(54,65,66),
    (59,173,64),(60,77),(61,166,172),(167,168),(169,170),
)
CLAN_PATROLS = (
    (48,49,47,33),(29,43,45),(46,36,26,34),
    (30,38,161,35),(39,40,44,160,162,28),
    (41,164,190,31),(32,163,50),(51,165,33,27),(158,159),
)
HORDE_PATROLS = (
    (86,100,78,80),(101,97,81,79),(87,96,85,82),(90,98,78,84),
    (93,99,103),(102,91,83),(88,92,174),(94,89,175),
    (95,177,178),(104,179,176),(180,181),
)
ELVEN_PATROLS = (
    (8036,8013,8018,8022,8025),(8009,8015,8019,8027,8033),
    (8016,8010,8032,8020),(8029,8011,8021),(8014,8012,8023,8034),
    (8038,8028,8024),(8017,8035,8051),(8030,8039,8052),
)
NEUTRALS = (
    (5001,5002),(5003,6006,6008),(5030,5031),(5017,5018),
    (5013,5012,5014,8048),(5015,8047),(5024,5025),
    (5032,5040,8046),(5037,5038),(5039,8045,8005),(5035,5036),
    (5005,5011,5007,5006,5009),(5004,5010,5008),
    (5033,6009,6013),(5034,6004,6003),(6005,6015),
    (6007,8041,8042),(8041,8043,8044),(6012,6016),(5033,6019),
)
DRAGON_ROWS = ((5023,),(5020,),(5021,),(5022,),(5019,))
MASTER_ROW = (6014,)
ELITE_ROW = (156,3,155,151,154,7)
CITY_GUARDS = ((1,6),(37,26))
GARRISONS = ((2,1,11),(38,36,33,27))
RUIN_ROWS = ((5016,5018),(8037,8026,8031))
PATROLS = EMPIRE_PATROLS+LEGION_PATROLS+CLAN_PATROLS+HORDE_PATROLS+ELVEN_PATROLS+NEUTRALS
