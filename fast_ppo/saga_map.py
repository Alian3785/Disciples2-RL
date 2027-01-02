"""Configuration and device tables shared by the Legions saga and standalone maps."""
import hashlib
import json
from typing import NamedTuple
import numpy as np
from campaign_map import MOVES, route_inputs
import march_terrain as paths
import march_land as land
import march_roster as rr
from march_map import (POTIONS, TONICS, WARES, COSTS, POTION_BY_KEY, potion_factors,
                       tonic_mask, pack, terrain, GAME, _data, MAX_HOUSES)
import saga_catalog as catalog
import saga_carry as carry
from saga_rules import MAP_DIR, NAMES, DAYS, LIMITS, DUKE_XP_UNIT, DUKE_REWARDS, OPENING_XP_UNIT
from saga_geometry import geometry, movement_tables, candidate_masks
from rod_land import ROD_GROWTH
from saga_rules import TOWN_XP_UNIT, TOWN_METRICS, FINISH_COUNTERS


class City(NamedTuple):
    gate: tuple
    level: int
    name: str


def mask(indices):
    return sum(1<<int(i) for i in indices)


def count_names():
    return ("hired_places","town_upgrades","party_changes","first_join","inert_spawn","inert_overflow",
            "wave_stacks","script_orders","opened_pass","key_found","key_delivered","saga_visited",
            "rod_income","gold_income","flags","quest_city_peak","quest_kills","quest_seen","objective_distance","explored",
            "frozen","frozen_moves","frozen_turns","area_hits","side_losses","duke_lost","beth_lost",
            "gate_fell","capital_fell","ai_battles","ai_losses","ai_turns","ai_recruits","ai_spells",
            "ai_captures","ai_promotions","guard_wins","guard_lost","fort_hires","city_captures","duke_transfers",
            "baroness","baroness_dead","baroness_mp","rods","removed_rods","loot","day_limit",
            "ai_rods","ai_removed_rods","ai_rod_hires","rod_lost","rod_replaced",
            "buy_equipment","bought_spells","switch_actions","manual_moves","manual_targets","illegal",
            "saga_wins","skill_end","dead_end","duke_kills","beth_kills","completed_bonus",
            "boss_fights","boss_peak","boss_kill","duke_direct",
            "duke_xp_gained","duke_training_xp","duke_level_gains","duke_leadership_gains",
            *(f"slot_orders_{i}" for i in range(6)),*(f"slot_kills_{i}" for i in range(6)),
            *(f"slot_loss_{i}" for i in range(6)),*(f"route_{i}" for i in range(9)))


class Board:
    FACTION, TERRAIN = "legions","mixed"
    HERO, GUARD, PLANTER = "duke", 3003, 73
    EMPIRE_ARMOR = 50
    _data, paths, terrain = _data,paths,terrain
    POTIONS, TONICS, WARES, COSTS = POTIONS,TONICS,WARES,COSTS
    POTION_BY_KEY, MAX_HOUSES = POTION_BY_KEY,MAX_HOUSES
    potion_factors, tonic_mask, pack = staticmethod(potion_factors),staticmethod(tonic_mask),staticmethod(pack)
    MOVES=MOVES

    def __init__(self,mission,days,inherit=None):
        self.MISSION=i=mission
        self.MAP=NAMES[i-1]
        path=MAP_DIR/(self.MAP+".json")
        raw=path.read_bytes()
        self.SOURCE_HASH=hashlib.sha256(raw).hexdigest()
        self.SCENARIO=s=json.loads(raw)
        assert s["mission"]==mission and 2<=mission<=7
        self.CARRY=carry.read(inherit,i)
        self.DAYS=days
        s["max_steps"]=LIMITS[i-1]
        self._setup()

    def _setup(self):
        s=self.SCENARIO
        self.WIDTH=self.HEIGHT=s["size"]
        self.N=self.WIDTH**2
        self.MAX_HERO=self.VETERAN_LEVEL=s["max_hero"]
        self.MAX_BUILD,self.MAX_SPELL=s["max_build"],s["max_spell"]
        self.ACADEMY=rr.Academy(self.FACTION,"warrior",self.HERO)
        self.BUILD=mask(j for j,v in enumerate(self.ACADEMY.buildings) if v["level"]<=self.MAX_BUILD)
        self.FORTS,self.RUINS,self.SHOPS,self.CHESTS,self.MINES=(s[k] for k in ("forts","ruins","shops","bags","mines"))
        self.FORT_KEYS=[v["id"] for v in self.FORTS]
        self.CAPITAL_INDEX=next(j for j,f in enumerate(self.FORTS) if f["owner"]==1 and f["capital"])
        self.HOME=tuple(self.FORTS[self.CAPITAL_INDEX]["gate"])
        self.CITIES=[City(tuple(v["gate"]),v["level"],v["name"]) for v in self.FORTS if not v["capital"]]
        self.CAPITALS=len(self.FORTS)-len(self.CITIES)
        assert all(f["capital"]==(j<self.CAPITALS) for j,f in enumerate(self.FORTS))
        self.SPELLS=tuple(key for sh in self.SHOPS if sh["kind"]=="mage" for key,_,_ in sh["goods"])
        self.LOC=tuple(s["locations"])
        self.LOCATIONS=list(s["locations"].values())
        self.EVENTS=s["events"]
        self.GROUPS,self.FIRST,self.COPIES=catalog.groups(s,self.DAYS)
        self.ROD_HOME,self.ROD_HIRE,self.ROD_PRICE=catalog.rod_recruits(self.GROUPS,self.FORTS)
        self.IDS=[a["id"] for a in self.GROUPS]
        self.PLACES=tuple(tuple(a["pos"] or self.HOME) for a in self.GROUPS)
        self.CAMPS=self.PLACES
        self.G=len(self.GROUPS)
        self.FIELDS=self.IDS.index(self.FORT_KEYS[0])
        self.RUIN_FIRST=self.FIELDS+len(self.FORTS)
        self.CONTROL=tuple(self.IDS.index(k) for k in s["controllers"])
        self.FORT=tuple(self.FORT_KEYS.index(a["id"]) if a["id"] in self.FORT_KEYS
                        else self.FORT_KEYS.index(a["fort"]) if a["fort"] else -1 for a in self.GROUPS)
        self.MIZRAEL=next((self.FIELDS+j for j,f in enumerate(self.FORTS)
                            if f["capital"] and f["owner"]!=1),-1)
        self.GUARDIAN_KEY=(GAME[next(u["type"] for u in self.GROUPS[self.MIZRAEL]["units"] if u["type"] in rr.GUARDS)]
                           if self.MIZRAEL>=0 else None)
        self.DRAGONS=self.MASTER=self.MIZRAEL
        self.INITIAL=(0,)*len(POTIONS)
        self.COUNTERS=count_names()+tuple("event_"+v["id"] for v in self.EVENTS)
        self._geometry=None
        # Occupancy stores group index + 1 in an unsigned byte. Zero means vacant.
        if self.G>255 or len(self.CHESTS)>96 or len(self.EVENTS)>30 or len(self.FORTS)>15 or len(self.MINES)>31:
            raise ValueError(f"{self.MAP}: exceeds the configured scenario capacity")
        catalog.catalogue(self)
        self.ACADEMY.line.extend([0]*max(0,len(self.UNITS)-len(self.ACADEMY.line)))
        self.SQUADS=tuple(tuple(self.UNITS[u].number for u,_ in a) for a in self.ENEMIES)
        catalog.treasure(self)
        self.AREAS={v["id"]:j for j,v in enumerate(self.EVENTS)}
        self._goals()
        self.TARGET_SUM=mask(self.CITY_GOALS)
        self.OBJECTIVES=self._events()
        self._init_tables()

    def _goals(self):
        i=self.MISSION
        self.FOCAL={2:"KC0013",3:"KC0006",4:"KC002C",5:"KC001F",6:"KC0002",7:"KC006C"}[i]
        self.OBJECTIVE=self.IDS.index(self.FOCAL)
        self.MARKER=self.LOC.index({2:"LO0002",3:"LO0001",4:"LO0000",5:"LO0000",6:"LO0000",7:"LO0008"}[i])
        self.CITY_GOALS=[self.FORT_KEYS.index(k) for k in ("FT0008","FT0003","FT0004")] if i==5 else []

    def scenario_config(self):
        return dict(id=self.SCENARIO["id"],source=self.SOURCE_HASH,mission=self.MISSION,
                    controlled=self.SCENARIO["controllers"],goal=self.SCENARIO["goal"],
                    events=[v["id"] for v in self.EVENTS],days=self.DAYS)

    def cell(self,p):
        return self.WIDTH*int(p[0])+int(p[1])

    @staticmethod
    def city_prices():
        return land.CITY_COST

    def order_target(self,k):
        if not k:
            return -1
        if k.startswith("LO"):
            return 256+self.LOC.index(k)
        if k.startswith("FT"):
            return 512+self.FORT_KEYS.index(k)
        return self.IDS.index(k)

    def _events(self):
        info,conditions,actions=[],[],[]
        for e in self.EVENTS:
            start=len(conditions)
            trigger=0
            for c in e["conditions"]:
                k=c["kind"]
                trigger|={0:1,2:2,4:4,5:8,14:2,16:2,17:0}[k]
                obj=c["obj"]
                g=self.IDS.index(obj) if obj else -1
                if k==4:
                    g=self.FORT_KEYS.index(obj)
                loc=self.LOC.index(c["loc"]) if c["loc"] else -1
                conditions.extend([k,g,loc,c["period"] or (1 if c["item"]=="runic_key" else 2)])
            effect=len(actions)
            for a in e["effects"]:
                k=a["kind"]
                obj=a["obj"]
                g=self.IDS.index(obj) if obj and obj in self.IDS else -1
                loc=self.LOC.index(a["loc"]) if a["loc"] else -1
                actor=a["player"]
                val=int(a["value"])
                if k==7:
                    g=self.AREAS.get(a["event"],-1)
                if k==9:
                    g=self.ITEM_REWARD[a["item"]]
                if k==19:
                    val=catalog.QUEST_FLAGS[a["item"]]
                if k==15:
                    g=int(obj[-4:],16)
                if k in (1,4,5,6,10,18,20) and g<0:
                    raise ValueError((e["id"],a))
                actions.extend([k,g,loc,actor,val,a["order"],self.order_target(a["target"]),a["spell"]])
            info.extend([start,len(conditions),effect,len(actions),mask(e["players"]),
                         int(e["once"]),1 if trigger&1 else trigger])
        return (np.asarray(info,np.int32),np.asarray(conditions,np.int32),np.asarray(actions,np.int32))

    def _init_tables(self):
        G=self.GROUPS
        reg=[]
        for j,g in enumerate(G):
            k=g["id"]
            gtype=0 if j<self.FIELDS else 1 if j<self.RUIN_FIRST else 2 if j<self.FIRST else 3
            if k.startswith("SS"):
                gtype=4
            reg.append([self.cell(g["pos"]) if g["pos"] else -1,g["owner"],g["order"],self.order_target(g["target"]),
                        g["move"],g["sight"],g["leadership"],self.CHIEFS[j],
                        int(g["flying"]),int(g["water"]),gtype,self.COPIES.get(k,1),self.DROPS[j],
                        self.CONTROL.index(j) if j in self.CONTROL else -1,
                        int(bool(g["units"])),self.FORT[j]])
        self.REG=np.array(reg,np.int32)
        yy,xx=np.indices((self.WIDTH,self.WIDTH))
        self.ENTRY=np.zeros((self.WIDTH,self.WIDTH),np.uint32)
        for i,event in enumerate(self.EVENTS):
            if self.OBJECTIVES[0][i*7+6]&2:
                for c in event["conditions"]:
                    if c["kind"] in (2,14,16):
                        y,x,r=self.SCENARIO["locations"][c["loc"]]
                        self.ENTRY[np.maximum(abs(yy-y),abs(xx-x))<=r]|=1<<i
        self.SHOP_CODES=[{"merchant":1,"mage":2,"mercs":3,"trainer":4}[s["kind"]] for s in self.SHOPS]
        self.CURRENT_LAND=None

    def geography(self):
        if self._geometry is None:
            self._geometry,self.REMOVED=geometry(self.SCENARIO)
            self._geometry.update(movement_tables(self._geometry,self.WIDTH,self.MOVES,paths.PROFILES))
            self._geometry.update(candidate_masks(self,self._geometry["sg_watch"]))
        return self._geometry

    def buffers(self):
        commanders={self.GROUPS[g]["units"][next(i for i,u in enumerate(self.GROUPS[g]["units"]) if u["lead"])]["type"] for g in self.CONTROL}
        return dict(**self.geography(),sg_info=self.REG,sg_entry=self.ENTRY,sg_hp=np.array(self.HEALTH,np.uint64),
                    sg_commander=np.asarray([u.number in commanders for u in self.UNITS],np.uint8),
                    sg_event=self.OBJECTIVES[0],sg_cond=self.OBJECTIVES[1],sg_act=self.OBJECTIVES[2],
                    sg_xp=np.asarray(self.EXPERIENCE,np.uint16),sg_loot=np.array(self.LOOT,np.int32),
                    sg_advance=self.AI_NEXT,sg_growth_boost=np.ones(1,np.int32))

    def constants(self):
        q=self.SCENARIO
        h=rr.source(self.PLANTER)
        import march_skills as skills
        sid=self.MISSION
        num=self.cell
        return dict(sg_forest_unlock=skills.minimums(self.FACTION,"warrior")["forestwalk"],
                SG_WARRIORS=mask(q.get("warriors",(1,2,3,4))),
                SG_MISSION=sid,SG_PARTIES=len(self.CONTROL),SG_FIRST=self.FIRST,SG_FIELDS=self.FIELDS,
                SG_XP_UNIT=TOWN_XP_UNIT if getattr(self,"TOWN_FOCUS",False) else DUKE_XP_UNIT,
                SG_XP_WIN=DUKE_REWARDS["win_xp"],SG_OPENING_UNIT=OPENING_XP_UNIT,
                SG_LEVEL_PAY=DUKE_REWARDS["level"],SG_RANK_PAY=DUKE_REWARDS["leadership"],
                SG_FORTS=len(self.FORTS),SG_CAPS=self.CAPITALS,SG_PLACES=len(self.LOC),SG_SHOPS=len(self.SHOPS),
                SG_EVENTS=len(self.EVENTS),SG_DUKE=self.CONTROL[0],SG_HOME=self.CAPITAL_INDEX,
                SG_OBJECTIVE=self.OBJECTIVE,SG_MARKER=self.MARKER,SG_GOALS=self.TARGET_SUM,
                SG_END=self.LOC.index("LO0002") if sid==4 else self.MARKER,
                SG_KEY=next((j for j,v in enumerate(self.RUINS) if "runic_key" in v["items"]),0),
                SG_HEIRLOOMS=len(self.CARRY_KEYS),SG_SKILLS=self.CARRY["skill_mask"],SG_CARRY=self.CARRY["level"],
                SG_ROUTES=len(self.LOC)+len(self.SHOPS)+len(self.MINES)+len(self.RUINS),
                SG_ARENA=self.G,SG_KNOWN=mask(j for j,e in enumerate(self.EVENTS) if e["enabled"]),
                SG_RACES=mask(int(v) for v in q["bank"] if int(v)>1),SG_GOODS=len(self.PRICES),
                SG_PHASES=2 if sid in (4,5) else 1,SG_COMPACT=self.COMPACT,
                SALT_SIZE=self.WIDTH,SALT_GUARD=self.ID[GAME[self.GUARD]],SALT_SLOT=1,SALT_GOLD=q["bank"]["1"],
                SALT_START_LEVEL=self.CARRY["level"],SALT_RUINS=len(self.RUINS),SALT_MINES=len(self.MINES),
                SALT_BUILD=self.BUILD,SG_HERO=self.MAX_HERO,SG_TIER=self.MAX_BUILD,SG_MAGIC=min(4,self.MAX_SPELL),
                BARONESS_COST=int(h["recruit_cost"][1:5]),BARONESS_MP=h["movement"],BARONESS_ID=4096,
                ROD_COST=150,ROD_GROWTH=ROD_GROWTH,U_BARONESS=self.NUM[self.PLANTER],START_BAGS=0,START_STOCK=0)

    def tables(self,lut,book):
        lut("region_end",[len(self.GROUPS)])
        lut("salt_armor",[0]*self.G)
        lut("fear_protected",(int(self.FIELDS<=j<self.FIRST) for j in range(self.G)))
        lut("sg_control",self.CONTROL)
        lut("sg_story_guard",[self.IDS.index(key) if key in self.IDS else -1
                             for key in ("KC0023","KC0021","KC0020","KC0007","KC0064","KC00B4","KC00B5")])
        lut("sg_initial_skill",self.SKILLS)
        # Exclude scenario-only keys when ranking replays for inheritance.
        from saga_rules import QUEST_ITEMS
        import march_equipment as eq
        cash=eq.sale_prices()
        lut("sg_permanent",[sum(n for k,n in obj.items() if k not in QUEST_ITEMS and k not in cash
                         and k not in eq.db.MAGIC_BY_KEY) for obj in self.SOURCES])
        lut("sg_heirlooms",[a for couple in self.CARRY_KEYS for a in couple] or [-1,-1])
        lut("sg_ftop",[self.cell(f["pos"]) for f in self.FORTS])
        lut("sg_idle",[int(self.MISSION==7 and (v["id"] in {"KC00B4","KC00B5"} or
                (v["owner"]==1 and j not in self.CONTROL and (j<self.FIELDS or j>=self.FIRST))))
                for j,v in enumerate(self.GROUPS)])
        lut("sg_fgate",[self.cell(f["gate"]) for f in self.FORTS])
        lut("sg_fowner",[f["owner"] for f in self.FORTS])
        lut("sg_ftreasure",self.FORT_CHEST)
        lut("sg_startgold",[self.SCENARIO["bank"].get(str(k),0) for k in range(5)])
        # Match Territory::owner. Direct expansion never visits a mine
        # centre, which is painted separately when a front touches its rim.
        geo=self.geography()
        mines=geo["sg_mine_bit"]!=0
        if np.any(geo["fort_reach"][mines] | geo["rod_reach"][mines]):
            raise ValueError("A growth order contains a mine centre")
        colors=geo["sg_owner"]
        lut("sg_initial_colors",(sum(int(x)<<(4*j) for j,x in enumerate(colors[t:t+8]))
                                 for t in range(0,len(colors),8)),"unsigned")
        planters=[int(any(u["lead"] and u["type"] in catalog.ROD_UNITS for u in g["units"]))
                  for g in self.GROUPS]
        lut("sg_planter",planters)
        lut("sg_planter_ids",[i for i,v in enumerate(planters) if v])
        lut("sg_fort_mines",[mask(j for j,m in enumerate(self.MINES)
                           if self.geography()["sg_watch"][self.cell(m["pos"]),mode] & (1<<f))
                           for f in range(len(self.FORTS)) for mode in range(2)])
        lut("sg_rod_home",self.ROD_HOME)
        lut("sg_rod_hire",self.ROD_HIRE)
        lut("sg_rod_price",self.ROD_PRICE)
        lut("sg_ruin_gold",[v["gold"] for v in self.RUINS])
        lut("sg_ruin_reward",self.RUIN_CHEST)
        lut("sg_entrance",[self.cell(s["gate"]) for s in self.RUINS])
        lut("sg_mines",[self.cell(m["pos"]) for m in self.MINES])
        lut("sg_resource",[m["resource"] for m in self.MINES])
        lut("sg_site",[self.cell(s["pos"])+2*self.WIDTH+2 for s in self.SHOPS])
        lut("sg_chest",[self.cell(s["pos"]) for s in self.CHESTS])
        lut("sg_drop",self.BAG_CHEST)
        lut("sg_y",[v[0] for v in self.LOCATIONS])
        lut("sg_x",[v[1] for v in self.LOCATIONS])
        lut("sg_waypoint",[self.cell(v) for v in self.LOCATIONS])
        lut("sg_radius",[v[2] for v in self.LOCATIONS])
        lut("sg_kind",self.SHOP_CODES)
        lut("sg_offsets",[lo for lo,hi in self.MARKET]+[len(self.PRICES)])
        product=[]
        for price,n,*p in self.PRICES:
            a=p[0]
            if isinstance(a,str):
                a=next(j for j,v in enumerate(book.rows) if v["id"]==a)
            product.extend((price,n,a))
        lut("sg_product",product)
        lut("sg_opening",[q for q in self.CITY_GOALS] or [-1,-1,-1])
        lut("sg_ai_fighter",[0,0,self.NUM[1],self.NUM[36],self.NUM[86]])
        lut("sg_ai_mage",[0,0,self.NUM[6],self.NUM[26],self.NUM[80]])
        lut("sg_ai_hire",[0,0,*[int(rr.source(i)["recruit_cost"][1:5]) for i in (1,36,86)]])
        lut("sg_ai_archer",[0,0,*[int(rr.source(i)["recruit_cost"][1:5]) for i in (6,26,80)]])
        spells=[v["id"] for v in book.rows]
        para=spells.index("g000ss0053") if "g000ss0053" in spells else -1
        lut("sg_area",({"g000ss0089":2,"g000ss0090":2,"g000ss0091":3}.get(k,0) for k in spells))
        return ("#define LEGIONS_SAGA 1\n#define SAGA_GROWTH 1\n#define RECORD_MARCH 1\n#define MARCH_TRACE_LIMIT 131072\n" + f"constexpr int YOLAN_MASK={book.trade},"
                f"SG_PARALYZE={para},SG_FREEZE={0 if para<0 else 1<<para};\n")

    def inputs(self,x,legal,goal,landmark):
        route_inputs(x,legal,goal,landmark)
        def rows(base,n,features,allowed):
            y=x[base:base+n]
            q=np.arange(n)
            y.fill(0.)
            y[:,0]=1.
            y[:,1:1+features]=(q[:,None]>>np.arange(features))&1
            y[:,16:16+features]=1-y[:,1:1+features]
            legal[base:base+n]=np.maximum(1,allowed(q))
            return y,q
        # The 6 bits select available commanders. A separate bit enables end-day.
        rows(2048,2048,11,lambda q:q&127)
        rows(4096,256,8,lambda q:3)
        rows(4352,256,8,lambda q:1+2*q)
        rows(4608,256,8,lambda q:1+2*q)
        rows(4864,256,8,lambda q:1+2*q)
        rows(5120,512,9,lambda q:1+2*(q&255))
        # A separate menu for taking a living defender by formation slot.
        # Its six low bits encode the mask, the others capacity and location.
        take,_=rows(5632,512,9,lambda q:1+2*(q&63))
        take[:,14]=1.
        # Rest, visible objective, enemy, chest, town/ruin, home, trade,
        # exploration and manual direction. The low 7 bits are the legal offers.
        a,q=rows(goal,8192,13,lambda q:257|((q&127)<<1))
        a[:,29]=(q>>7)&1
        a[:,30]=(q>>8)&1
        a[:,31]=(q>>9)&1
        rows(landmark+2048,2048,11,lambda q:1+2*(q&255))
        rows(landmark+4096,2048,11,lambda q:q&255)
        if getattr(self,"TOWN_FINISH",False):
            rows(landmark+6144,2048,11,lambda q:q&255)
        else:
            rows(landmark+6144,2048,11,lambda q:1+2*(q&255))

    @staticmethod
    def metrics(a,n,book):
        if a["illegal"] or a["inert_overflow"] or a["saga_wins"]!=a["wins"]:
            raise RuntimeError(f"Saga invariant violated {a['illegal']} {a['inert_overflow']} {a['saga_wins']} {a['wins']}")
        extra={}
        if "target_peak_1" in a:
            cities={key:[a[f"target_{key}_{j}"] for j in range(3)] for key in TOWN_METRICS}
            cities["peak"]=[a[f"target_peak_{j}"] for j in range(1,4)]
            one,two,three=cities["peak"]
            if not (n>=one>=two>=three==a["wins"] and sum(cities["peak"])==a["quest_city_peak"]
                    and sum(cities["pair"])==two and sum(cities["taken"])<=a["city_captures"]
                    and all(d<=u<=min(t,one) and l<=t for d,u,t,l in zip(cities["defended"],
                            cities["unique"],cities["taken"],cities["lost"],strict=True))):
                raise RuntimeError(f"Inconsistent S104 capture counters: {cities}")
            extra["targets"]=dict(**cities,hires=a["target_hires"],offered=a["target_offered"],
                                  chosen=a["route_1"],asteroth=a["slot_kills_1"])
            if FINISH_COUNTERS[0] in a:
                counts=[a[k] for k in FINISH_COUNTERS]
                if not(two>=counts[0]>=counts[1]>=counts[2] and two>=counts[3]>=counts[4]):
                    raise RuntimeError(f"Inconsistent third gate counts: {counts}")
                extra["targets"]["finish"]=counts
        return dict(days=1+a["nights"]/n,duke_level=a["hero_levels"]/n,
                    duke_victories=a["duke_kills"]/n,bethrezen_victories=a["beth_kills"]/n,
                    direct_duke=a["duke_direct"]/n,
                    duke_xp_gained=a["duke_xp_gained"]/n,duke_training_xp=a["duke_training_xp"]/n,
                    duke_level_gains=a["duke_level_gains"]/n,duke_leadership_gains=a["duke_leadership_gains"]/n,
                    contact=a["quest_seen"]/n,loss_duke=a["duke_lost"]/n,loss_beth=a["beth_lost"]/n,
                    loss_capital=a["capital_fell"]/n,loss_gate=a["gate_fell"]/n,
                    orders=[a[f"slot_orders_{i}"]/n for i in range(6)],
                    transfers=a["duke_transfers"]/n,allegiance_changes=a["party_changes"]/n,
                    army_battles=a["ai_battles"]/n,
                    casts=a["spell_casts"]/n,paralysis=a["frozen"]/n,
                    switches=a["switch_actions"]/n,baronesses=a["baroness"]/n,
                    key_found=a["key_found"]/n,opened=a["opened_pass"]/n,
                    city_peak=a["quest_city_peak"]/n,scouting=a["explored"]/n,
                    boss_fights=a["boss_fights"]/n,boss_peak=a["boss_peak"]/n,boss_kill=a["boss_kill"]/n,**extra)
