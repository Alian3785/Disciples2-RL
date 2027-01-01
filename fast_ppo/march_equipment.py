"""Compile the shared campaign catalogue into a small, scenario-specific kit.

Each permanent acquisition has one source bit. Copies remain owned when a
more expensive item wins a slot. Battle supplies are selected by key, never
by price. Physical copies have independent charge histories.
"""
import json
from pathlib import Path

import numpy as np

import march_land  # set up standalone imports of the campaign data
from stoix.envs import number_grid_item_catalog as db
import march_skills as skills

# Three non-castable scroll trophies are VALUABLE in the JAX campaigns.
ITEMS = {p["key"]:p for p in db.BASE_ITEMS if not p["key"].endswith("_scroll")}
DEFAULT_CHESTS = (
    "banner_might", "etched_circlet", "bethrezens_claw", "orb_of_life",
    "talisman_of_lightning", "tome_sorcery", "boots_traveling",
)
GEMS = ({"emerald":1, "ruby":1}, {"sapphire":1, "diamond":1})
DEFAULT = {"chests":[*({name:1} for name in DEFAULT_CHESTS), *GEMS]}
N_CHESTS = len(DEFAULT["chests"])
RUIN_START, CITY_START, START = N_CHESTS, N_CHESTS+2, N_CHESTS+4
# A bit represents the priced valuables in a single non-repeatable source.
# The two caches also exist in the reduced Claw-only equipment profile.
CLAW_GOODS = ({},)*len(DEFAULT_CHESTS)+GEMS+({},)*5
SALE_COUNTERS = ("gear_sale","sale_gold","sale_count","sale_events",
                 *(f"sold_source_{i}" for i in range(16)))
SLOTS = ("artifact_1", "artifact_2", "banner", "book", "boots")
COUNTERS = ("gear_found","gear_equips","gear_replacements","gear_boot_mp","gear_xp",
            "gear_drained","gear_proc","gear_fast_retreat","gear_discount",
            "gear_begin","gear_full","gear_bonus_rests","gear_ward","gear_failures",
            "gear_reserved","gear_orbs","gear_talisman","gear_charges","gear_used_up",
            "gear_raised","gear_spawns","gear_healing","gear_damage","gear_actions",
            "gear_initial","gear_recovered","gear_equip_prompts","gear_equip_details",
            *("gear_"+name for name in SLOTS))
# One-based campaign attack source IDs translated to March's local bit masks.
SOURCES = {db.EARTH:"earth", db.FIRE:"fire", db.WATER_SOURCE:"water",
           db.DEATH:"death", db.MIND:"mind", db.AIR:"air"}
STATUS = {"paralysis":1,"poison":2,"decay":3,"imp":4}
# Actor categories for the two battle slots. Potion-only menus stay unchanged.
ROLE = (1,2,3,4,4,5,6,7,5,5,5,5,5)
FAMILIES = ("orb", "talisman")
PAGE_SIZE = 8


def read_layout(path):
    if path is None:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sale_prices():
    return {k:p["price"]*db.SELL_PERCENT//100 for k,p in ITEMS.items()
            if p["category"]==db.VALUABLE and p["price"]>0}


def merchandise(gear):
    """Keep enough information to remove only valuables from mixed sources."""
    prices = sale_prices()
    return [{k:q for k,q in items.items() if k in prices}
            for items in (gear.sources if gear else CLAW_GOODS)]


def sale_tables(gear, lut):
    goods = merchandise(gear)
    prices = sale_prices()
    lut("sale_value", (sum(prices[k]*q for k,q in row.items()) for row in goods))
    lut("sale_pieces", (sum(row.values()) for row in goods))
    return sum(bool(row)<<i for i,row in enumerate(goods))


def chest_mask(gear, board):
    """A custom layout can leave a cache empty. Never target or reward it."""
    sources = gear.sources if gear else CLAW_GOODS
    return sum(1<<i for i, potions in enumerate(board.LOOT)
               if any(potions) or sources[i] or (gear is None and i==2))


def sale_metadata(gear, board):
    return dict(percent=db.SELL_PERCENT, unit_prices=sale_prices(),
                approaches_yx=board.COUNTER, chests_yx=board.CHESTS,
                active_chests=chest_mask(gear,board),
                valuables_by_source=merchandise(gear))


def pickups_by_chest(a):
    return [a["artifact" if i==2 else f"bag{i}"] for i in range(N_CHESTS)]


def acquisitions(a,n,gear):
    sources = pickups_by_chest(a)+[a["ruin0"],a["ruin1"],a["city0"],a["city1"],n]
    if gear:
        sources.extend(a[f"event_gear_{i}"] for i in range(len(gear.sources)-START-1))
    return sources


def sale_metrics(a, n, gear):
    sources = acquisitions(a,n,gear)
    prices = sale_prices()
    acquired, sold = {}, {}
    for i,(items,count) in enumerate(zip(merchandise(gear),sources,strict=True)):
        trades = a[f"sold_source_{i}"]
        if trades > (count if items else 0):
            raise RuntimeError(f"Sold uncollected valuables from source {i}")
        for key,q in items.items():
            acquired[key] = acquired.get(key,0)+q*count
            sold[key] = sold.get(key,0)+q*trades
    gross = sum(prices[key]*count for key,count in sold.items())
    batches = sum(a[f"sold_source_{i}"] for i in range(len(sources)))
    credited = a["sale_gold"]
    if (gross!=a["gear_sale"] or sum(sold.values())!=a["sale_count"]
            or not 0<=gross-credited<=a["gold_overflow"]
            or not a["sale_events"]<=batches<=a["sale_count"]
            or bool(batches)!=bool(a["sale_events"])
            or (batches and not a["merchant_visits"])):
        raise RuntimeError("Inconsistent merchant sales or gold cap")
    return dict(transactions=a["sale_events"]/n, sold=a["sale_count"]/n, gold=credited/n,
                overflow=(gross-credited)/n, acquired_by_key={k:v/n for k,v in acquired.items()},
                sold_by_key={k:v/n for k,v in sold.items()},
                unsold_by_key={k:(acquired[k]-v)/n for k,v in sold.items()})


class Equipment:
    def __init__(self, spec, start, *, require_skills=True, gifts=()):
        if spec is None:
            spec = DEFAULT
        if not isinstance(spec,dict) or set(spec)-{"chests","initial_items","cities","ruins"}:
            raise ValueError("Expected chests, initial_items, cities or ruins")
        def contents(group, number):
            raw = spec.get(group,[])
            if not isinstance(raw,list) or len(raw)>number:
                raise ValueError(f"{group} allows up to {number} loot lists")
            return raw+[{} for _ in range(number-len(raw))]
        sources = contents("chests",N_CHESTS)+contents("ruins",2)+contents("cities",2)+[spec.get("initial_items",{})]
        self._init_sources([*sources,*gifts], start, require_skills)
        self.layout = dict(chests=self.sources[:RUIN_START],ruins=self.sources[RUIN_START:CITY_START],
                           cities=self.sources[CITY_START:START],initial_items=self.sources[START])

    @classmethod
    def from_sources(cls, sources, start):
        """Maps with explicit source indices need no padded empty treasure rows."""
        instance = cls.__new__(cls)
        instance._init_sources(sources, start, True)
        instance.layout = None
        return instance

    def _init_sources(self, sources, start, require_skills):
        self.sources = []
        for i,raw in enumerate(sources):
            if isinstance(raw,dict) and set(raw)=={"items"}:
                raw=raw["items"]
            if not isinstance(raw,dict) or set(raw)-ITEMS.keys() or any(
                    type(v) is not int or not 0<=v<=1000 for v in raw.values()):
                raise ValueError(f"Invalid equipment at source {i}. Use item counts without scrolls or staves.")
            self.sources.append({k:n for k,n in raw.items() if n})
        if sum(sum(s.values()) for s in self.sources)>1000:
            raise ValueError("Equipment capacity is 1000 per scenario")
        self.keys = list(dict.fromkeys(k for s in self.sources for k in s))
        self.rows = [{}]+[ITEMS[k] for k in self.keys]
        self.tools = []
        self.tokens = []
        self.offsets = [0]
        self.require_skills = require_skills
        for items in self.sources:
            for k,n in items.items():
                index=self.keys.index(k)+1
                for _ in range(n):
                    if k in db.MAGIC_BY_KEY:
                        self.tools.append(db.MAGIC_BY_KEY[k])
                        self.tokens.append(-len(self.tools))
                    else:
                        self.tokens.append(index)
            self.offsets.append(len(self.tokens))
        if len(self.tools)>251:
            raise ValueError("At most 251 separate orbs and talismans fit the two byte-sized hand indices")
        # JAX ordering is stable even if the JSON or the acquisition order changes.
        # Each kind is an action. Multiple copies only change stock and charges.
        self.tool_keys = tuple(p["key"] for p in db.MAGIC_ITEMS if p["key"] in self.keys)
        self.counters = (COUNTERS
                         + tuple("worn_"+k for k in self.keys if ITEMS[k]["category"] < db.VALUABLE)
                         + tuple("reserved_"+k for k in self.tool_keys)
                         + tuple("used_"+k for k in self.tool_keys))
        self.banks = []
        self.start = self.end = start
        self.pages = []
        self.groups = []
        self.root = ()
        if self.tools:
            self._menus()
        self.banks = tuple(self.banks)

    def _bank(self, rows):
        first = self.end
        self.banks.append(first)
        self.end += (rows+63)//64*64
        return first

    def _menus(self):
        # Action 0 skips. Four healing potions and up to four concrete keys
        # fit the existing nine logits. Only larger scenarios need submenus.
        self.direct = len(self.tool_keys) <= 4
        self.root = ("skip", *db.POTION_EFFECTS, *(self.tool_keys if self.direct else FAMILIES))
        self.root_masks = 1 << (len(self.root)-1)
        # Empty and the four potions always have their own codes. Keep exact
        # keys up to seven, then use seven effect roles for the tactical view.
        self.hand_codes = 5+min(7,len(self.tool_keys))
        self.equip = self._bank(32*self.root_masks)
        # One of three nonempty hand masks and sixteen tactical contexts.
        self.use = self._bank(3*16*self.hand_codes**2)
        self.target = self._bank(512)
        if self.direct:
            return
        for category in FAMILIES:
            keys = [k for k in self.tool_keys if db.MAGIC_BY_KEY[k]["category"] == category]
            pages = [keys[j:j+PAGE_SIZE] for j in range(0,len(keys),PAGE_SIZE)]
            if len(pages)>8:
                raise ValueError(f"{category} exceeds the 64-key hand menu")
            group = self._bank(4 << len(pages)) if len(pages)>1 else 0
            self.groups.append(dict(category=category, row=group, count=len(pages), keys=keys))
            for page in pages:
                row = self._bank(4 << len(page)) if len(page)>1 else 0
                self.pages.append(dict(category=category, row=row, keys=page))

    def metadata(self, board):
        return dict(policy="price",layout=self.layout,positions_yx=board.CHESTS,slots=SLOTS,
                    require_skills=self.require_skills, unlock_skills=dict(zip(SLOTS,skills.SLOT_LORE)),
                    tool_skills=dict(orb="orb_lore", talisman="talisman_lore"),
                    items=self.rows[1:],combat_copies=[item["key"] for item in self.tools],
                    battle_selection="by_key",equip_actions=self.root,
                    equip_groups=self.groups,equip_pages=self.pages,
                    catalogue_counts=dict(artifacts=sum(p["category"]==db.ARTIFACT for p in ITEMS.values()),
                        banners=sum(p["category"]==db.BANNER for p in ITEMS.values()),
                        books=sum(p["category"]==db.BOOK for p in ITEMS.values()),
                        boots=sum(p["category"]==db.BOOTS for p in ITEMS.values()),
                        valuables=sum(p["category"]==db.VALUABLE for p in ITEMS.values()),
                        orbs=len(db.ORBS),talismans=len(db.TALISMANS)),
                    decision_banks=self.banks)

    def inputs(self,x,legal):
        if not self.tools:
            return
        equip,use,target=self.equip,self.use,self.target
        legal[equip:self.end]=1
        q=np.arange(32*self.root_masks)
        f=x[equip:use]
        f[:,0]=1
        width=len(self.root)-1
        f[:,1:1+width+5]=(q[:,None]>>np.arange(width+5))&1
        legal[equip:use]=1+2*(q&(self.root_masks-1))
        h=self.hand_codes
        q=np.arange(3*16*h*h)
        hands=1+q%3
        f=x[use:use+len(q)]
        f[:,0]=1
        f[:,1:3]=(hands[:,None]>>np.arange(2))&1
        f[q,3+(q//3)%h]=1
        f[q,3+h+(q//(3*h))%h]=1
        f[:,3+2*h:7+2*h]=((q//(3*h*h))[:,None]>>np.arange(4))&1
        legal[use:use+len(q)]=1+2*hands
        f=x[target:target+512]
        q=np.arange(512)
        f[:,0]=1
        f[:,1:7]=(q[:,None]>>np.arange(6))&1
        f[q,7+(q>>6)]=1
        legal[target:target+512]=np.maximum(q&63,1)
        # Submenus are only entered for a non-empty selection. Keep the two
        # context bits for a nearby capital and a party with fallen members.
        for menu in (*self.groups,*self.pages):
            first=menu["row"]
            if not first:
                continue
            width=menu.get("count",len(menu["keys"]))
            q=np.arange(4<<width)
            f=x[first:first+len(q)]
            f[:,0]=1
            f[:,1:width+3]=(q[:,None]>>np.arange(width+2))&1
            legal[first:first+len(q)]=np.maximum(q&((1<<width)-1),1)

    def tables(self,lut,board,element):
        tables=["#define HERO_EQUIPMENT 1"]
        def feature(flag,yes):
            if yes:
                tables.append("#define "+flag+" 1")
        kinds={p["kind"] for p in self.tools}
        for name,val in (("GEAR_PROCS","status"),("GEAR_DRAIN","drain"),("GEAR_REGEN","regeneration"),
                         ("GEAR_MOVEMENT","movement_percent"),("GEAR_BOOK_XP","experience"),
                         ("GEAR_DISCOUNT","discount"),
                         ("GEAR_WARDS","ward"),("GEAR_ESCAPE","instant_retreat")):
            feature(name,any(p.get(val) for p in self.rows))
        feature("GEAR_TRANSFORM", db.LYCANTHROPY in kinds or any(p.get("status")=="decay" for p in self.rows))
        for cat,prefix in ((db.ARTIFACT,"ART"),(db.BANNER,"FLAG")):
            for key in ("damage","armor","initiative","accuracy_percent"):
                feature(prefix+"_"+key.upper(),any(p.get("category")==cat and p.get(key) for p in self.rows))
        feature("BATTLE_TOOLS",self.tools)
        for k,name in enumerate(db.KIND_NAMES):
            feature("CAN_TOOL_"+name.upper(),k in kinds)
        ids={k:i+1 for i,k in enumerate(self.keys)}
        constants = dict(GEAR_CLAW=ids.get("bethrezens_claw",-1),
                         GEAR_RUIN=RUIN_START,GEAR_CITY=CITY_START,GEAR_START=START,
                         GEAR_REQUIRE_SKILLS=int(self.require_skills),N_TOOLS=len(self.tools))
        # ID zero is empty. Item lookup and strict price comparison preserve
        # arrival order, except the banner ordering defined in the catalogue.
        def field(name,fn,typ="int"):
            lut("gear_"+name,(fn(p) for p in self.rows),typ)
        lut("gear_offsets",self.offsets)
        lut("gear_skill",map(skills.bit,skills.SLOT_LORE))
        lut("gear_loot",self.tokens or [0])
        if self.tools:
            lut("tool_skill",(skills.bit(t["category"]+"_lore") for t in self.tools))
        field("score",lambda p:16*p.get("price",0)+p.get("priority",0) if p else -1)
        field("slot",lambda p:(0,2,3,4,5,6)[p.get("category",4)])
        field("armor",lambda p:p.get("armor",0))
        field("accuracy",lambda p:p.get("accuracy_percent",0))
        field("move",lambda p:p.get("movement_percent",0))
        field("flags",lambda p:sum((1<<bit) for bit,k in enumerate(
            ("experience","forest","water","orbs","talismans","instant_retreat","drain","regeneration"))
            if p.get(k)))
        field("discount",lambda p:p.get("discount",0))
        field("source",lambda p:element(SOURCES.get(p.get("source",0))))
        field("ward",lambda p:element(SOURCES.get(p.get("ward",0).bit_length())))
        field("status",lambda p:STATUS.get(p.get("status"),0))
        field("chance",lambda p:round(100*p.get("chance",0)))
        field("poison",lambda p:p.get("poison",0))
        field("count",lambda p:self.counters.index("worn_"+p["key"]) if p.get("category",9)<4 else 0)
        for name in ("damage","initiative"):
            field(name,lambda p, name=name: p.get(name,1.),"double")
        if self.tools:
            constants.update(TOOL_EQUIP=self.equip,TOOL_USE=self.use,TOOL_TARGET=self.target,
                             TOOL_MASKS=self.root_masks,HAND_CODES=self.hand_codes,
                             TOOL_RESERVED=self.counters.index("reserved_"+self.tool_keys[0]),
                             TOOL_USED=self.counters.index("used_"+self.tool_keys[0]))
            feature("TOOL_SUBMENUS",not self.direct)
            if not self.direct:
                constants.update(ORB_KEYS=len(self.groups[0]["keys"]),ORB_PAGES=self.groups[0]["count"])
                lut("tool_group_row",(g["row"] for g in self.groups))
                lut("tool_group_width",(g["count"] for g in self.groups))
                lut("tool_page_row",(p["row"] for p in self.pages))
                lut("tool_page_width",(len(p["keys"]) for p in self.pages))
            for i,k in enumerate(db.KIND_NAMES):
                constants["TOOL_"+k.upper()]=i
            def tool(name,fn):
                lut("tool_"+name,(fn(p) for p in self.tools))
            tool("key",lambda p:self.tool_keys.index(p["key"]))
            tool("hand",lambda p:5+self.tool_keys.index(p["key"]) if len(self.tool_keys)<=7
                 else 4+ROLE[p["kind"]])
            for name in ("kind","amount","uses","accuracy","percent","dot","share","enemy","party"):
                tool(name,lambda p, name=name: p.get(name,0))
            tool("class",lambda p:ROLE[p["kind"]])
            tool("mult",lambda p:round(100*p.get("multiplier",1)))
            tool("source",lambda p:element(SOURCES.get(p.get("source",0))))
            def template(p):
                name=p.get("summon") or p.get("form")
                return board.NUM[int(name[-4:])] if name else 0
            tool("unit",template)
        tables.append("enum GearRules {"+", ".join(f"{k}={v}" for k,v in constants.items())+"};")
        return "\n".join(tables)+"\n"

    def metrics(self,a,n):
        pickups=pickups_by_chest(a)
        sources=acquisitions(a,n,self)
        awarded=sum(count*sum(s.values()) for count,s in zip(sources,self.sources,strict=True))
        uses=sum(count*q*db.MAGIC_BY_KEY[k]["uses"] for count,s in zip(sources,self.sources,strict=True)
                 for k,q in s.items() if k in db.MAGIC_BY_KEY)
        worn={k:a["worn_"+k] for k in self.keys if ITEMS[k]["category"]<db.VALUABLE}
        slots={k:a["gear_"+k] for k in SLOTS}
        reserved={k:a["reserved_"+k] for k in self.tool_keys}
        used={k:a["used_"+k] for k in self.tool_keys}
        if (awarded!=a["gear_found"] or a["gear_failures"] or
                a["gear_charges"]+a["gear_orbs"]+a["gear_talisman"]!=uses or
                sum(slots.values())!=sum(worn.values()) or max(slots.values())>n or
                slots["artifact_2"]>slots["artifact_1"] or a["gear_equips"]>awarded or
                a["gear_replacements"]>a["gear_equips"] or a["gear_used_up"]>a["gear_reserved"] or
                sum(reserved.values())!=a["gear_reserved"] or a["gear_reserved"]>a["gear_equip_prompts"] or
                a["gear_equip_details"]>2*a["gear_equip_prompts"] or
                (not self.groups and a["gear_equip_details"]) or
                sum(used.values())!=a["gear_orbs"]+a["gear_talisman"] or
                sum(v for k,v in used.items() if db.MAGIC_BY_KEY[k]["category"]=="orb")!=a["gear_orbs"] or
                a["gear_orbs"]+a["gear_talisman"]>a["gear_actions"] or a["gear_full"]>n):
            raise RuntimeError(f"Inconsistent automatic equipment or consumable charges: {a}")
        for k,q in used.items():
            copies=sum(count*items.get(k,0) for count,items in zip(sources,self.sources,strict=True))
            if q>min(copies,reserved[k])*db.MAGIC_BY_KEY[k]["uses"]:
                raise RuntimeError(f"Used more {k} charges than available to the hero")
        for k,q in worn.items():
            owned=sum(count*items.get(k,0) for count,items in zip(sources,self.sources,strict=True))
            if q>owned:
                raise RuntimeError(f"Equipped more {k} copies than acquired")
        return dict(chests=sum(pickups)/n,found=awarded/n,auto_equips=a["gear_equips"]/n,
                    replacements=a["gear_replacements"]/n,full_at_finish=a["gear_full"]/n,
                    entered_equipped=a["gear_begin"]/n,bonus_movement=a["gear_boot_mp"]/n,
                    bonus_xp=a["gear_xp"]/n,orb_uses=a["gear_orbs"]/n,
                    talisman_uses=a["gear_talisman"]/n,item_decisions=a["gear_actions"]/n,
                    equip_prompts=a["gear_equip_prompts"]/n,equip_details=a["gear_equip_details"]/n,
                    reserved_by_key={k:q/n for k,q in reserved.items()},
                    used_by_key={k:q/n for k,q in used.items()},
                    damage=a["gear_damage"]/n,healed=a["gear_healing"]/n,procs=a["gear_proc"]/n,
                    obtained_by_chest=[q/n for q in pickups],
                    worn_at_finish={k:q/n for k,q in worn.items()},
                    slot_occupancy={k:q/n for k,q in slots.items()})
