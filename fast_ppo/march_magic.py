"""Compile the JAX faction books into March's masked policy rows and CUDA tables.

Only observations at a decision are enumerated. The set of learned spells and
the account balances are episode data, not axes of the policy cache.
"""
import json

import numpy as np

import march_roster as roster
from march_land import MANA_KINDS
from stoix.envs.number_grid_land import FACTION_MANA
from stoix.envs.number_grid_lords import LORDS

CATALOG = json.loads((roster.DATA / "spells.json").read_text(encoding="utf-8-sig"))
if tuple(CATALOG["mana_kinds"]) != tuple(MANA_KINDS):
    raise ValueError("Spell and March mana pools use different orders")
KINDS = ("damage", "debuff", "summon", "buff", "ward", "heal", "moves", "terrain", "health")
MODS = ("armor", "damage", "accuracy", "initiative")
# G000SS0053, GspellR for LR0007. GModifL type 7 is a map movement
# modifier. The ordinary combat stat multipliers must not apply it.
PARASEUS = dict(id="g000ss0053", name="Парасеус", original_name="Paraseus", level=3,
                research_mana=[450,0,450,0,0],
                cast=dict(kind="debuff",stat="movement",percent=-100,cast_mana=[150,0,150,0,0]))
COUNTERS = ("tower_built", "research_offers", "research_steps", "spells_learned",
            "cast_steps", "spell_casts", "spell_skips", "spell_damage", "spell_healed",
            "spell_movement", "spell_kills", "summon_wins", "summon_losses", "summon_retreats",
            "magic_master", "magic_elite", "magic_guardian", "magic_guardian_contacts",
            "magic_active", "magic_wins", "spells_blunted", "spell_second_casts", "vacant0", "vacant1",
            *("casts_"+s for s in KINDS),
            *("research_mana_"+s for s in MANA_KINDS),
            *("cast_mana_"+s for s in MANA_KINDS),
            *("credited_mana_"+s for s in MANA_KINDS))


def kind_of(cast):
    k = cast["kind"]
    if k == "buff" and cast["stat"] == "terrain":
        return "terrain"
    return {"summon_battle":"summon", "health_bonus":"health"}.get(k, k)


def mask(indices):
    return sum(1 << i for i in indices)


def all_bits(x, n):
    return ((x[:, None] >> np.arange(n)) & 1).astype(np.float32)


class Book:
    """Masks for one actor. A group can have eight spells plus a skip action."""
    def __init__(self, faction, lord, banned, start, terrain, *, shop_spells=(), compact=False,
                 level_cap=None, paraseus=False):
        self.faction, self.lord = faction, lord
        self.banned, self.terrain = tuple(sorted(set(banned))), terrain
        if lord not in LORDS or set(self.banned)-set(KINDS) or terrain not in ("flat","mixed"):
            raise ValueError("Unknown lord, terrain or disabled spell category")
        self.regeneration = LORDS[lord]["regeneration"]
        native = CATALOG["factions"][faction]
        if paraseus and faction=="legions":
            native = sorted([*native, PARASEUS], key=lambda v:v["level"])
        # S143 has seventeen foreign spells. A warrior cannot research native
        # level V, so all available casts fit in one unsigned word.
        self.root_contexts = 32 if compact else 128
        self.level_cap = min(LORDS[lord]["max_spell_level"], level_cap or 5)
        if compact or level_cap is not None:
            native = [r for r in native if r["level"] <= self.level_cap]
        known = {r["id"] for r in native}
        foreign = set(shop_spells)-known
        self.rows = native + [r for group in CATALOG["factions"].values() for r in group if r["id"] in foreign]
        if len(self.rows) != len(native)+len(foreign):
            raise ValueError("Unknown spell shop entry")
        if level_cap is not None and any(r["level"] > self.level_cap for r in self.rows):
            raise ValueError("Spell above the campaign level cap")
        self.tower = next(b for b in roster._BLUEPRINTS[faction]["buildings"] if b["name"] == "Башня магии")
        if self.tower["requires"] or self.tower["blocks"] or len(self.rows)>(32 if compact else 31):
            raise ValueError("Unsupported magic tower or book layout")
        self.casts = [s["cast"] for s in self.rows]
        self.kinds = list(map(kind_of, self.casts))
        by_kind = {k:[i for i,t in enumerate(self.kinds) if k==t] for k in KINDS}
        self.by_kind = by_kind
        self.levels = [[i for i,r in enumerate(native) if r["level"]==lv] for lv in range(1,6)]
        self.allowed = mask(i for i,row in enumerate(native)
                            if row["level"]<=self.level_cap and self.kinds[i] not in self.banned)
        self.trade = mask(i for i,row in enumerate(self.rows) if row["id"] in shop_spells)
        costs = np.asarray([s["research_mana"] for s in self.rows], np.int32)
        self.research = costs // LORDS[lord]["research_divisor"]
        self.price = np.asarray([c["cast_mana"] for c in self.casts], np.int32)
        self.primary = FACTION_MANA[faction]
        self.ceiling = int(max(self.price.max(), self.research.max()))
        # Split the nine Undead attacks and nine Clans buffs at level IV.
        self.groups = []
        for name, members in (("damage",by_kind["damage"]), ("debuff",by_kind["debuff"]),
                              ("summon",by_kind["summon"]), ("buff",by_kind["buff"]+by_kind["health"]),
                              ("ward",by_kind["ward"]), ("heal",by_kind["heal"]),
                              ("travel",by_kind["moves"]+by_kind["terrain"])):
            if len(members)>8:
                self.groups.extend((name,[i for i in members if (self.rows[i]["level"]>=4)==high])
                                   for high in (False,True))
            elif members:
                self.groups.append((name,members))
        if (len(self.groups)>8 or any(len(g)>8 for g in self.levels)
                or any(not 1<=len(g)<=8 for _,g in self.groups)
                or sorted(i for _,g in self.groups for i in g)!=list(range(len(self.rows)))):
            raise ValueError("Faction book does not fit the masked menus")
        self.banks = []
        self.end = start
        def add(size):
            first = self.end
            self.banks.append(first)
            self.end += ((size+63)//64)*64
            return first
        self.study = add(32*8)
        self.level_base = [add(16 << len(g)) for g in self.levels]
        self.root = add(self.root_contexts << len(self.groups))
        self.leaves = [add(64 << len(g)) for _,g in self.groups]
        if self.end*9 > 1<<20:
            raise ValueError("Magic rows exceed 20 bits per state/action pair")

    def metadata(self):
        return dict(lord=self.lord, disabled=self.banned, terrain=self.terrain,
                    tower_gold=self.tower["gold"], starting_tower=self.lord=="mage",
                    max_level=self.level_cap, daily_limit=1+(self.lord=="mage"),
                    learned_limit_per_day=1, names=[r["name"] for r in self.rows],
                    ids=[r["id"] for r in self.rows], available=self.allowed.bit_count(),
                    groups=[dict(name=k,indices=g) for k,g in self.groups],
                    cast_root=self.root, cast_leaves=self.leaves,
                    level_select=self.study, levels=self.level_base)

    def inputs(self, x, legal):
        legal[self.study:self.end] = 1  # valid padding even for unreachable masks

        def fill(first, width, nctx, skip, shift):
            n = nctx<<width
            index = np.arange(n)
            bits, context = index % (1<<width), index >> width
            out = x[first:first+n]
            out[:,0] = 1.
            out[:,1:1+width] = all_bits(bits,width)
            out[:,9:9+nctx.bit_length()-1] = all_bits(context,nctx.bit_length()-1)
            # Cross features make it possible to condition a spell on a
            # resistance/target feature without a larger cache.
            out[:,16:24] = out[:,1:9]*out[:,9:10]
            out[:,24:32] = out[:,1:9]*out[:,14:15]
            allow_pass = context>>3 if skip=="single" else int(skip)
            legal[first:first+n] = np.maximum(1,(bits<<shift)|allow_pass)
            return out,context

        fill(self.study,5,8,True,1)
        for group,first in zip(self.levels,self.level_base,strict=True):
            fill(first,len(group),16,"single",1)
        fill(self.root,len(self.groups),self.root_contexts,True,1)
        for (name,group),first in zip(self.groups,self.leaves,strict=True):
            f,ctx = fill(first,len(group),64,False,0)
            for slot,i in enumerate(group):
                # Spell-specific features are gated by actual availability.
                c = self.casts[i]
                f[:,16+slot] = f[:,1+slot] * self.price[i].sum() / 1000.
                if name=="damage":
                    # Current enemy HP bands, resistance bits and kill threshold.
                    element = self.elements(group).index(c["element"])
                    f[:,24+slot] = f[:,1+slot] * (((ctx>>element)&1)==0) * (c["amount"]/125.)
                elif name=="ward":
                    f[:,24+slot] = f[:,1+slot] * ((ctx>>slot)&1)

    def elements(self, group):
        return list(dict.fromkeys(self.casts[i]["element"] for i in group))

    def buffers(self,board,element):
        # Five lookups and a bitwise intersection check every price at once.
        balance = np.arange(self.ceiling+1)
        flags = 1 << np.arange(len(self.rows))
        def affordable(cost):
            return ((balance[None,:,None]>=cost.T[:,None,:]) @ flags).astype(np.uint32)
        # A fixed enemy formation only changes its set of living units.
        # Precompute the observations and immunities for its 64 possible
        # subsets. Current HP, actual costs and the final choice stay dynamic.
        info = np.zeros((len(board.ENEMIES),64),np.uint32)
        for g,army in enumerate(board.ENEMIES):
            units = [board.UNITS[k] for k,_ in army]
            for living in range(1,1<<len(units)):
                any_block,all_block,sources,traits = 0,255,0,0
                for j,u in enumerate(units):
                    if not living & (1<<j):
                        continue
                    meta = board._data[u.key]
                    block = 0
                    wards = getattr(board,"WARD_OVERRIDES",{}).get(army[j][0],meta.get("protections",()))
                    for values in (meta.get("immunities",()), wards):
                        for k in values:
                            block |= element(k)
                    any_block |= block
                    all_block &= block
                    sources |= element(meta.get("attack_type")) | element(meta.get("secondary_attack_type"))
                    traits |= ((u.armor>0) | (u.initiative>=50)<<1 | (u.damage>=60)<<2 |
                               (u.accuracy>=80)<<3 | (u.damage>=80)<<4)
                info[g,living] = any_block | (all_block<<8) | (sources<<16) | (traits<<24)
        return dict(learn_funds=affordable(self.research), cast_funds=affordable(self.price),
                    spell_target=info)

    def tables(self, lut, board, element):
        def row(name, values):
            lut(name,values)
        const = dict(STUDY_ROOT=self.study, CAST_ROOT=self.root, CAST_CONTEXTS=self.root_contexts,
                     CAST_LEAVES=self.leaves[0], SPELL_COUNT=len(self.rows),
                     CLASS_COUNT=len(self.groups), CAN_STUDY=self.allowed, MANA_STRIDE=self.ceiling+1,
                     TOWER_PRICE=self.tower["gold"], MAGE=int(self.lord=="mage"),
                     MAIN_POOL=self.primary, ENEMY_SITES=len(board.ENEMIES))
        for k,indices in self.by_kind.items():
            const["SPELL_"+k.upper()] = KINDS.index(k)
            const["BOOK_"+k.upper()] = mask(indices)
        const.update({"MOD_"+s.upper():i for i,s in enumerate(MODS)})
        for t in ("forest","water"):
            const[t.upper()+"_SPELLS"] = mask(i for i,c in enumerate(self.casts) if c.get("terrain")==t)
        row("study_group", map(mask,self.levels))
        row("study_size", map(len,self.levels))
        row("study_base", self.level_base)
        lut("cast_group", (mask(g) for k,g in self.groups), "unsigned int")
        row("cast_width", (len(g) for k,g in self.groups))
        row("cast_base", self.leaves)
        row("cast_index", (i for k,g in self.groups for i in g+[0]*(8-len(g))))
        row("class_kind", (KINDS.index("moves" if k=="travel" else k) for k,g in self.groups))
        row("learn_cost", self.research.ravel())
        row("cast_cost", self.price.ravel())
        row("spell_kind", (KINDS.index(k) for k in self.kinds))
        row("spell_element", (element(c.get("element")) for c in self.casts))
        attacks = self.by_kind["damage"]
        row("stopped_spells", (mask(i for i in attacks if sources&element(self.casts[i]["element"]))
                                for sources in range(256)))
        maximum = max((self.casts[i]["amount"] for i in attacks),default=0)
        const["SPELL_HP_LIMIT"] = maximum+1
        row("finishing_spells", (mask(i for i in attacks if self.casts[i]["amount"]>=hp)
                                   for hp in range(maximum+2)))
        row("spell_stat", (MODS.index(c["stat"]) if c.get("stat") in MODS else -1 for c in self.casts))
        row("spell_amount", (c.get("amount",c.get("percent",round(c.get("multiplier",0)*100)))
                             for c in self.casts))
        row("spell_summon", (board.ID[c["unit"]] if "unit" in c else 0 for c in self.casts))
        # Each damage type uses one bit in the conditional resistance context.
        types = [self.elements(g) if k=="damage" else [] for k,g in self.groups]
        if max(map(len,types))>5:
            raise ValueError("Too many attack types per damage category")
        row("class_elements", (element(t) for items in types for t in items+[None]*(5-len(items))))
        row("class_types", map(len,types))
        return "#define WORLD_MAGIC 1\n" + (
            "enum MagicRules {"+", ".join(f"{k}={v}" for k,v in const.items())+"};\n")

    def metrics(self, a, n):
        learned, casts = a["spells_learned"], a["spell_casts"]
        if not (a["tower_built"] <= n and learned<=self.allowed.bit_count()*n
                and learned<=a["research_offers"]<=a["research_steps"]<=2*a["research_offers"]
                and learned<=a["nights"]+n
                and casts==sum(a["casts_"+k] for k in KINDS)
                and casts+a["spell_skips"]==a["cast_steps"]
                and a["research_steps"]+a["cast_steps"]<=a["map"]
                and a["summon_wins"]+a["summon_losses"]+a["summon_retreats"]==a["casts_summon"]
                and a["spell_kills"]<=a["casts_damage"]
                and a["magic_wins"]<=min(a["magic_active"],a["wins"])
                and a["magic_active"]<=min(n,casts)
                and (self.lord=="mage" or not a["spell_second_casts"])
                and all(a["casts_"+k]==0 for k in self.banned)):
            counters={k:a[k] for k in (*COUNTERS,"wins","nights","map")}
            raise RuntimeError(f"Inconsistent magic decisions or results in {n} episodes: {counters}")
        for i,k in enumerate(MANA_KINDS):
            if a["credited_mana_"+k] != a["mana_"+k]+a["cast_mana_"+k]+a["research_mana_"+k]:
                raise RuntimeError(f"Unbalanced {k} mana")
            if (a["research_mana_"+k]!=sum(a[f"learned_{j}"]*int(price) for j,price in enumerate(self.research[:,i]))
                or a["cast_mana_"+k]!=sum(a[f"cast_{j}"]*int(price) for j,price in enumerate(self.price[:,i]))):
                raise RuntimeError(f"Wrong spell prices for {k}")
        if sum(a[f"cast_{j}"] for j in range(len(self.rows))) != casts or (
                sum(a[f"learned_{j}"] for j in range(len(self.rows)))!=learned):
            raise RuntimeError("Inconsistent faction book")
        for j in range(len(self.rows)):
            if (a[f"learned_{j}"] > n or (a[f"cast_{j}"] and not (a[f"learned_{j}"]+a.get(f"event_learned_{j}",0)))
                    or not (self.allowed & (1<<j)) and a[f"learned_{j}"]
                    or not ((self.allowed|self.trade) & (1<<j)) and a[f"cast_{j}"]):
                raise RuntimeError(f"Invalid research or cast of {self.rows[j]['id']}")
        return dict(tower_rate=1. if self.lord=="mage" else a["tower_built"]/n,
                    learned=learned/n, casts=casts/n, used_rate=a["magic_active"]/n,
                    research_decisions=a["research_steps"]/n, cast_decisions=a["cast_steps"]/n,
                    direct_kills=a["spell_kills"]/n, summon_wins=a["summon_wins"]/n,
                    damage=a["spell_damage"]/n, healing=a["spell_healed"]/n, moves=a["spell_movement"]/n,
                    kinds={k:a["casts_"+k]/n for k in KINDS},
                    spent={k:(a["research_mana_"+k]+a["cast_mana_"+k])/n for k in MANA_KINDS})
