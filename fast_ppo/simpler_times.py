"""Adapt the Default map data to the March scenario engine. No JAX runtime."""
import hashlib
import json
import numpy as np

import march_equipment as gear
import march_land as land
import march_roster as roster
from march_map import POTION_BY_KEY
import saga_carry
import saga_map
from saga_rules import ROOT


MAP_NAMES = {
    "default": "A Return to Simpler Times — города",
    "default-blue-dragon": "A Return to Simpler Times — Синий дракон",
    "default-capital": "A Return to Simpler Times — Мизраэль",
}
SOURCE = ROOT / "maps" / "default.json"
DRAGON = 30  # zero-based index of the original formation
DUKE = "KC0000"
EDWIN = "KC0100"
CAPITAL_WINS = 33
CAPITAL_REWARDS = dict(leadership=160, incubus=400, ready=120, approach=[60,100,150,200],
                       sight=50, personal_battle=300)
CAPITAL_COUNTERS = ("assault_ready", "approach_18", "approach_10", "approach_5", "approach_1",
                    "incubus_peak", "incubus_parties", "incubus_pairs", "leadership_parties",
                    "assault_personal", "assault_incubus", "assault_round2", "assault_round3",
                    "assault_early", "assault_first_wins", "assault_parties")


def contents(site):
    # As in the Legions importer, March has no staff or scroll inventory.
    return {k:n for k,n in {**site.get("items", {}), **site.get("potions", {})}.items()
            if k not in ("staff_of_holiness", "mind_ward_scroll")}


def unit_number(key):
    return int(roster._data[key]["game_id"][-4:])


def stack(ref, pos, formation, *, side=0, commander=None, name="", fort="", level=None):
    """Keep combat squares independent from the compact order of occupied lanes."""
    units = []
    for slot, key in enumerate(formation):
        if not key:
            continue
        num = unit_number(key)
        lead = slot == commander
        rank = level if lead and level else roster._data[key]["level"]
        units.append(dict(type=num, slot=slot, lead=lead, level=rank, mods=[]))
    hero = roster._data[formation[commander]] if commander is not None else None
    stats = hero["game_data"] if hero else {}
    return dict(id=ref, pos=pos, units=units, owner=side, target="", items={}, fort=fort,
                name=name or (hero or roster.source(units[0]["type"]))["name"],
                order=1 if hero else 2, move=hero["movement"] if hero else 0,
                sight=int(stats.get("SCOUT", 0)), leadership=int(stats.get("LEADERSHIP", 0)),
                flying=bool(hero and hero["game_id"].lower() in roster.FLYING_HERO_IDS), water=False)


def shops(data):
    for shop in data["merchants"]:
        goods = []
        for key, stock in contents(shop).items():
            product = POTION_BY_KEY[key] if key in POTION_BY_KEY else gear.ITEMS[key]
            goods.append([key, stock, product["price"]])
        yield dict(kind="merchant", name=shop["name"], pos=shop["position"], goods=goods)
    for shop in data["mercenaries"]:
        # March stores (unit, level, unique); prices come from the recruitment catalogue.
        goods = [[unit_number(v["unit"]), roster._data[v["unit"]]["level"], v["stock"]]
                 for v in shop["roster"]]
        yield dict(kind="mercs", name=shop["name"], pos=shop["position"], goods=goods)
    mage = data["spell_shop"]
    yield dict(kind="mage", name=mage["name"], pos=mage["position"],
               goods=[[v["spell"], v["stock"], v["price"]] for v in mage["spells"]])
    trainer = data["trainer"]
    yield dict(kind="trainer", name=trainer["name"], pos=trainer["position"], goods=[])


def scenario(data, mode):
    capital, = data["enemy_capitals"]
    home = dict(name="Столица Легионов", position=data["agent_position"],
                footprint=data["capital_footprint"], items={**data["initial_items"], **data["initial_potions"]})
    forts = []
    for i, site in enumerate([home, capital, *data["cities"]]):
        forts.append(dict(id=f"FT{i:04X}", name=site["name"], gate=site["position"],
                          pos=min(site["footprint"]), level=site.get("level", 5),
                          capital=i < 2, owner=(i+1 if i < 2 else 0), items=contents(site),
                          objective=mode == "default" and site.get("objective", False)))
    ruins = [dict(id=f"RU{i:04X}", pos=r["position"], gate=[z+2 for z in r["position"]],
                  name=r["name"], gold=r["gold"], items=contents(r)) for i, r in enumerate(data["ruins"])]
    stores = list(shops(data))
    mines = [dict(pos=m["position"], resource=land.RESOURCE_KINDS.index(m["kind"])) for m in data["mines"]]
    bags = [dict(pos=c["position"], items=loot) for c in data["chests"] if (loot := contents(c))]
    blocked = set(map(tuple, data["obstacles"]))
    blocked.update(tuple(m["pos"]) for m in mines)
    for site in ruins + stores:
        y, x = site["pos"]
        blocked.update((y+a, x+b) for a in range(3) for b in range(3))

    party = (["duke", None, "possessed", "cultist", None, "cultist"] if mode == "default-capital"
             else ["possessed", "duke", "possessed", None, "cultist", None])
    groups = [stack(DUKE, home["position"], party, side=1, commander=party.index("duke"), fort=forts[0]["id"]),
              stack(forts[0]["id"], home["position"], [None, roster.GAME[3003]], side=1)]
    gates = {tuple(f["gate"]): f["id"] for f in forts}
    vaults = {tuple(r["gate"]): r["id"] for r in ruins}
    source_ids = []
    for j, (pos, row) in enumerate(zip(data["opponent_positions"], data["enemy_rosters"], strict=True)):
        if j == DRAGON:
            if row != [None, "g000uu5023", None, None, None, None]:
                raise ValueError("Default formation 31 must be the green dragon")
            if mode == "default-blue-dragon":
                row = [None, "g000uu5021", None, None, None, None]
        role = data["city_defender_roles"].get(str(j))
        gate = gates[tuple(pos)] if role else ""
        ref = gate if role in ("capital", "garrison") else vaults.get(tuple(pos), f"KC{j+1:04X}")
        source_ids.append(ref)
        groups.append(stack(ref, pos, row, side=2 if role == "capital" else 0,
                            fort=gate if role == "guard" else ""))
    if source_ids[capital["guard"]] != forts[1]["id"] or len(set(source_ids)) != len(source_ids):
        raise ValueError("Invalid Simpler Times formation identities")
    # The Empire gets the actual field party from Default Capital, under
    # March free orders. It never replaces neutral armies or teleports.
    groups.append(stack(EDWIN, capital["position"], ["g000uu0019", "knight", "knight", None, "marksman", None],
                        side=2, commander=0, name="Эдвин", fort=forts[1]["id"], level=2))

    target = {"default": None, "default-blue-dragon": DRAGON, "default-capital": capital["guard"]}[mode]
    if target is None:
        goals = [f for f in forts if f["objective"]]
        goal = "Одновременный контроль двух городов — " + " и ".join(f["name"] for f in goals)
        tests = [(4, f["id"]) for f in goals]
        marker = goals[0]["gate"]
    else:
        goal = "Победить " + ("Синего дракона" if target == DRAGON else "Мизраэля")
        tests = [(5, source_ids[target])]
        marker = data["opponent_positions"][target]
    events = []
    # A kill by the Empire must never give the Agent a win on a later kill.
    for side in ([1, 2] if target == DRAGON else [1]):
        events.append(dict(id=f"EV{side:04X}", enabled=True, once=True, players=[side],
                           conditions=[dict(kind=k, obj=ref, loc="", item=None, period=0) for k, ref in tests],
                           effects=[dict(kind=0, obj="", loc="", player=1, value=int(side == 1),
                                         order=0, target="", spell=0)]))
    return dict(id=mode, mission=Board.MISSION, name=MAP_NAMES[mode], size=data["size"],
                max_steps=data["max_steps"], max_hero=99, max_build=data["max_building_level"], max_spell=4,
                terrain=data["terrain"], obstacles=sorted(blocked), mountains=[], land_blocked=data["land_blocked"],
                starting_land=data["starting_land"], foreign_land=data["foreign_land"],
                groups=groups, source_ids=source_ids, target=target, controllers=[DUKE],
                forts=forts, ruins=ruins, shops=stores, mines=mines, bags=bags,
                bank={"1": data["starting_gold"], "2": 400}, mana={"1": data["starting_mana"]["infernal"], "2": 200},
                locations={"LO0000": [*marker, 0]}, goal=goal, events=events)


class Board(saga_map.Board):
    # Standalone map, outside the ordered S100–S106 course and its carry saves.
    MISSION = 8
    MAP_NAMES = MAP_NAMES

    def __init__(self, mode="default", days=300):
        raw = SOURCE.read_bytes()
        self.MAP, self.DAYS = mode, days
        self.SOURCE_HASH = hashlib.sha256(raw).hexdigest()
        self.SCENARIO = scenario(json.loads(raw), mode)
        self.CARRY = saga_carry.read(None, self.MISSION)
        self._setup()
        self.PERSONAL_WINS = CAPITAL_WINS if mode=="default-capital" else 0
        if self.PERSONAL_WINS:
            self.COUNTERS += CAPITAL_COUNTERS

    def _goals(self):
        self.SOURCE_GROUPS = tuple(self.IDS.index(ref) for ref in self.SCENARIO["source_ids"])
        self.DRAGONS = self.SOURCE_GROUPS[DRAGON]
        self.MASTER = self.DRAGONS+1
        target = self.SCENARIO["target"]
        self.OBJECTIVE = -1 if target is None else self.SOURCE_GROUPS[target]
        self.FOCAL = None if target is None else self.IDS[self.OBJECTIVE]
        self.MARKER = 0
        self.CITY_GOALS = [j for j, f in enumerate(self.FORTS) if f["objective"]]

    def constants(self):
        mana = self.SCENARIO["mana"]
        out = dict(super().constants(), SG_START_MANA=mana["1"], SG_EMPIRE_MANA=mana["2"])
        if self.PERSONAL_WINS:
            pay = CAPITAL_REWARDS
            out.update(SG_PERSONAL_WINS=self.PERSONAL_WINS, SG_RANK_PAY=pay["leadership"],
                       SG_INCUBUS_PAY=pay["incubus"], SG_READY_PAY=pay["ready"],
                       SG_SIGHT_PAY=pay["sight"], SG_ASSAULT_PAY=pay["personal_battle"],
                       SG_INCUBUS_NUMBER=65)
            for d, reward in zip((18,10,5,1), pay["approach"], strict=True):
                out[f"SG_APPROACH_{d}"] = reward
        return out

    def scenario_config(self):
        settings=super().scenario_config()
        # SG_MISSION is an internal dispatch ID, not an eighth campaign mission.
        del settings["mission"]
        if self.PERSONAL_WINS:
            settings.update(personal_wins=self.PERSONAL_WINS, rewards=CAPITAL_REWARDS)
        return dict(settings, standalone=True)

    def tables(self, lut, book):
        # Two full eight-product masks. The small menus share the third
        # 256-row block, with a different context for every shop.
        large, small = 4352, 4864
        rows = []
        for lo,hi in self.MARKET:
            for first in range(lo,hi,8):
                count=min(8,hi-first)
                if count>5:
                    rows.extend([large]*count)
                    large+=256
                else:
                    rows.extend([small]*count)
                    small+=32
        if large>4864 or small>5120:
            raise ValueError("Simpler Times shop exceeds menu capacity")
        lut("sg_product_row", rows)
        return super().tables(lut, book)

    def inputs(self, x, legal, goal, landmark):
        super().inputs(x, legal, goal, landmark)
        legal[4864:5120] = 1+2*(np.arange(256)&31)

    def start_metadata(self):
        g = self.CONTROL[0]
        formation, health = [None]*6, [0]*6
        for k, slot in self.ENEMIES[g]:
            formation[slot], health[slot] = self.UNITS[k].key, self.UNITS[k].hp
        return dict(name=roster.source(70)["name"], slot=self.CHIEFS[g], at_yx=self.HOME,
                    formation=formation, health=health, garrison=roster.source(3003)["name"],
                    gold=self.SCENARIO["bank"]["1"], mana=dict(infernal=self.SCENARIO["mana"]["1"]),
                    skills=self.ACADEMY.skills.metadata())

    def target_metadata(self):
        meta = dict(description=self.SCENARIO["goal"], source_sha256=self.SOURCE_HASH)
        if self.PERSONAL_WINS:
            meta.update(personal_wins=self.PERSONAL_WINS, counter="duke_direct")
        if self.CITY_GOALS:
            return dict(meta, cities=[self.FORTS[i]["name"] for i in self.CITY_GOALS],
                        gates_yx=[self.FORTS[i]["gate"] for i in self.CITY_GOALS])
        unit = self.UNITS[self.ENEMIES[self.OBJECTIVE][0][0]]
        return dict(meta, unit=unit.key, name=unit.name, hp=unit.hp, armor=unit.armor,
                    full_heal_at_dawn=self.OBJECTIVE==self.DRAGONS,
                    terrain_armor=self.EMPIRE_ARMOR if self.OBJECTIVE==self.MIZRAEL else 0,
                    formation=self.SCENARIO["target"]+1, position_yx=self.PLACES[self.OBJECTIVE])

    def terrain_metadata(self):
        return dict(size=self.WIDTH, terrain={k:len(v) for k,v in self.SCENARIO["terrain"].items()},
                    formations=len(self.SOURCE_GROUPS), cities=len(self.CITIES), ruins=len(self.RUINS),
                    shops=len(self.SHOPS), chests=len(self.CHESTS), empire=EDWIN)

    def territory_metadata(self):
        return {k:self.SCENARIO[k] for k in ("starting_land","foreign_land","mines","forts")}

    def equipment_metadata(self, obj):
        return dict(require_skills=True, items=obj.keys, sources=obj.sources, chests=len(self.CHESTS))

    def potion_metadata(self):
        return dict(keys=self.POTIONS, initial=self.FORTS[self.CAPITAL_INDEX]["items"],
                    chests=self.CHESTS, stock={s["name"]:{k:n for k,n,_ in s["goods"] if k in self.POTIONS}
                                             for s in self.SHOPS if s["kind"]=="merchant"})

    def metrics(self, a, n, book):
        if a["event_EV0001"]!=a["wins"] or (self.CITY_GOALS and a["boss_kill"]):
            raise RuntimeError("Victory counters disagree with the Simpler Times objective")
        if self.PERSONAL_WINS:
            ready = a["assault_ready"]
            if not (a["assault_early"]==0 and a["wins"]<=ready<=n
                    and a["duke_direct"]>=ready*self.PERSONAL_WINS
                    and ready>=a["approach_18"]>=a["approach_10"]>=a["approach_5"]>=a["approach_1"]
                    and a["assault_parties"]<=ready
                    and a["assault_first_wins"]>=a["assault_parties"]*self.PERSONAL_WINS
                    and a["assault_incubus"]<=a["assault_personal"]<=a["boss_fights"]
                    and a["assault_round3"]<=a["assault_round2"]<=a["assault_personal"]
                    and a["incubus_pairs"]<=a["incubus_parties"]<=n
                    and a["incubus_parties"]+a["incubus_pairs"]<=a["incubus_peak"]<=5*a["incubus_parties"]):
                raise RuntimeError("Invalid Simpler Times assault or promotion counters")
        return dict(super().metrics(a,n,book), empire_dragon_kills=a.get("event_EV0002",0)/n,
                    empire_captures=a["ai_captures"]/n, empire_spells=a["ai_spells"]/n)
