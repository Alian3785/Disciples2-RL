"""Trade Train. A small standalone JAX layout with one player and six static targets."""
import hashlib
import json

import march_roster as roster
import saga_carry
import saga_map
from saga_rules import ROOT
import simpler_times as st

MAP = "trade_train"
SOURCE = ROOT / "maps" / (MAP + ".json")
COUNTERS = (tuple(f"army_{i}" for i in range(1,7)) + tuple(f"cleared_{i}" for i in range(1,7)) +
            tuple(f"mercenary_{i}" for i in range(1,9)) + tuple(f"goods_{i}" for i in range(1,13)) +
            tuple(f"direct_{i}" for i in range(1,7)) +
            ("level_bonus", "level_payouts", "mercenary_parties", "mercenary_pairs",
             "mercenary_trios", "shopping_parties", "training_parties"))


def shops(data):
    store, = data["merchants"]
    stock = {**store["potions"], **store["items"]}
    prices = store["prices"]
    if stock.keys() != prices.keys():
        raise ValueError("Trade Train needs a scenario price for every item")
    yield dict(kind="merchant", name=store["name"], pos=store["position"],
               goods=[[k, stock[k], price] for k, price in prices.items()])
    camp, = data["mercenaries"]
    if not all(q["stock"] == 1 for q in camp["roster"]):
        raise ValueError("Expected one of each elite mercenary")
    # March's recruitment tuple holds type, level and the single-hire flag.
    yield dict(kind="mercs", name=camp["name"], pos=camp["position"],
               goods=[[st.unit_number(q["unit"]), roster._data[q["unit"]]["level"], 1]
                      for q in camp["roster"]], hire_prices=[q["price"] for q in camp["roster"]])
    trainer, = data["trainers"]
    yield dict(kind="trainer", name=trainer["name"], pos=trainer["position"], goods=[])


def scenario(data):
    if (data["campaign_objective"] != "all_enemies" or data["faction"] != "legions"
            or any(data[k] for k in ("cities","enemy_capitals","mines","chests","ruins","scheduled_enemies"))
            or len(data["enemy_rosters"]) != 6):
        raise ValueError("Trade Train needs one capital and six stationary armies")
    home = data["agent_position"]
    fort = dict(id="FT0000", name="Столица Легионов", pos=min(data["capital_footprint"]),
                gate=home, owner=1, level=5, capital=True, span=3, items=st.contents(
                    dict(items=data["initial_items"], potions=data["initial_potions"])))
    hero = data["hero_roster"]
    groups = [st.stack(st.DUKE, home, hero, side=1, commander=hero.index("duke"), fort=fort["id"])]
    refs = []
    for i, (tile, row, levels) in enumerate(zip(data["opponent_positions"], data["enemy_rosters"],
                                                data["enemy_initial_levels"], strict=True), 1):
        ref = f"KC{i:04X}"
        g = st.stack(ref, tile, row)
        for u in g["units"]:
            u["level"] = levels[u["slot"]]
        groups.append(g)
        refs.append(ref)
    groups.append(st.stack(fort["id"], home, [None, roster.GAME[3003]], side=1))
    targets = [dict(kind=5, obj=ref, loc="", item=None, period=0) for ref in refs]
    win = dict(id="EV0001", enabled=True, once=True, players=[1], conditions=targets,
               effects=[dict(kind=0, obj="", loc="", player=1, value=1, order=0, target="", spell=0)])
    sites = list(shops(data))
    blocked = set(map(tuple, data["obstacles"]))
    for s in sites:
        y,x = s["pos"]
        blocked.update((y+a, x+b) for a in range(3) for b in range(3))
    return dict(id=MAP, mission=Board.MISSION, name=Board.MAP_NAMES[MAP], size=data["size"],
                max_steps=data["max_steps"], max_build=data["max_building_level"], max_hero=99, max_spell=4,
                terrain=data["terrain"], obstacles=sorted(blocked), mountains=[], land_blocked=data["land_blocked"],
                starting_land=data["starting_land"], foreign_land=[], groups=groups, source_ids=refs,
                controllers=[st.DUKE], forts=[fort], ruins=[], shops=sites, mines=[], bags=[],
                bank={"1":data["starting_gold"]}, mana={"1":data.get("starting_mana",{}).get("infernal",0)},
                locations={}, events=[win], goal="Победить все шесть отрядов",
                level_reward=data["army_victory_level_reward"])


class Board(st.Board):
    MAP_NAMES = {MAP:"Trade Train"}
    MISSION = 10
    PERSONAL_WINS = 0
    EMPIRE_ARMOR = 0

    def __init__(self, days=300):
        raw = SOURCE.read_bytes()
        self.SOURCE_HASH = hashlib.sha256(raw).hexdigest()
        self.MAP, self.DAYS = MAP, days
        self.SCENARIO = scenario(json.loads(raw))
        self.CARRY = saga_carry.read(None, self.MISSION)
        self._setup()
        if self.SOURCE_GROUPS != tuple(range(1,7)) or self.MARKET != [(0,12),(12,20),(20,20)]:
            raise ValueError("Trade Train formation or market layout changed")
        self.COUNTERS += COUNTERS

    def _goals(self):
        self.SOURCE_GROUPS = tuple(self.IDS.index(ref) for ref in self.SCENARIO["source_ids"])
        self.OBJECTIVE, self.FOCAL, self.MARKER = -1, None, 0
        self.CITY_GOALS = []

    def constants(self):
        return dict(saga_map.Board.constants(self), SG_START_MANA=self.SCENARIO["mana"]["1"],
                    SG_EMPIRE_MANA=0, TRADE_LEVEL_REWARD=int(self.SCENARIO["level_reward"]))

    def target_metadata(self):
        return dict(description=self.SCENARIO["goal"], source_sha256=self.SOURCE_HASH,
                    armies=[self.PLACES[g] for g in self.SOURCE_GROUPS],
                    army_victory_level_reward=self.SCENARIO["level_reward"])

    def terrain_metadata(self):
        return dict(super().terrain_metadata(), empire=None)

    def metrics(self, a, n, book):
        army = [a[f"army_{i}"] for i in range(1,7)]
        reached = [a[f"cleared_{i}"] for i in range(1,7)]
        direct = [a[f"direct_{i}"] for i in range(1,7)]
        mercs = [a[f"mercenary_{i}"] for i in range(1,9)]
        goods = [a[f"goods_{i}"] for i in range(1,13)]
        if (not n >= reached[0] >= reached[1] >= reached[2] >= reached[3] >= reached[4] >= reached[5]
                or not reached[-1] == a["wins"] == a["event_EV0001"]
                or not sum(army) == sum(reached) == a["defeated"]
                or not a["level_payouts"] == a["duke_direct"] == sum(direct)
                or any(d>k for d,k in zip(direct,reached,strict=True))
                or sum(mercs)+sum(goods) != a["purchases"] or max(mercs)>n
                or any(count>n*offer[1] for count,offer in zip(goods,self.PRICES[:12],strict=True))
                or a["ai_turns"] or a["ai_battles"] or a["party_changes"]):
            raise RuntimeError("Trade Train army, victory or inventory counters disagree")
        return dict(saga_map.Board.metrics(a,n,book), armies=[k/n for k in army],
                    cleared=[k/n for k in reached], mercenaries=sum(mercs)/n, goods=sum(goods)/n,
                    personal=[k/n for k in direct], trainer_visits=a["trainer_visits"]/n,
                    mercenary_rate=a["mercenary_parties"]/n, shopping_rate=a["shopping_parties"]/n,
                    training_rate=a["training_parties"]/n, level_bonus=a["level_bonus"]/n)
