"""S117. The JAX board and player start, with the original field armies and orders."""
import hashlib
import json
from pathlib import Path

import march_land as land
import march_roster as roster
from march_skills import bit, keys
import saga_map
from saga_rules import ROOT
import simpler_times

MAP = "the_charmed_child"
SOURCE = ROOT / "maps" / (MAP + ".json")
SUPPLEMENT = Path(__file__).with_name("maps") / (MAP + ".s117.json")
ROYAL_GUARD = "KC0001"
TOWNS = ("FT0004", "FT0005", "FT0006")


def contents(site):
    return {k: n for k, n in {**site.get("items", {}), **site.get("potions", {})}.items()
            if not k.startswith("staff_of_") and not k.endswith("_scroll")}


def scenario(data, extra):
    if data["scenario_id"] != extra["scenario"] or data["faction"] != Board.FACTION:
        raise ValueError("S117 map and scenario do not match")
    home = dict(name="Альба", position=data["agent_position"], footprint=data["capital_footprint"],
                items=data["initial_items"], potions=data["initial_potions"])
    capital, = data["enemy_capitals"]
    forts = []
    for i, site in enumerate((home, capital, *data["cities"])):
        ref = f"FT{1-i if i < 2 else i:04X}"
        loot = contents(site)
        if ref == "FT0003":  # Akar's gift is also in the JAX vault. Grant it only via EV0008.
            del loot["orc_orb"]
        forts.append(dict(id=ref, name=site["name"], gate=site["position"], pos=min(site["footprint"]),
                          level=site.get("level", 5), capital=i < 2, items=loot,
                          owner=i+1 if i < 2 else 0 if site["neutral"] else 2,
                          objective=site.get("objective", False)))
    targets = [f for f in forts if f["objective"]]
    if tuple(t["id"] for t in targets) != TOWNS:
        raise ValueError(targets)
    ruins = [dict(id=r["name"][4:], pos=r["position"], gate=r["entrance"], name=r["name"],
                  gold=r["gold"], items=contents(r)) for r in data["ruins"]]
    stores = [dict(kind="merchant", name=s["name"], pos=s["position"],
                   goods=[[k, n, s["prices"][k]] for k, n in contents(s).items()]) for s in data["merchants"]]
    stores.extend(dict(kind="trainer", name=s["name"], pos=s["position"], goods=[]) for s in data["trainers"])
    mines = [dict(pos=m["position"], resource=land.RESOURCE_KINDS.index(m["kind"])) for m in data["mines"]]
    bags = [dict(pos=c["position"], items=loot) for c in data["chests"] if (loot := contents(c))]
    blocked = set(map(tuple, data["obstacles"]))
    blocked.update(tuple(m["pos"]) for m in mines)
    for site in ruins + stores:
        y, x = site["pos"]
        blocked.update((y+a, x+b) for a in range(3) for b in range(3))

    party = data["hero_roster"]
    hero = simpler_times.stack(ROYAL_GUARD, home["position"], party, side=1, commander=party.index(Board.HERO),
                               fort=forts[0]["id"])
    for u in hero["units"]:
        u["level"] = data["hero_initial_levels"][u["slot"]]
    groups = [hero, simpler_times.stack("FT0001", home["position"], [None, roster.GAME[Board.GUARD]], side=1)]
    refs = []
    for pos, g, row in zip(data["opponent_positions"], extra["groups"], data["enemy_rosters"], strict=True):
        if sorted(u["slot"] for u in g["units"]) != [j for j, k in enumerate(row) if k]:
            raise ValueError(f"{g['id']} formation disagrees with JAX")
        lead = next((u for u in g["units"] if u["lead"]), g["units"][0])
        groups.append(dict(g, pos=pos, items={}, name=roster.source(lead["type"])["name"]))
        refs.append(g["id"])
    if refs[capital["guard"]] != "FT0000" or len(set(refs)) != 71:
        raise ValueError("Invalid S117 formation identities")
    goal = "Одновременный контроль трёх городов — " + ", ".join(t["name"] for t in targets)
    return dict(id=MAP, mission=Board.MISSION, name=Board.MAP_NAMES[MAP], size=data["size"],
                max_steps=data["max_steps"], terrain=data["terrain"], obstacles=sorted(blocked), mountains=[],
                land_blocked=data["land_blocked"], starting_land=data["starting_land"], foreign_land=data["foreign_land"],
                groups=groups, source_ids=refs, controllers=[ROYAL_GUARD], forts=forts, ruins=ruins, shops=stores,
                mines=mines, bags=bags, bank={"1": data["starting_gold"], "2": extra["empire_gold"]},
                mana={"1": data["starting_mana"]["runes"], "2": 0}, goal=goal,
                **{k: extra[k] for k in ("locations", "events", "max_build", "max_hero", "max_spell", "max_city")})


class Board(simpler_times.Board):
    MISSION = 9
    MAP_NAMES = {MAP: "Проклятое дитя"}
    FACTION, HERO, GUARD, PLANTER = "mountain_clans", "g000uu0044", 3002, 47
    PERSONAL_WINS = 0

    def __init__(self, days=300):
        raw, script = SOURCE.read_bytes(), SUPPLEMENT.read_bytes()
        self.MAP, self.DAYS = MAP, days
        self.SOURCE_HASH = hashlib.sha256(raw + script).hexdigest()
        data = json.loads(raw)
        self.SCENARIO = scenario(data, json.loads(script))
        level = data["hero_initial_levels"][data["hero_roster"].index(self.HERO)]
        self.CARRY = dict(level=level, xp=0, skill_mask=bit("artifact_knowledge") | bit("pathfinding"), items=[])
        self._setup()
        self.COUNTERS += ("held_one", "held_two", "kalen", "frelan", "hasser", "guard_max_level")

    def _goals(self):
        self.SOURCE_GROUPS = tuple(self.IDS.index(ref) for ref in self.SCENARIO["source_ids"])
        self.OBJECTIVE, self.FOCAL, self.MARKER = -1, None, 0
        self.CITY_GOALS = [self.FORT_KEYS.index(k) for k in TOWNS]

    def start_metadata(self):
        g, = self.CONTROL
        formation, health = [None]*6, [0]*6
        for k, slot in self.ENEMIES[g]:
            formation[slot], health[slot] = self.UNITS[k].key, self.UNITS[k].hp
        return dict(name=roster.source(44)["name"], slot=self.CHIEFS[g], at_yx=self.HOME,
                    formation=formation, health=health, garrison=roster.source(self.GUARD)["name"],
                    gold=self.SCENARIO["bank"]["1"], mana=dict(runes=self.SCENARIO["mana"]["1"]),
                    level=self.CARRY["level"], skills=keys(self.SKILLS[0]),
                    max_level=self.MAX_HERO, max_build=self.MAX_BUILD, max_spell=self.MAX_SPELL)

    def terrain_metadata(self):
        result = super().terrain_metadata()
        result["empire"] = [v["id"] for v in self.GROUPS[:self.FIELDS] if v["owner"] == 2]
        return result

    def metrics(self, a, n, book):
        if (a["event_EV0002"] != a["wins"] or a["party_changes"] or a["wave_stacks"]
                or not n >= a["held_one"] >= a["held_two"] >= a["wins"]
                or a["held_one"] + a["held_two"] + a["wins"] != a["quest_city_peak"]
                or not 2*n <= a["hero_levels"] <= self.MAX_HERO*n):
            raise RuntimeError("S117 victory, party or level invariant failed")
        return dict(saga_map.Board.metrics(a, n, book), guard_level=a["hero_levels"]/n,
                    guard_victories=a["duke_direct"]/n, empire_captures=a["ai_captures"]/n,
                    empire_spells=a["ai_spells"]/n, held_one=a["held_one"]/n, held_two=a["held_two"]/n)
