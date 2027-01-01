"""Compile declarative March scenarios. All state and dispatch run inside each episode.

JSON is data, never C++: emitted expressions are selected here, and all operands
are checked integers or indices. A map with no events has no dispatch in its kernel.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

import numpy as np

import march_equipment as gear
import march_magic as magic

DEFAULT = Path(__file__).with_name("maps") / "mizrael.events.json"
ORDERS = (
    "stand",
    "guard",
    "attack",
    "move",
    "defend",
    "normal",
    "roam",
    "berserk",
    "defend_stack",
    "secure_city",
)
SPELLS = {s["id"]: s["cast"] for book in magic.CATALOG["factions"].values() for s in book}


def summon_unit(spell):
    cast = lookup(SPELLS, key(spell.lower()) if isinstance(spell, str) else spell)
    if magic.kind_of(cast) != "summon":
        raise ValueError(f"{spell} is not a summoning spell")
    return int(cast["unit"][-4:])


CONDITIONS = (
    "day",
    "frequency",
    "enter_zone",
    "in_zone",
    "enter_city",
    "own_city",
    "kill_stack",
    "stack_exists",
    "stack_in_zone",
    "stack_in_city",
    "own_item",
    "item_in_zone",
    "loot_ruin",
    "land_percent",
    "visit_site",
    "variable",
    "diplomacy",
    "alliance",
    "event_fired",
    "wins",
    "resource",
    "level",
)
EFFECTS = (
    "remove_mountain",
    "remove_landmark",
    "change_terrain",
    "create_stack",
    "remove_stack",
    "move_stack",
    "move_beside",
    "change_order",
    "change_owner",
    "battle",
    "enable_event",
    "cast_spell",
    "cast_spell_map",
    "give_spell",
    "give_item",
    "destroy_item",
    "give_resource",
    "modify_variable",
    "diplomacy",
    "ally",
    "unfog",
    "change_objective",
    "win",
    "lose",
)
COUNTERS = (
    "event_count",
    "event_spawns",
    "event_removed",
    "event_moves",
    "event_forced",
    "event_defeated",
    "event_rekills",
    "event_mountains",
    "event_potions",
    "event_lost_items",
    "event_gold",
    "event_mana",
    "event_damage",
    "event_healing",
    "event_spell_kills",
    "event_wins",
    "event_losses",
    "event_blocked",
    "event_objective",
    "event_revealed",
)


def read(path):
    if path is None:
        return None
    if str(path) == "off":
        return {}

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate key {key!r} in {path}")
            obj[key] = value
        return obj

    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def option(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--events", help="Scenario JSON. Default uses the map's own events.")
    source.add_argument(
        "--no-events",
        action="store_const",
        const="off",
        dest="events",
        help="Play the original static map without scenario events.",
    )


def integer(value, low=0, high=65535):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Expected an integer in {low}..{high}, got {value!r}")
    return value


def boolean(value):
    if not isinstance(value, bool):
        raise ValueError(f"Expected true or false, got {value!r}")
    return value


def key(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", value):
        raise ValueError(f"Invalid event reference {value!r}")
    return value


def obj(value, required="", optional=""):
    if not isinstance(value, dict):
        raise ValueError(f"Object expected, got {value!r}")
    missing = set(required.split()) - value.keys()
    extra = value.keys() - set((required + " " + optional).split())
    if missing or extra:
        raise ValueError(f"Missing {sorted(missing)}, unknown {sorted(extra)} in {value}")
    return value


def sequence(value, low=1, high=32):
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise ValueError(f"Expected a list of {low}..{high} entries")
    return value


def point(value, b):
    y, x = sequence(value, 2, 2)
    return integer(y, 0, b.HEIGHT - 1), integer(x, 0, b.WIDTH - 1)


def names(spec, limit):
    if not isinstance(spec, dict) or len(spec) > limit:
        raise ValueError(f"Expected up to {limit} named entries")
    return {key(name): n for n, name in enumerate(spec)}


def lookup(table, name):
    if not isinstance(name, str) or name not in table:
        raise ValueError(f"Unknown reference {name!r}, expected one of {tuple(table)}")
    return table[name]


def index(values, value):
    if value not in values:
        raise ValueError(f"Unknown {value!r}, expected one of {tuple(values)}")
    return values.index(value)


def scenario(objective, spec, board):
    if spec is None:
        spec = read(DEFAULT) if objective == "mizrael" else {}
    if spec == {}:
        return None
    return Scenario(spec, board, objective)


class Scenario:
    """Immutable for a configured mission. Mutable episode fields are declared in CUDA."""

    def __init__(self, spec, b, objective):
        spec = copy.deepcopy(spec)
        obj(spec, "version events", "zones stacks variables items relations hidden objectives")
        integer(spec["version"], 1, 1)
        self.spec = spec
        self.board = b
        self.objective = objective
        self.digest = hashlib.sha256(json.dumps(spec, ensure_ascii=False).encode()).hexdigest()
        self.variables = names(spec.get("variables", {}), 16)
        self.initial = [integer(v, -1000000, 1000000) for v in spec.get("variables", {}).values()]
        self.items = names(spec.get("items", {}), 16)
        if self.items.keys() & (set(b.POTIONS) | gear.ITEMS.keys()):
            raise ValueError("Quest item names must be distinct from ordinary items")
        self.inventory = [integer(v, 0, 65535) for v in spec.get("items", {}).values()]
        self.objectives = names(spec.get("objectives", {}), 32)
        if not all(isinstance(s, str) and s.strip() for s in spec.get("objectives", {}).values()):
            raise ValueError("Objective labels must be nonempty strings")
        self.zone_ids = names(spec.get("zones", {}), 31)
        self.zones = {}
        self.zone_mask = np.zeros(b.N, np.uint32)
        for name, z in spec.get("zones", {}).items():
            if isinstance(z, dict) and "tiles" in z:
                cells = {point(p, b) for p in sequence(obj(z, "tiles")["tiles"], 1, b.N)}
            else:
                obj(z, "center", "radius")
                y, x = point(z["center"], b)
                r = integer(z.get("radius", 0), 0, b.WIDTH)
                cells = {
                    (i, j)
                    for i in range(b.HEIGHT)
                    for j in range(b.WIDTH)
                    if (i - y) ** 2 + (j - x) ** 2 <= r * r
                }
            self.zones[name] = frozenset(cells)
            self.zone_mask[[b.cell(p) for p in cells]] |= 1 << self.zone_ids[name]
        self.hidden = sum(1 << lookup(self.zone_ids, n) for n in set(sequence(spec.get("hidden", []), 0, 31)))
        self.events = sequence(spec["events"], 1, 31)
        self.ids = {}
        self.enabled = 0
        self.stack_ids = {f"patrol_{j}": j for j in range(len(b.PATROLS))}
        self.stacks = []
        self.relations = {"player": 100, "enemy": -100}
        names(spec.get("relations", {}), 14)
        for name, v in spec.get("relations", {}).items():
            if name in self.relations:
                raise ValueError(f"Reserved owner {name}")
            self.relations[name] = integer(v, -100, 100)
        self.mobile = []
        self.orders = False
        self.roaming = False
        self.patches = []
        self.changes_costs = False
        self.gifts = []
        self.gift_ids = {}
        self.flags = set()
        self.uses = set()
        self.automatic = []
        self.given_spells = set()
        self.potions = []
        self.base = len(b.PATROLS)
        names(spec.get("stacks", {}), 14)
        for name, s in spec.get("stacks", {}).items():
            key(name)
            if name in self.stack_ids or name == "hero":
                raise ValueError(f"Reserved stack name {name}")
            obj(s, "at", "units summon order owner fallback active")
            if ("units" in s) == ("summon" in s):
                raise ValueError(f"Supply either units or summon for {name}")
            if "summon" in s:
                units = (summon_unit(s["summon"]),)
                if units[0] not in b.NUM:
                    raise ValueError(f"Unknown summoned unit for {name}")
            else:
                units = tuple(integer(n, 1, 9999) for n in sequence(s["units"], 1, 6))
                if not set(units) <= b.KINDS:
                    raise ValueError(f"{name}: choose ordinary field units from the March catalogue")
            b.squad(units)
            cells = [point(s["at"], b), *(point(p, b) for p in sequence(s.get("fallback", []), 0, 8))]
            if len(set(cells)) != len(cells):
                raise ValueError(f"{name}: duplicate spawn positions")
            owner = self.side(s.get("owner", "enemy"))
            order = index(ORDERS, s.get("order", "stand"))
            if ORDERS[order] in ("move", "defend", "defend_stack", "secure_city"):
                raise ValueError("Use change_order for an order that requires a destination")
            self.orders |= order != 0
            active = boolean(s.get("active", False))
            self.stack_ids[name] = self.base + len(self.stacks)
            self.mobile.append(self.stack_ids[name])
            self.stacks.append(
                dict(
                    name=name,
                    at=cells[0],
                    units=units,
                    positions=cells,
                    owner=owner,
                    order=order,
                    active=active,
                )
            )
        dragon = self.base + len(self.stacks)
        special = [
            *(f"dragon_{i}" for i in range(5)),
            "master",
            "elite",
            "guard_0",
            "guard_1",
            "ruin_0",
            "ruin_1",
            "boss",
            "garrison_0",
            "garrison_1",
        ]
        for i, name in enumerate(special):
            if name in self.stack_ids:
                raise ValueError(f"Reserved stack name {name}")
            self.stack_ids[name] = dragon + i
        for i, e in enumerate(self.events):
            obj(e, "id conditions effects", "name enabled repeat chance factions thief")
            name = key(e["id"])
            if name in self.ids:
                raise ValueError(f"Duplicate event {name!r}")
            if not isinstance(e.get("name", name), str):
                raise ValueError("The name must be a string")
            self.ids[name] = i
            self.enabled |= int(boolean(e.get("enabled", True))) << i
            integer(e.get("chance", 100), 0, 100)
            boolean(e.get("repeat", False))
            boolean(e.get("thief", False))
            if "factions" in e and not all(key(f) in b.FACTIONS for f in sequence(e["factions"])):
                raise ValueError(f"Unknown faction in {name}")
            conditions = sequence(e["conditions"])
            effects = sequence(e["effects"])
            for c in conditions:
                if not isinstance(c, dict) or c.get("kind") not in CONDITIONS:
                    raise ValueError(f"{name}: unknown condition {c}")
            for j, a in enumerate(effects):
                if not isinstance(a, dict) or a.get("kind") not in EFFECTS:
                    raise ValueError(f"{name}: unknown effect {a}")
                kind = a["kind"]
                self.uses.add(kind)
                if kind in ("remove_mountain", "remove_landmark", "change_terrain"):
                    self.patch(e, a)
                if kind in (
                    "move_stack",
                    "move_beside",
                    "change_order",
                    "change_owner",
                    "remove_stack",
                    "create_stack",
                    "battle",
                ):
                    if a.get("stack") == "hero" and kind == "move_stack":
                        continue
                    g = lookup(self.stack_ids, a.get("stack"))
                    if g >= dragon:
                        raise ValueError(f"{kind} requires a field patrol or a scenario stack")
                    if g not in self.mobile:
                        self.mobile.append(g)
                    self.orders |= kind == "change_order"
                    self.roaming |= kind in ("move_beside", "move_stack")
                if kind == "give_item" and a.get("item") in gear.ITEMS:
                    if e.get("repeat"):
                        raise ValueError("Equipment gifts must be one-shot")
                    self.gift_ids[i, j] = len(self.gifts)
                    self.gifts.append({a["item"]: integer(a.get("count", 1), 1, 15)})
        if len(self.mobile) > 31 or len(self.relations) > 16:
            raise ValueError("At most 31 mobile armies and 16 owners")
        if len(self.gifts) > 2:
            raise ValueError("At most two additional equipment sources fit the March inventory")
        if len(self.patches) > 3:
            raise ValueError("At most three independent terrain changes (8 navigation variants)")
        self.schedule = (
            tuple(self.automatic)
            if (len(self.automatic) == len(self.patches) and "enable_event" not in self.uses)
            else ()
        )
        self.validate_positions()

    def side(self, name):
        name = key(name)
        self.relations.setdefault(name, -100)
        return list(self.relations).index(name)

    def zone(self, name):
        return 1 << lookup(self.zone_ids, name)

    def patch(self, e, a):
        b = self.board
        change = a["kind"] == "change_terrain"
        obj(a, "kind zone terrain" if change else "kind zone")
        cells = lookup(self.zones, a["zone"])
        if change:
            self.changes_costs = True
            terrain = index(b.terrain.KINDS, a["terrain"])
            fixed = (
                b._ORIGINAL_WALLS
                | set(b._ORIGINAL_PLACES)
                | set(b.CHESTS)
                | b.RESERVED
                | {b.HOME, b.BEAST_SITE}
                | b.CAPITAL
                | b._IMPERIAL_AREA
            )
            if cells & fixed:
                raise ValueError(f"{a['zone']}: change ground only on open, unoccupied map cells")
        else:
            cells = cells & b.CLIFFS
            terrain = -1
            if not cells:
                raise ValueError(f"No removable mountain or obstacle in {a['zone']}")
        entry = (cells, terrain)
        if entry in self.patches:
            # One terrain mask may be requested by different triggers.
            self.automatic = [
                (day, flag) for day, flag in self.automatic if flag != 1 << self.patches.index(entry)
            ]
            return
        if any(cells & other for other, _ in self.patches):
            raise ValueError("Overlapping independent terrain changes")
        if (
            not change
            and len(e["conditions"]) == 1
            and e["conditions"][0].get("kind") == "day"
            and e.get("enabled", True)
            and e.get("chance", 100) == 100
            and "factions" not in e
            and len(e["effects"]) == 1
        ):
            self.automatic.append((integer(e["conditions"][0].get("day"), 1, 4095), 1 << len(self.patches)))
        self.patches.append(entry)

    def opened(self, stage):
        return frozenset().union(*(c for i, (c, t) in enumerate(self.patches) if stage & (1 << i) and t < 0))

    def layer(self, stage, base):
        result = base.copy()
        for i, (cells, t) in enumerate(self.patches):
            if t >= 0 and stage & (1 << i):
                result[[self.board.cell(p) for p in cells]] = t
        return result

    def validate_positions(self):
        b = self.board
        walls = b._ORIGINAL_WALLS - (b._IMPERIAL_AREA if self.objective == "beast" else set())
        opened = self.opened((1 << len(self.patches)) - 1)
        static = {p for j, p in enumerate(b._ORIGINAL_PLACES) if j not in self.mobile}
        reserved = static | b.RESERVED | set(b.CHESTS) | {b.HOME, b.BEAST_SITE}
        occupied = set()
        for s in self.stacks:
            for p in s["positions"]:
                if p in walls - opened or p in reserved:
                    raise ValueError(f"Invalid spawn cell {p} for {s['name']}")
            if s["active"]:
                if s["at"] in walls or s["at"] in occupied or s["at"] in b._ORIGINAL_PLACES:
                    raise ValueError(f"Occupied start cell {s['at']}")
                occupied.add(s["at"])

    def actor(self, name):
        return -1 if name == "hero" else lookup(self.stack_ids, name)

    def inventory_ref(self, row, effect=False):
        item = row["item"]
        qty = integer(row.get("count", 1), 1, 65535)
        if item in self.board.POTIONS:
            return self.board.POTIONS.index(item), qty
        if item in self.items:
            return len(self.board.POTIONS) + self.items[item], qty
        if not effect and item in gear.ITEMS and self.gear:
            self.flags.add("EVENT_EQUIPMENT")
            return 40 + index(self.gear.keys, item), qty
        raise ValueError(f"Unknown or unsupported inventory item {item}")

    def condition(self, c):
        k = c["kind"]
        b = self.board
        if k == "day":
            obj(c, "kind day")
            return f"day=={integer(c['day'], 1, 4095)}"
        if k == "frequency":
            obj(c, "kind every", "start end")
            start = integer(c.get("start", 1), 1, 4095)
            end = integer(c.get("end", 4095), start, 4095)
            return f"day>={start} && day<={end} && day%{integer(c['every'], 1, 4095)}==0"
        if k in ("enter_zone", "in_zone", "stack_in_zone"):
            obj(c, "kind zone stack" if k == "stack_in_zone" else "kind zone")
            mask = self.zone(c["zone"])
            if k == "enter_zone":
                return f"(entered & {mask}u)"
            g = self.actor(c.get("stack", "hero"))
            return f"event_in_zone(ep,{g},{mask}u)"
        if k in ("enter_city", "own_city", "stack_in_city"):
            obj(c, "kind city stack" if k == "stack_in_city" else "kind city")
            gate = integer(c["city"], 0, 1)
            if k == "own_city":
                return f"ep.owned({gate})"
            if k == "enter_city":
                return f"arrival==city_gate[{gate}] && arrival!=old"
            return f"event_position(ep,{self.actor(c['stack'])})==city_gate[{gate}]"
        if k in ("kill_stack", "stack_exists"):
            obj(c, "kind stack", "exists" if k == "stack_exists" else "")
            g = self.actor(c["stack"])
            if k == "kill_stack":
                return "!p.alive()" if g < 0 else f"sc.killed({g})"
            check = "p.alive()" if g < 0 else f"event_position(ep,{g})>=0"
            return check if boolean(c.get("exists", True)) else f"!({check})"
        if k in ("own_item", "item_in_zone"):
            obj(c, "kind item zone" if k == "item_in_zone" else "kind item", "count")
            item, q = self.inventory_ref(c)
            here = f"(ev_zones[ep.pos]&{self.zone(c['zone'])}u) && " if k == "item_in_zone" else ""
            return f"{here}event_count_item(p,ep,{item})>={q}"
        if k == "loot_ruin":
            obj(c, "kind ruin")
            return f"ep.m[M_ruin0+{integer(c['ruin'], 0, 1)}]>0"
        if k == "land_percent":
            obj(c, "kind percent")
            return f"100*ep.land.area >= ev_land_size[ep.land.stage]*{integer(c['percent'], 0, 100)}"
        if k == "visit_site":
            obj(c, "kind site")
            site = lookup(
                {"merchant": "shop_access", "trainer": "trainer_access", "mercenary": "merc_access"},
                c["site"],
            )
            return f"{site}[arrival] && (old<0 || !{site}[old])"
        if k in ("diplomacy", "alliance", "variable"):
            if k == "variable":
                obj(c, "kind variable", "min max")
                what = f"sc.vars[{lookup(self.variables, c['variable'])}]"
                limit = 1000000
            else:
                obj(c, "kind owner", "min max" if k == "diplomacy" else "allied")
                owner = self.side(c["owner"])
                what = f"sc.relation[{owner}]"
                limit = 100
                if k == "alliance":
                    return what + ("==100" if boolean(c.get("allied", True)) else "!=100")
            if "min" not in c and "max" not in c:
                raise ValueError("A range requires min or max")
            lo = integer(c.get("min", -limit), -limit, limit)
            hi = integer(c.get("max", limit), lo, limit)
            return f"{what}>={lo} && {what}<={hi}"
        if k == "event_fired":
            obj(c, "kind event")
            return f"(sc.fired & {1 << lookup(self.ids, c['event'])}u)"
        if k == "resource":
            obj(c, "kind resource min")
            pool = index(b.land.RESOURCE_KINDS, c["resource"])
            value = "p.gold" if not pool else f"ep.mana[{pool - 1}]"
            return f"{value}>={integer(c['min'], 0, b.land.MAX_RESOURCE)}"
        obj(c, "kind min")
        return ("ep.victories" if k == "wins" else "p.level()") + f">={integer(c['min'])}"

    def spell(self, a):
        k = a["kind"]
        if k == "give_spell":
            obj(a, "kind spell")
        elif k == "cast_spell_map":
            obj(a, "kind spell zone", "target stack")
        else:
            obj(a, "kind spell", "target")
        spell = a["spell"]
        if not isinstance(spell, str):
            raise ValueError("Spell IDs must be strings")
        cast = lookup(SPELLS, spell.lower())
        group = magic.kind_of(cast)

        def local():
            if not self.book:
                raise ValueError(f"{spell} needs the faction spellbook")
            return index([r["id"] for r in self.book.rows], spell.lower())

        if k == "give_spell":
            q = local()
            if not (self.book.allowed & (1 << q)):
                raise ValueError(f"{spell} is forbidden to this lord")
            self.given_spells.add(q)
            return f"if(!(ep.learned&bit({q}))) {{ep.learned|=bit({q});++ep.m[M_event_learned_{q}];}}"
        zone = self.zone(a["zone"]) if "zone" in a else 0
        target = self.actor(a.get("target", "hero"))
        when = f"if(event_in_zone(ep,{target},{zone}u)) " if zone else ""
        if group == "summon":
            obj(a, "kind spell zone stack")
            slot = lookup(self.stack_ids, a["stack"]) - self.base
            if (
                not 0 <= slot < len(self.stacks)
                or self.stacks[slot]["units"] != (summon_unit(spell),)
                or not set(self.stacks[slot]["positions"]) <= self.zones[a["zone"]]
            ):
                raise ValueError(f"{spell} requires a matching summon stack in the specified zone")
            return f"event_spawn(p,ep,{slot});"
        if "stack" in a:
            raise ValueError("Only a summoning spell uses a stack template")
        if group in ("damage", "heal"):
            element = self.element(cast["element"]) if group == "damage" else 0
            amount = integer(cast["amount"], 1, 9999)
            if target >= 0:
                if target >= self.base + len(self.stacks) or not self.book:
                    raise ValueError(
                        "Targeted map spells require a field patrol and persistent wounds (--magic full)"
                    )
                self.flags.add("EVENT_ENEMY_SPELL")
                return when + f"event_spell_enemy(p,ep,mp,{target},{amount},{element});"
            self.flags.add("EVENT_HERO_SPELL")
            return when + f"event_spell_hero(p,ep,mp,{amount},{element});"
        if group == "moves" and target < 0:
            pct = integer(cast["percent"], 1, 1000)
            return when + f"mp=min(p.moves(),mp+p.moves()*{pct}/100);"
        q = local()
        if target < 0 and group in ("ward", "buff", "health", "terrain"):
            return when + f"ep.enchantments|=bit({q});"
        if 0 <= target < self.base + len(self.stacks) and group == "debuff":
            return (
                when
                + f"if(ep.remaining.has({target})) {{ep.debuffs[{target}]=ep.curse({target})|bit({q}); ep.cursed[{target >> 6}]|=flag64({target & 63});}}"
            )
        raise ValueError(f"Unsupported spell target for {spell}")

    def effect(self, i, j, a):
        b = self.board
        k = a["kind"]
        if k in ("remove_mountain", "remove_landmark", "change_terrain"):
            cells = self.zones[a["zone"]]
            t = -1
            if k != "change_terrain":
                cells = cells & b.CLIFFS
            else:
                t = index(b.terrain.KINDS, a["terrain"])
            flag = 1 << self.patches.index((cells, t))
            count = len(cells) if t < 0 else 0
            return f"if(!(ep.land.stage&{flag})) {{ep.land.change(ep.land.stage|{flag}); ep.m[M_event_mountains]+={count};}}"
        if k in ("give_item", "destroy_item"):
            obj(a, "kind item", "count")
            if (i, j) in self.gift_ids:
                if not self.gear:
                    raise ValueError("Equipment gifts require --equipment price")
                src = self.gift_ids[i, j]
                return f"receive_items(p,ep,{gear.START + 1 + src},mp); ++ep.m[M_event_gear_{src}];"
            item, qty = self.inventory_ref(a, True)
            if item < len(b.POTIONS) and item not in self.potions:
                self.potions.append(item)
                self.flags.add("EVENT_POTIONS")
            return f"event_item(p,ep,{item},{qty if k == 'give_item' else -qty});"
        if k == "give_resource":
            obj(a, "kind resource amount")
            pool = index(b.land.RESOURCE_KINDS, a["resource"])
            return f"event_resource(p,ep,{pool},{integer(a['amount'], 1, b.land.MAX_RESOURCE)});"
        if k in ("cast_spell", "cast_spell_map", "give_spell"):
            return self.spell(a)
        if k == "modify_variable":
            obj(a, "kind variable op value")
            q = lookup(self.variables, a["variable"])
            value = integer(a["value"], -1000000, 1000000)
            if a["op"] == "set":
                return f"sc.vars[{q}]={value};"
            if a["op"] == "add":
                return f"sc.vars[{q}]=max(-1000000,min(1000000,sc.vars[{q}]+({value})));"
            raise ValueError("Expected variable operation set or add")
        if k == "enable_event":
            obj(a, "kind event enabled")
            flag = 1 << lookup(self.ids, a["event"])
            if boolean(a["enabled"]):
                return f"sc.enabled|={flag}u;"
            return f"sc.enabled&=~{flag}u;"
        if k == "change_objective":
            obj(a, "kind objective")
            q = lookup(self.objectives, a["objective"])
            return f"sc.objective={q + 1}; ep.m[M_event_objective]={q + 1};"
        if k == "unfog":
            obj(a, "kind zone")
            mask = self.zone(a["zone"])
            if not self.hidden & mask:
                raise ValueError(f"{a['zone']} must be a hidden zone to reveal it")
            return f"ep.m[M_event_revealed]+=bool(sc.hidden&{mask}u); sc.hidden&=~{mask}u;"
        if k in ("win", "lose"):
            obj(a, "kind")
            return "ep.clear=1; ep.m[M_event_wins]=1;" if k == "win" else "ep.lost=1; ep.m[M_event_losses]=1;"
        if k in ("diplomacy", "ally"):
            obj(a, "kind owner value" if k == "diplomacy" else "kind owner")
            side = self.side(a["owner"])
            if side == 0:
                raise ValueError("The player is always friendly")
            value = 100 if k == "ally" else integer(a["value"], -100, 100)
            return f"sc.relation[{side}]={value}; event_relations(p,ep,{side});"
        if k == "move_stack" and a.get("stack") == "hero":
            obj(a, "kind stack to")
            dest = b.cell(point(a["to"], b))
            return f"event_teleport(p,ep,{dest});"
        g = lookup(self.stack_ids, a["stack"])
        slot = self.mobile.index(g)
        if k == "create_stack":
            obj(a, "kind stack")
            if g < self.base:
                raise ValueError("create_stack requires a reserve template")
            return f"event_spawn(p,ep,{slot});"
        if k == "remove_stack":
            obj(a, "kind stack")
            return f"event_remove(p,ep,{slot});"
        if k == "move_stack":
            obj(a, "kind stack to")
            return f"event_move(p,ep,{slot},{b.cell(point(a['to'], b))});"
        if k == "move_beside":
            obj(a, "kind stack")
            return f"event_beside(p,ep,{slot});"
        if k == "battle":
            obj(a, "kind stack")
            return f"event_force(ep,{slot});"
        if k == "change_owner":
            obj(a, "kind stack owner")
            owner = self.side(a["owner"])
            return f"event_owner(p,ep,{slot},{owner});"
        if k == "change_order":
            order = index(ORDERS, a["order"])
            dest = -1
            if a["order"] in ("move", "defend"):
                obj(a, "kind stack order to")
                dest = b.cell(point(a["to"], b))
            elif a["order"] == "defend_stack":
                obj(a, "kind stack order target")
                dest = self.actor(a["target"])
                if dest == g:
                    raise ValueError("An army cannot escort itself")
            elif a["order"] == "secure_city":
                obj(a, "kind stack order city")
                dest = b.cell(b.CITIES[integer(a["city"], 0, 1)].gate)
            else:
                obj(a, "kind stack order")
            return f"event_order(p,ep,{slot},{order},{dest});"
        raise ValueError(f"Unsupported effect {k}")

    def compile(self, book, equipment, element):
        self.book, self.gear, self.element = book, equipment, element
        b = self.board
        self.flags.add("MARCH_EVENTS")
        if self.patches:
            self.flags.add("EVENT_TERRAIN")
        if self.schedule:
            self.flags.add("EVENT_CALENDAR")
        if self.mobile:
            self.flags.add("EVENT_STACKS")
        if self.orders:
            self.flags.add("EVENT_ORDERS")
        if self.roaming or self.orders or any(len(s["positions"]) > 1 for s in self.stacks):
            self.flags.add("EVENT_MOVEMENT")
        if self.hidden:
            self.flags.add("EVENT_FOG")
        if self.variables:
            self.flags.add("EVENT_VARIABLES")
        if self.items:
            self.flags.add("EVENT_INVENTORY")
        if self.uses & {"battle", "change_order"} or self.orders:
            self.flags.add("EVENT_BATTLES")
        if self.uses & {"move_stack", "move_beside"}:
            self.flags.add("EVENT_TELEPORT")
        if self.uses & {"win", "lose"}:
            self.flags.add("EVENT_ENDINGS")
        lines = []
        self.on_day = self.on_move = self.on_state = 0
        self.entered_mask = 0
        for i, e in enumerate(self.events):
            bit = 1 << i
            kinds = {c["kind"] for c in e["conditions"]}
            timed = bool(kinds & {"frequency", "day"})
            entering = bool(kinds & {"enter_zone", "visit_site", "enter_city"})
            if e.get("repeat") and not (timed or entering):
                raise ValueError(f"{e['id']}: repeated events require a clock or entry trigger")
            # A date combined with an entry filters the actual step. Without
            # an entry condition the calendar is checked once at daybreak.
            if entering:
                self.on_move |= bit
                if "enter_zone" in kinds:
                    self.entered_mask |= self.zone(
                        next(c["zone"] for c in e["conditions"] if c["kind"] == "enter_zone")
                    )
                else:
                    self.flags.add("EVENT_SITE_ENTRY")
            elif timed:
                self.on_day |= bit
            else:
                self.on_state |= bit
            try:
                conditions = [self.condition(c) for c in e["conditions"]]
                effects = [self.effect(i, j, a) for j, a in enumerate(e["effects"])]
            except (ValueError, KeyError, TypeError) as err:
                raise ValueError(f"Event {e['id']}: {err}") from err
            if any(a["kind"] in ("win", "lose", "battle") for a in e["effects"][:-1]):
                raise ValueError("A terminal result or forced battle must be the last effect")
            if b.FACTION not in e.get("factions", b.FACTIONS):
                self.enabled &= ~bit
                continue
            if not e.get("repeat"):
                conditions.insert(0, f"!(sc.fired & {bit}u)")
            test = " && ".join(f"({q})" for q in conditions)
            lines.append(f"if ((triggers & sc.enabled & {bit}u) && {test}) {{")
            chance = e.get("chance", 100)
            if chance < 100:
                lines.append(f"    if (r.range(100)<{chance}) {{")
            lines.append(f"    sc.fired|={bit}u;")
            if not e.get("repeat"):
                lines.append(f"    sc.enabled&=~{bit}u;")
            # A scripted attempt still consumes its trigger, but the thief
            # cannot apply any of the effects to an incorruptible party.
            if e.get("thief"):
                lines += ["    if (p.alive() && p.knows(SK_INCORRUPTIBLE)) {",
                          "        ++ep.m[M_skill_thief_blocks];",
                          f"        EVENT(56,{i});", "    } else {"]
            lines += [f"    {a}" for a in effects]
            if e.get("thief"):
                lines.append("    }")
            lines += [
                f"    ++ep.m[M_event_trigger_0+{i}]; ++ep.m[M_event_count];",
                f"    event_trace(p,ep,{i},mp);",
                "    if(ep.lost || ep.clear) return;",
            ]
            if chance < 100:
                lines.append("    }")
            lines.append("}")
        if len(self.relations) > 16:
            raise ValueError("At most 16 owners")
        self.program = "\n".join(lines)
        if self.on_state and len(self.program) > 2500:
            self.flags.add("EVENT_SHARED_CHECK")
        self.counters = (
            COUNTERS
            + tuple(f"event_trigger_{i}" for i in range(len(self.events)))
            + tuple(f"event_{verb}_{b.POTIONS[j]}" for verb in ("gain", "spent") for j in self.potions)
            + tuple(f"event_gear_{i}" for i in range(len(self.gifts)))
            + tuple(f"event_learned_{i}" for i in sorted(self.given_spells))
        )
        self.initial_mobile = [*self.stacks]
        for g in self.mobile[len(self.stacks) :]:
            p = b.PLACES[g]
            self.initial_mobile.append(dict(at=p, active=True, owner=1, order=0, positions=[p]))
        return self

    def metadata(self):
        return dict(
            version=1,
            digest=self.digest,
            templates=self.stack_ids,
            reserves=list(range(self.base, self.base + len(self.stacks))),
            mobile=self.mobile,
            actors=self.initial_mobile,
            owners=list(self.relations),
            orders=ORDERS,
            relations=self.relations,
            objectives=self.spec.get("objectives", {}),
            initial_hidden=self.hidden,
            zones={k: sorted(v) for k, v in self.zones.items()},
            changes=[dict(cells=sorted(c), terrain=t) for c, t in self.patches],
            events=self.events,
        )

    def metrics(self, a, n):
        fired = {name: a[f"event_trigger_{i}"] for name, i in self.ids.items()}
        if (
            sum(fired.values()) != a["event_count"]
            or any(fired[e["id"]] > n for e in self.events if not e.get("repeat"))
            or a["event_rekills"] > a["event_spawns"]
            or a["event_wins"] > a["wins"]
            or a["event_losses"] > a["lost"]
        ):
            raise RuntimeError("Invalid scenario counters")
        return dict(
            triggers={k: v / n for k, v in fired.items()},
            spawns=a["event_spawns"] / n,
            victories=a["event_defeated"] / n,
            forced_battles=a["event_forced"] / n,
            blocked=a["event_blocked"] / n,
            removed_mountains=a["event_mountains"] / n,
            received_potions=a["event_potions"] / n,
            terminal_wins=a["event_wins"] / n,
            terminal_losses=a["event_losses"] / n,
        )

    def tables(self, lut):
        b = self.board
        out = "".join(f"#define {flag} 1\n" for flag in sorted(self.flags))
        out += f"// March scenario {self.digest}\n"
        constants = dict(
            EV_STACKS=len(self.mobile),
            EV_RESERVED=len(self.stacks),
            EV_BASE=self.base,
            EV_SIDES=len(self.relations),
            EV_WIDTH=b.WIDTH,
            EV_HEIGHT=b.HEIGHT,
            EV_ENABLED=self.enabled,
            EV_START_HIDDEN=self.hidden,
            EV_DAY=self.on_day,
            EV_STEP=self.on_move,
            EV_STATE=self.on_state,
            EV_ENTRIES=self.entered_mask,
            EV_VARS=len(self.variables),
            EV_ITEMS=len(self.items),
        )
        out += "constexpr int " + ", ".join(f"{k}={v}" for k, v in constants.items()) + ";\n"
        out += "enum EventOrder {" + ",".join("EV_" + name.upper() for name in ORDERS) + "};\n"
        if self.hidden:
            # One bit per previously hidden map cell. A discovered cell stays
            # visible when the hero leaves or a mobile enemy enters later.
            if b.WIDTH > 64:
                raise ValueError("Fog rows support at most 64 columns")
            fog = (self.zone_mask.reshape(b.HEIGHT, b.WIDTH) & self.hidden) != 0
            lut("ev_fog", (sum(1 << int(x) for x in np.flatnonzero(row)) for row in fog),
                "unsigned long long")
        lut("ev_locations", map(b.cell, b.PLACES))
        lut("ev_relations", self.relations.values())
        lut("ev_land_size", (len(b.land_layout(t).live) + len(b.CAPITAL) + len(b.EMPIRE) for t in b.stages()))
        if self.potions:
            lut(
                "ev_bottle",
                (self.potions.index(i) if i in self.potions else -1 for i in range(len(b.POTIONS))),
            )
            out += f"#define EV_GAIN M_event_gain_{b.POTIONS[self.potions[0]]}\n"
            out += f"#define EV_SPENT M_event_spent_{b.POTIONS[self.potions[0]]}\n"
        if self.initial:
            lut("ev_initial_vars", self.initial)
        if self.inventory:
            lut("ev_initial_items", self.inventory)
        if self.mobile:
            lut("ev_group", self.mobile)
            lut("ev_index", (self.mobile.index(j) if j in self.mobile else -1 for j in range(len(b.CAMPS))))
            lut("ev_initial_owners", (s["owner"] for s in self.initial_mobile))
            lut("ev_initial_orders", (s["order"] for s in self.initial_mobile))
            lut("ev_initial_active", (int(s["active"]) for s in self.initial_mobile))
            lut(
                "ev_spawn_cells",
                (
                    b.cell(p) if p else -1
                    for s in self.initial_mobile
                    for p in (s["positions"] + [None] * (9 - len(s["positions"])))
                ),
            )
        if self.gear and "EVENT_EQUIPMENT" in self.flags:
            lut("ev_gear_counts", (s.get(k, 0) for k in self.gear.keys for s in self.gear.sources))
            lut(
                "ev_gear_valuable",
                (int(gear.ITEMS[k]["category"] == gear.db.VALUABLE) for k in self.gear.keys),
            )
            lut("ev_gear_is_tool", (int(k in gear.db.MAGIC_BY_KEY) for k in self.gear.keys))
            if self.gear.tools:
                lut("ev_tool_kind", (self.gear.keys.index(p["key"]) for p in self.gear.tools))
            out += f"constexpr int EV_SOURCES={len(self.gear.sources)};\n"
        return out

    def buffers(self, geos):
        b = self.board
        blocked = set(b.CHESTS) | set(b.RESERVED) | {b.HOME}
        blocked.update(b.PLACES[g] for g in range(len(b.PLACES)) if g not in self.mobile)
        extra = dict(ev_zones=self.zone_mask)
        if self.mobile or "EVENT_TELEPORT" in self.flags:
            allowed = np.stack([~geo["blocked"] for geo in geos])
            allowed[:, [b.cell(pos) for pos in blocked]] = False
            extra["ev_allowed"] = allowed.astype(np.uint8)
        if "EVENT_MOVEMENT" in self.flags:
            extra["ev_walk"] = np.stack([g["legal"] for g in geos])
            extra["ev_hops"] = np.stack([hop_distances(g["near"], b) for g in geos])
        return extra


def hop_distances(near, b):
    """Shortest eight-way distances for moving objectives, without a GPU graph search.

    Each Python integer holds the set of destinations reachable from one cell.
    Expand all origins at once. Do not route moving parties through ruin entrances.
    """
    wall = {b.cell(p) for p in b.RUIN_GATE}
    n = len(near)
    neighbours = [tuple(int(q) for q in row if q < n and q not in wall) for row in near]
    seen = [1 << j for j in range(n)]
    result = np.full((n, n), 255, dtype=np.uint8)
    np.fill_diagonal(result, 0)
    width = (n + 7) // 8
    for distance in range(1, 255):
        nxt = []
        for prior, row in zip(seen, neighbours, strict=True):
            for q in row:
                prior |= seen[q]
            nxt.append(prior)
        if nxt == seen:
            return result
        delta = b"".join((a ^ c).to_bytes(width, "little") for a, c in zip(nxt, seen, strict=True))
        packed = np.frombuffer(delta, np.uint8).reshape(n, width)
        changed = np.unpackbits(packed, axis=1, bitorder="little", count=n).view(bool)
        result[changed] = distance
        seen = nxt
    raise ValueError("Event routing exceeds 254 steps")
