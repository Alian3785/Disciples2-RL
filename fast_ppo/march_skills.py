"""Leader upgrades in CUDA March. The reference JAX ladder is independent.

Minimum ranks and exceptions follow Rise of the Elves GLabI, GLeaUpg,
GModifL and GVars. A learned modifier belongs to the party's leader, never
to the shared unit catalogue. A repeated leadership grant occupies one row
in the picker regardless of how many ranks the player has deferred.
"""

from typing import NamedTuple

import numpy as np


class Skill(NamedTuple):
    key: str
    name: str
    level: int
    modifier: int


LAST_LEVEL = 15
GROUPS = ("equipment", "campaign", "combat", "protection")
# Six stable actions per group. These positions are also the bits in CUDA.
SKILLS = (
    Skill("artifact_knowledge", "Знание артефактов", 2, 4001),
    Skill("book_lore", "Тайное знание", 2, 4002),
    Skill("banner_bearer", "Знаменосец", 2, 4003),
    Skill("orb_lore", "Магические знания", 3, 4005),
    Skill("marching_lore", "Дорожные вещи", 3, 4007),
    Skill("talisman_lore", "Тайная сила", 5, 4010),
    Skill("leadership", "Лидерство", 3, 4006),
    Skill("pathfinding", "Следопыт", 2, 4004),
    Skill("advanced_pathfinding", "Опытный следопыт", 5, 4011),
    Skill("weapon_master", "Мастер оружия", 6, 4012),
    Skill("forestwalk", "Проход через лес", 11, 4020),
    Skill("keen_sight", "Зоркость", 7, 4015),
    Skill("might", "Мощь", 4, 4008),
    Skill("natural_armor", "Природная броня", 4, 4009),
    Skill("accuracy", "Точность", 7, 4014),
    Skill("first_strike", "Первый удар", 13, 4022),
    Skill("toughness", "Стойкость", 8, 4017),
    Skill("critical_hit", "Критический удар", 15, 4103),
    Skill("natural_healing", "Природное исцеление", 8, 4016),
    Skill("incorruptible", "Неподкупность", 9, 4018),
    Skill("water_ward", "Защита от воды", 10, 4019),
    Skill("earth_ward", "Защита от земли", 12, 4021),
    Skill("fire_ward", "Защита от огня", 14, 4023),
    Skill("air_ward", "Защита от воздуха", 15, 4024),
)
INDEX = {row.key: i for i, row in enumerate(SKILLS)}
START = {"warrior": "artifact_knowledge", "guildmaster": "marching_lore", "mage": "orb_lore"}
SLOT_LORE = ("artifact_knowledge", "artifact_knowledge", "banner_bearer", "book_lore", "marching_lore")
# GLeaUpg also covers smaller scenario leaders. Stop at six occupied cells.
LEADERSHIP = ((3, 4006), (6, 4013), (8, 4101), (10, 4102))
COUNTERS = (
    "skill_picks",
    "skill_pending",
    "skill_critical_damage",
    "skill_ward_blocks",
    "skill_healing",
    "skill_reveals",
    "skill_thief_blocks",
    *("learned_" + row.key for row in SKILLS),
)


def bit(key):
    return 1 << INDEX[key]


def keys(mask):
    return [s.key for i, s in enumerate(SKILLS) if int(mask) & (1 << i)]


def minimums(faction, lord):
    """The lord controls the upgrade table, the hero controls the starting lore."""
    levels = {s.key: s.level for s in SKILLS}
    if lord != "warrior":
        del levels["critical_hit"]
    if faction == "elves":
        del levels["forestwalk"]
        if lord == "warrior":
            del levels["water_ward"]
        for key in ("earth_ward", "first_strike", "fire_ward", "air_ward"):
            levels[key] -= 1
    return levels


class Progression:
    def __init__(self, faction, lord, role, capacity, flying, sight):
        self.role = role
        self.sight = sight
        self.forest = faction == "elves" or flying
        self.initial = bit(START[role])
        self.leadership = LEADERSHIP[: 5 - capacity]
        self.levels = minimums(faction, lord)
        if self.forest:
            self.levels.pop("forestwalk", None)
        self.masks = tuple(
            sum(bit(k) for k, v in self.levels.items() if v <= level and k != "leadership")
            for level in range(LAST_LEVEL + 1)
        )
        self.ranks = tuple(sum(v <= level for v, _ in self.leadership) for level in range(LAST_LEVEL + 1))

    def offers(self, level, known, leadership):
        """Reference for replay validation. Leadership is a count of learned ranks."""
        if not 2 <= level <= LAST_LEVEL:
            return 0
        mask = self.masks[level] & ~known
        if leadership < self.ranks[level]:
            mask |= bit("leadership")
        return mask

    def metadata(self):
        return dict(
            role=self.role,
            sight=self.sight,
            forest=self.forest,
            last_level=LAST_LEVEL,
            starting=keys(self.initial) + (["wand_scroll_use"] if self.role == "mage" else []),
            leadership=[n for n, _ in self.leadership],
            choices=[
                dict(key=s.key, name=s.name, level=self.levels[s.key], group=GROUPS[i // 6])
                for i, s in enumerate(SKILLS)
                if s.key in self.levels and not self.initial & (1 << i)
            ],
            timing="next_day",
        )


class Menus:
    """One factored action. Every eligible skill is visible, including earlier ones."""

    def __init__(self, start):
        self.root = start
        # Root uses mask, level band, leadership, pending loot, health and party load.
        # Each leaf uses 6 legal bits and 4 context bits. Equipment uses ternary
        # digits instead (locked out, learnable, learnable with an item in hand).
        self.leaves = tuple(start + 1024 * i for i in range(1, 5))
        self.banks = (self.root, *self.leaves)
        self.end = start + 5 * 1024
        if self.end * 9 > 1 << 20:
            raise ValueError("Skill and spell tables exceed the dense trajectory encoding")

    def inputs(self, x, legal):
        q = np.arange(1024)
        for group, start in enumerate(self.banks):
            f = x[start : start + 1024]
            f[:] = 0
            f[:, 0] = 1
            if group == 0:
                mask = (q & 15) << 1  # No skip. Action zero is reserved for spell skips.
                ctx = q >> 4
                f[:, 7:13] = (ctx[:, None] >> np.arange(6)) & 1
                f[q, 13 + (ctx & 3)] = 1
            elif group == 1:
                digits = (q[:, None] // (3 ** np.arange(6))) % 3
                mask = (digits > 0) @ (1 << np.arange(6))
                f[:, 7:13] = digits == 2
            else:
                mask = q & 63
                ctx = q >> 6
                f[:, 7:11] = (ctx[:, None] >> np.arange(4)) & 1
                f[q, 11 + (ctx & 3)] = 1
            # Empty masks are padding only. The policy cache must have a finite
            # softmax for these rows too, even though no rollout ever visits them.
            legal[start : start + 1024] = np.maximum(1, mask)
            f[:, 1:7] = (mask[:, None] >> np.arange(6)) & 1

    def tables(self, lut, spec, magic):
        lut("skill_pool", spec.masks)
        lut("skill_leadership", spec.ranks)
        bits = ", ".join(f"SK_{row.key.upper()}={1 << i}" for i, row in enumerate(SKILLS))
        const = dict(
            SKILL_ROOT=self.root,
            SKILL_LEAVES=self.leaves[0],
            SKILL_LAST=LAST_LEVEL,
            SKILL_START=spec.initial,
            HERO_SIGHT=spec.sight,
            HERO_FOREST=int(spec.forest),
            JOINT_ROOT=magic.root if magic else self.root,
        )
        return (
            f"#define JOINT_POLICY 1\nenum SkillBits {{{bits}}};\n"
            + "".join(f"constexpr int {k}={v};\n" for k, v in const.items())
        )
