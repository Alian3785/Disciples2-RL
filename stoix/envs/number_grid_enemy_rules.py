"""Catalogue attributes used by the JAX and standalone March combat AIs."""

# LattC.dbf attack classes.
(L_DAMAGE, L_DRAIN, L_PARALYZE, L_HEAL, L_FEAR, L_BOOST, L_PETRIFY, L_LOWER_DAMAGE, L_LOWER_INITIATIVE, L_POISON,
 L_FROSTBITE, L_REVIVE, L_DRAIN_OVERFLOW, L_CURE, L_SUMMON, L_DRAIN_LEVEL, L_GIVE_ATTACK, L_DOPPELGANGER,
 L_TRANSFORM_SELF, L_TRANSFORM_OTHER, L_BLISTER, L_BESTOW_WARDS, L_SHATTER) = (
    1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25)
ADJACENT = 3  # LAttR.dbf: 1 all, 2 any, 3 adjacent
HITTING = (L_DAMAGE, L_DRAIN, L_DRAIN_OVERFLOW)
# 0x5d024d: attacks that count as dealing damage for "can this side still hurt the other".
HARMFUL = HITTING+(L_SUMMON, L_POISON, L_BLISTER, L_FROSTBITE)
# 0x5cf96b: how much more a shooter values a rear-line specialist, by either of its attacks.
WEIGHTS = ((L_HEAL, 2), (L_PARALYZE, 8), (L_PETRIFY, 8), (L_SUMMON, 10), (L_TRANSFORM_OTHER, 9), (L_GIVE_ATTACK, 3))
# Formation cell of each slot in the original numbering (even cells are the front row). The AI
# walks its sorted target list in this order, which decides ties.
CELL = (0, 2, 4, 1, 3, 5)
WARD_FACTOR = .7  # 0x7b29d0: an unused ward makes a target less attractive
GROUPS, SPAN = 8, 1 << 22  # preference groups 0..8 (0 first) and the value range inside a group
# Packed attributes of a unit type: attack class, second class, then flags and the shooter's weight.
CLOSE, PLAIN, MASS_CURE, HITS, HARMS, WEIGHT = 1 << 10, 1 << 11, 1 << 12, 1 << 13, 1 << 14, 15
IMP = L_DAMAGE | CLOSE | PLAIN | HITS | HARMS | 1 << WEIGHT  # a transformed unit is a small melee fighter


def form(row, size, mass_cure):
    """Pack the original attack classes and the AI's role-specific attributes."""
    data = row.get("game_data") or {}
    first, second = data.get("primary_attack") or {}, data.get("secondary_attack") or {}

    def number(record, name):
        value = record.get(name)
        return int(value) if str(value or "").strip() else 0

    primary, secondary = number(first, "CLASS"), number(second, "CLASS")
    close = number(first, "REACH") == ADJACENT
    weight = next((w for cls, w in WEIGHTS if cls in (primary, secondary)), 1)
    plain = size != 1 or close or primary == L_BOOST
    return (primary | secondary << 5 | CLOSE*close | PLAIN*plain | MASS_CURE*mass_cure
            | HITS*(primary in HITTING) | HARMS*(primary in HARMFUL) | weight << WEIGHT)
