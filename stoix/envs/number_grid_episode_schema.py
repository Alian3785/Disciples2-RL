"""Shared wire schema for GPU events and the CPU report writer; no JAX imports."""

SCHEMA_VERSION = 2
HEADER = ('step', 'day', 'outcome', 'enemy', 'method', 'battle_result',
          'defeated_enemy', 'row', 'column', 'action')
# Outcomes: ongoing, victory, defeat, timeout. Methods: none, hero, summon, spell.
# Battle results: none, victory, defeat, retreat.
BASE_WIDTH = len(HEADER) + 24 + 30 + 6 + 6 + 6
# Starts, ends, guardian HP at entry and exit, best survived rounds in the episode,
# then six slots each for unit IDs, levels, HP, potion armor and the HP elixir.
GUARDIAN_WIDTH = 5 + 5*6
WIDTH = BASE_WIDTH + GUARDIAN_WIDTH
GUARDIAN_DECISION_FIELDS = ('guardian_stage', 'guardian_round', 'guardian_hp_before', 'guardian_hp_after',
                            'guardian_damage_peak', 'guardian_auto_potions', 'guardian_actor', 'guardian_event')
DETAILED_WIDTH = WIDTH + len(GUARDIAN_DECISION_FIELDS) + 3*6
