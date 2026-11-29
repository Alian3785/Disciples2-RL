"""Shared wire schema for GPU events and the CPU report writer; no JAX imports."""

SCHEMA_VERSION = 2
HEADER = ('step', 'day', 'outcome', 'enemy', 'method', 'battle_result',
          'defeated_enemy', 'row', 'column', 'action', 'guardian_stage',
          'guardian_round', 'guardian_hp_before', 'guardian_hp_after',
          'guardian_damage_peak', 'guardian_auto_potions', 'guardian_actor', 'guardian_event')
# Outcomes: ongoing, victory, defeat, timeout. Methods: none, hero, summon, spell.
# Battle results: none, victory, defeat, retreat.
WIDTH = len(HEADER) + 24 + 30 + 6 + 6 + 6 + 18
