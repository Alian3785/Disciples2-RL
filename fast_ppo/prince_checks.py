"""S106 regression cases on the actual CUDA combat, map, XP and AI helpers.

Run python -B fast_ppo/prince_checks.py in the project root.
"""
import json
from pathlib import Path
import numpy as np
from prince_cuda import Cuda, S, OPTS, config, m, program

HERE = Path(__file__).parent
CASES = (
    "occultist_left", "occultist_right", "elementalist", "master_columns",
    "long_recovery", "uther_secondary", "round_41", "short_disable",
    "damage_after_roll", "ai_xp_left", "ai_xp_right", "area_packet",
    "warrior_lord", "doom_dragon", "dead_leader", "garrison_promotion",
    "entry_at_zero_mp", "existing_zone", "same_subrace", "fort_exempt",
    "escape_xp", "summon_over_escape", "arrival_before_loot", "garrison_loss",
    "death_and_revival", "first_neighbour", "long_on_enemy", "promotion_threshold",
)

def checks():
    b = config()
    assert b.MISSION == 7 and b.SCENARIO["warriors"] == [1,2]
    assert [b.GROUPS[k]["id"] for k in (1,12,17,82)] == ["KC0001","KC000F","KC0014","KC0071"]
    assert b.PLACES[17] == (14,20)
    assert b.UNITS[9].number == 53 and b.UNITS[30].number == 5017
    # Compile a separate test entry point, without including the policy rollout kernel.
    code = program().split("EXPORT void prince_games(")[0]
    code += "\n" + (HERE / "prince_checks.cuh").read_text(encoding="utf-8")
    gpu = Cuda()
    try:
        gpu.call("cuCtxSetLimit",0,S(65536))
        gpu.build(code, OPTS)
        m.upload(gpu)
        ptr = gpu.alloc(32*4)
        gpu.prepare("prince_checks",1,32,ptr)()
        result = gpu.download(ptr,(32,))[:len(CASES)]
        print(json.dumps(dict(zip(CASES,result.tolist())),indent=2),flush=True)
        if result.any():
            raise AssertionError([CASES[i] for i in np.flatnonzero(result)])
        print(f"{len(CASES)} CUDA checks passed on {gpu.name} ({gpu.build_id})")
    finally:
        gpu.close()

if __name__ == "__main__":
    checks()
