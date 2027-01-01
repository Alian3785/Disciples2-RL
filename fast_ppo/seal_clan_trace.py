"""Observer-only S100 combat trace. The training kernel and model signature stay unchanged."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import march
import replay80


# The normal record contains the result (74) and no individual neutral turns.
# Insert a side channel into the replay build only. No actions, RNG, rewards,
# visibility or choices are generated here. Fail closed if a hook moves.
HOOK = r"""
__device__ __noinline__ void watch_clan(Episode &ep, const ClanSide &a, const ClanSide &b,
                                       int event, int turn, int who, int targets, int rank) {
    if (!ep.trace || ep.written>=32768) return;
    u64 *row=ep.trace+TRACE_WORDS*ep.written++;
    row[0]=event; row[1]=turn; row[2]=who; row[3]=targets; row[4]=rank;
    row[5]=a.hp; row[6]=b.hp; row[7]=a.boost; row[8]=b.boost;
    row[9]=a.ids; row[10]=b.ids; row[11]=a.slots; row[12]=b.slots;
}
"""


def instrument(src):
    def edit(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(f"S100 observer hook unavailable: {old}")
        src = src.replace(old, new)

    edit("struct ClanSide {", "struct ClanSide {\n    int aimed=0;")
    strike = "D void strike(int j,ClanSide &other,Random &r) {"
    edit(strike, strike + "\n        aimed=0;")
    edit("if(target>=0) boost=put(boost,target,", "if(target>=0) aimed=bit(target);\n            if(target>=0) boost=put(boost,target,")
    targets = "targets=reach==1?other.live:bit(best);"
    edit(targets, targets + " aimed=targets;")
    edit("D void clan_fight(ClanSide &a,ClanSide &b,Random &r) {",
         HOOK + "D void clan_fight(ClanSide &a,ClanSide &b,Random &r,Episode &ep,int bird) {\n"
         "    watch_clan(ep,a,b,91,0,bird,0,0);")
    edit("b.strike(j,a,r);", "b.strike(j,a,r);watch_clan(ep,a,b,92,round+1,j+6,b.aimed,rank);")
    edit("a.strike(i,b,r);", "a.strike(i,b,r);watch_clan(ep,a,b,92,round+1,i,a.aimed,rank);")
    edit("if(spell==4) {\n        ClanSide bird", "watch_clan(ep,a,b,90,g,h,spell+1,0);\n"
         "    if(spell==4) {\n        ClanSide bird")
    edit("clan_fight(bird,b,r);", "clan_fight(bird,b,r,ep,1);")
    edit("clan_fight(a,b,r);", "clan_fight(a,b,r,ep,0);")
    # Keep individual steps, including walks interrupted by a lost fight
    # (where the turn has no end-of-walk summary). Also include interception.
    for anchor, event in (
        ("++ep.m[M_army_steps];", "93,g,next,max(0,mp)"),
        ("ep.bar_at=next;\n            ++n;\n            ep.discover(next);\n            ep.check_gymner();",
         "94,j,next,ep.bar_mp"),
        ("ep.set_health(g,hp);++ep.m[M_clans_heals];", "95,g,int(spell),prior"),
        ("if(stunned>=0 && !connects(r,unit_accuracy[U_BARONESS])) stunned=-1;", "96,g,stunned,ep.bar_hp"),
        ("if(faster || j!=stunned) enemy.strike(j,def,r);", "97,g,j,def.hp|(u64(!faster && j==stunned)<<32)"),
    ):
        edit(anchor, anchor + " EVENT(" + event + ");")
    return src


def packed(word, width):
    return [word >> (width*i) & ((1 << width)-1) for i in range(6)]


def read_trace(raw, reference):
    # Compare every original frame, decision, action probability and counter.
    # This includes the post-combat world, not just the final victory flag.
    rows = raw["rows"]
    codes = rows[:, 0] & 255
    if not np.array_equal(rows[codes < 90], reference["rows"]) or raw["stats"] != reference["stats"]:
        raise ValueError("Spectator logging changed the simulation")
    for field in ("moves", "probs"):
        if not np.array_equal(raw[field], reference[field]):
            raise ValueError("Spectator logging changed the policy")
    battles = []
    battle = phase = last_hp = None
    for row in rows[np.isin(codes, (74, 90, 91, 92)), :13].tolist():
        event, turn, who, target, rank, hp_a, hp_b, boost_a, boost_b, a, b, slots_a, slots_b = row
        hp = [packed(hp_a, 10), packed(hp_b, 10)]
        if event == 90:
            if battle is not None:
                raise ValueError("Unfinished AI battle")
            battle = dict(g=turn, h=who, spell=target-1, hp=hp, phases=[])
        elif event == 91:
            phase = dict(bird=bool(who), ids=[packed(a, 10), packed(b, 10)],
                         slots=[packed(slots_a, 4), packed(slots_b, 4)], hp=hp, actions=[])
            battle["phases"].append(phase)
        elif event == 92:
            phase["actions"].append([turn, who, target, rank, hp, [packed(boost_a, 8), packed(boost_b, 8)]])
        elif event & 255 == 74:
            if battle is None or last_hp is None:
                raise ValueError("Missing clan battle start")
            day = event >> 8 & 4095
            if (hp_a & 0xffffffff, hp_a >> 32) != (battle["g"], battle["h"]):
                raise ValueError("Mismatched neutral group")
            if hp[1] != last_hp[1]:
                raise ValueError("Final neutral HP mismatch")
            battles.append(dict(battle, day=day))
            battle = phase = None
        last_hp = hp
    if battle is not None or len(battles) != np.count_nonzero(codes == 74):
        raise ValueError("Missing clan trace")
    for field, event in (("army_steps", 93), ("baroness_steps", 94), ("clans_heals", 95), ("baroness_fights", 96)):
        if np.count_nonzero(codes == event) != raw["stats"][field]:
            raise ValueError(f"Incomplete spectator rows for {field}")
    extended = rows[(codes < 90) | (codes >= 93)]
    return battles, extended


def fights(run: Path, reference):
    mode, index = reference["mode"], reference["index"]
    meta, src, weights, sha = replay80.read_run(run)
    if march.OBJECTIVE != march.SEAL or sha != reference["sha"]:
        raise ValueError("Expected the same S100 policy")
    watched = instrument(src)
    signature = hashlib.sha256(watched.encode() + Path(__file__).read_bytes() +
                               reference["rows"].tobytes() + sha.encode()).hexdigest()
    path = replay80.cache_path(run, mode, index).with_suffix(".clans.npz")
    if path.exists():
        with np.load(path) as saved:
            if str(saved["signature"]) == signature:
                return json.loads(str(saved["fights"])), saved["extended"]
    stream = replay80._record(run, mode, index//32*32, meta, watched, weights, sha)
    raw = next(x for x in stream if x["index"] == index)
    data, events = read_trace(raw, reference)
    np.savez_compressed(path, signature=signature, fights=json.dumps(data, separators=(",", ":")), extended=events)
    return data, events


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--index", type=int, required=True)
    cli.add_argument("--mode", choices=("sampled", "greedy"), default="sampled")
    args = cli.parse_args()
    record = replay80.cached(args.run, args.mode, args.index)
    logs, events = fights(args.run, record)
    print(len(logs), "encounters,", sum(len(p["actions"]) for e in logs for p in e["phases"]), "turns,", len(events), "world frames")
