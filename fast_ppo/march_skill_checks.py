"""Targeted leader-upgrade checks. No optimizer, training runs or saved weights."""

import argparse
from pathlib import Path

import numpy as np

from cuda_driver import Cuda
import export_march as replay
import march as arena
import march_map as board
import march_skills as skills

ROOT = Path(__file__).parent
LANES = 32
ROWS = 256
COLS = 64
GEAR = (
    "runestone",
    "etched_circlet",
    "bethrezens_claw",
    "banner_might",
    "boots_traveling",
    "orb_of_life",
    "talisman_of_lightning",
    "tome_sorcery",
)


def check_catalogue():
    assert len(skills.SKILLS) == len(skills.INDEX) == 24
    count = 0
    for faction, leaders in board.roster.LEADERS.items():
        for lord in leaders:
            for role, (hero, _) in leaders.items():
                a = board.roster.academy(faction, lord, board.roster.hero_name(hero))
                spec = a.skills
                assert spec.role == role
                start = dict(warrior="artifact_knowledge", mage="orb_lore", guildmaster="marching_lore")[role]
                assert skills.keys(spec.initial) == [start]
                assert spec.sight == (6 if role == "guildmaster" else 5)
                for level in range(1, 17):
                    mask = spec.offers(level, spec.initial, 0)
                    assert not mask & spec.initial
                    if 2 <= level <= 15:
                        assert mask.bit_count() >= 3
                        assert bool(mask & skills.bit("leadership")) == (level >= 3)
                        assert bool(mask & skills.bit("critical_hit")) == (level == 15 and lord == "warrior")
                        assert bool(mask & skills.bit("water_ward")) == (
                            level >= 10 and (faction != "elves" or lord != "warrior")
                        )
                        assert bool(mask & skills.bit("first_strike")) == (
                            level >= (12 if faction == "elves" else 13)
                        )
                        assert bool(mask & skills.bit("forestwalk")) == (
                            level >= 11 and faction != "elves" and not a.flying
                        )
                    else:
                        assert mask == 0
                assert not spec.offers(5, spec.initial, 1) & skills.bit("leadership")
                assert spec.offers(6, spec.initial, 1) & skills.bit("leadership")
                assert not spec.offers(15, spec.initial, 2) & skills.bit("leadership")
                count += 1
    assert count == 45
    print("45 hero/lord combinations, level gates, starting lore and leadership OK", flush=True)


def configure():
    # An Empire ranger has a separate ruler, starts with boots and moves on foot.
    # Patrol 5 lies just outside the original radius and inside the upgraded one.
    events = dict(
        version=1,
        variables={"orders": 0},
        zones={"fog": {"tiles": [list(board.PLACES[5])]}},
        hidden=["fog"],
        events=[
            dict(
                id="orders",
                thief=True,
                conditions=[dict(kind="day", day=2)],
                effects=[dict(kind="modify_variable", variable="orders", op="set", value=1)],
            )
        ],
    )
    arena.configure_mission(
        "mizrael",
        30,
        128,
        0,
        "menus",
        "empire",
        hero="20",
        lord="warrior",
        equipment=True,
        magic=True,
        events=events,
        loot={"initial_items": dict.fromkeys(GEAR, 1)},
    )
    mask = arena.action_mask()
    assert mask.shape == (arena.STATES, 9) and np.all(mask.any(axis=1))
    assert np.isfinite(arena.features()).all()
    assert len(arena.EXTRA_COUNTERS) == len(set(arena.EXTRA_COUNTERS))
    assert arena.STATES * 9 < 1 << 20
    # All ternary equipment states must preserve their legal actions.
    for code in range(3**6):
        actual = np.flatnonzero(mask[arena.SKILLS.leaves[0] + code])
        expected = [i for i in range(6) if code // 3**i % 3] or [0]
        np.testing.assert_array_equal(actual, expected)


PROBE = r"""
EXPORT void check_hero(int *out,u64 *trace,u32 *path) {
    int lane_id=threadIdx.x;
    int *v=out+lane_id*CHECK_COLS;
    Random r(lane_id,42);
    Agent agent{nullptr,nullptr,2,path+lane_id,32};
    Party p;
    Episode ep;
    ep.trace=trace+lane_id*CHECK_ROWS*TRACE_WORDS;
    int mp=p.moves();
    event_init(ep);
    EVENT(0);
    event_day(p,ep,r,mp);
    receive_items(p,ep,GEAR_START,mp);
    v[0]=p.capacity();v[1]=p.skills;
    v[2]=p.kit.get(0);v[3]=p.kit.boots();
    v[4]=p.kit.waiting();v[5]=p.moves();
    // Two ranks earned on day 1. No early unlock even between fights.
    for(int k=2;k<=16;k++) {
        grant_xp(p,ep,p.leader,unit_threshold[p.id(p.leader)],false,false,false);
        if(k==2) continue;
        if(k==3) {
            v[6]=p.level();v[7]=p.capacity();v[8]=p.skills;
            v[9]=ep.moves;v[10]=p.moves();
        }
        night<true>(p,agent,r,ep,mp);
        if(k==3) {v[11]=agent.size;v[12]=p.capacity();v[13]=p.skills;}
    }
    night<true>(p,agent,r,ep,mp);
    v[14]=p.skills;v[15]=p.capacity();v[16]=ep.m[M_skill_picks];
    v[17]=p.level();v[18]=ep.moves;v[19]=agent.factors;
    v[20]=p.kit.get(0);v[21]=p.kit.get(1);v[22]=p.kit.flag();
    v[23]=p.kit.book();v[24]=p.kit.boots();
    v[25]=p.maximum(p.leader);v[26]=mp;v[27]=p.sight();
    EVENT(17,0,mp);
    v[28]=ep.written;
    if(agent.size) agent.path[(agent.size-1)*32]=agent.last;

    // One remaining transition must not overrun the episode while draining a queue.
    ep.moves=TRAJECTORY-1;
    Party limited;
    for(int k=2;k<=3;k++)
        grant_xp(limited,ep,limited.leader,unit_threshold[limited.id(limited.leader)],false,false,false);
    choose_skills<false>(limited,agent,r,ep,mp);
    v[29]=ep.moves;v[30]=limited.skill_level();
}

EXPORT void check_effects(int *out) {
    int *v=out+threadIdx.x*CHECK_COLS;
    Random r(threadIdx.x,42);
    Party p;
    Episode ep;
    int mp=p.moves(),i=p.leader,k=p.id(i);
    event_init(ep);
    event_day(p,ep,r,mp);
    v[0]=event_visible(ep,5);
    v[1]=travel_profile(p,ep);
    p.skills|=SK_KEEN_SIGHT|SK_FORESTWALK|SK_PATHFINDING;
    scout(p,ep);
    v[2]=event_visible(ep,5);v[3]=travel_profile(p,ep);v[4]=p.moves();
    p.skills|=SK_ADVANCED_PATHFINDING;
    v[5]=p.moves();
    ep.pos=0;
    scout(p,ep);
    v[6]=event_visible(ep,5);v[7]=ep.m[M_skill_reveals];
    ep.pos=HOME;
    if(threadIdx.x&1) p.skills|=SK_INCORRUPTIBLE;
    ep.nights=1;
    event_day(p,ep,r,mp);
    v[8]=ep.story.vars[0];v[9]=ep.m[M_skill_thief_blocks];
    p.skills|=SK_MIGHT|SK_ACCURACY|SK_NATURAL_ARMOR|SK_FIRST_STRIKE|SK_WEAPON_MASTER|
              SK_NATURAL_HEALING|SK_CRITICAL_HIT|SK_WATER_WARD|SK_EARTH_WARD|SK_FIRE_WARD|SK_AIR_WARD;
    p.place(0,ALLY,unit_hp[ALLY]);
    p.hp.set(i,p.maximum(i)-10);
    take_skill(p,ep,TOUGH_INDEX,mp);
    v[10]=p.maximum(i);v[11]=p.life(i);
    p.doses.set(i,P_HIGHFATHER);
    v[12]=p.maximum(i);
    p.hp.set(i,1);p.hp.set(0,1);
    v[13]=p.recover(0);v[14]=p.life(i);v[15]=p.life(0);
    p.hp.set(i,p.maximum(i));
    Combat b(MIZRAEL,p);
    v[16]=b.capacity(i);v[17]=b.armor(i,p);v[18]=b.accuracy(i,p);
    v[19]=b.speed(i,p);v[20]=b.hero_attack(i,p);
    v[21]=b.armor(0,p);v[22]=b.hero_attack(0,p);v[23]=b.capacity(0);
    v[24]=b.master_xp;
    grant_xp(p,ep,0,8,false,b.tome_xp(),b.master_xp);
    v[25]=p.exp(0);v[26]=ep.m[M_master_xp];
    int wards[4]={S_FIRE,S_WATER,S_AIR,S_EARTH};
    for(int j=0;j<4;j++) {
        v[27]+=b.block(i,k,wards[j],p,ep);
        v[28]+=b.block(i,k,wards[j],p,ep);
        v[29]+=b.block(0,ALLY,wards[j],p,ep);
    }
    v[30]=ep.m[M_skill_ward_blocks];
    Combat next(MIZRAEL,p);
    v[31]=next.block(i,k,S_FIRE,p,ep);
    int before=next.foes.get(0);
    attack(i,0,0,next,p,r,ep);
    v[32]=ep.m[M_skill_critical_damage];v[33]=before-next.foes.get(0);
    transform(b,p,i,U_SMALL_IMP);
    v[34]=b.capacity(i);v[35]=b.armor(i,p);v[36]=b.hero_attack(i,p);
    transform(b,p,i,k);
    v[37]=b.capacity(i);v[38]=b.block(i,k,S_FIRE,p,ep);
    p.exchange(i,4);
    Combat moved(0,p);
    v[39]=p.leader;v[40]=moved.armor(4,p);v[41]=p.maximum(4);

    Party kit;
    kit.kit.acquire(GEAR_START,ep.m,kit.skills);
    v[42]=kit.kit.access(0,kit.skills);v[43]=kit.kit.access(1,kit.skills);
    v[44]=kit.kit.access(0,SK_ORB_LORE);v[45]=kit.kit.access(1,SK_ORB_LORE);
    v[46]=kit.kit.access(0,SK_TALISMAN_LORE);v[47]=kit.kit.access(1,SK_TALISMAN_LORE);
    kit.kit.promote(SK_BOOK_LORE,ep.m);
    v[48]=kit.kit.access(0,kit.skills);v[49]=kit.kit.access(1,kit.skills);
    kit.kit.promote(SK_ARTIFACT_KNOWLEDGE,ep.m);
    v[50]=kit.kit.get(0);v[51]=kit.kit.get(1);
    // A numeric rank has only native stat growth until a real choice is made.
    Party vanilla;
    for(int level=2;level<=15;level++)
        grant_xp(vanilla,ep,vanilla.leader,unit_threshold[vanilla.id(vanilla.leader)],false,false,false);
    Combat native(0,vanilla);
    v[52]=native.armor(i,vanilla);v[53]=native.hero_attack(i,vanilla);v[54]=native.speed(i,vanilla);
    v[55]=native.accuracy(i,vanilla);v[56]=vanilla.moves();v[57]=vanilla.capacity();
    v[58]=native.master_xp;v[59]=vanilla.maximum(i);
}
"""


def source():
    def code(name):
        return arena.policy_source((ROOT / name).read_text(encoding="utf-8"))

    return "\n".join(
        (
            "#define RECORD_MARCH 1",
            f"constexpr int CHECK_ROWS={ROWS}, CHECK_COLS={COLS}, ALLY={board.NUM[1]};",
            f"constexpr int TOUGH_INDEX={skills.INDEX['toughness']};",
            arena.tables(),
            code("agent.cuh").split("// Whole warp")[0],
            *(code(h) for h in arena.HEADERS),
            code(arena.SOURCE).split("D void collect(")[0],
            PROBE,
        )
    )


def run_probe():
    gpu = Cuda()
    try:
        gpu.build(source(), ["-DREST_HP=96", "-DCAST_HP=80"])
        arena.upload(gpu)
        shape = (LANES, ROWS, arena.TRACE_WORDS)
        sizes = (LANES * COLS * 4, int(np.prod(shape)) * 8, 2 * arena.LIMIT * LANES * 4)
        args = [gpu.alloc(size) for size in sizes]
        pick = gpu.prepare("check_hero", 1, LANES, *args)

        def sample():
            for ptr, size in zip(args, sizes, strict=True):
                gpu.clear(ptr, size)
            pick()
            return (
                gpu.download(args[0], (LANES, COLS)),
                gpu.download(args[1], shape, np.uint64),
                gpu.download(args[2], (2 * arena.LIMIT, LANES), np.uint32),
            )

        first = sample()
        for old, again in zip(first, sample(), strict=True):
            np.testing.assert_array_equal(old, again)
        gpu.clear(args[0], sizes[0])
        gpu.prepare("check_effects", 1, LANES, args[0])()
        effects = gpu.download(args[0], (LANES, COLS))
        print("CUDA replay identical across two launches", gpu.name, gpu.build_id, flush=True)
        return *first, effects
    finally:
        gpu.close()


def verify(data):
    summary, traces, paths, effects = data
    mask = arena.action_mask()
    spec = board.ACADEMY.skills
    first = set()
    for lane, v in enumerate(summary):
        assert tuple(v[:6]) == (3, spec.initial, 0, 5, 47, 49)
        assert tuple(v[6:12]) == (3, 3, spec.initial, 0, 51, 2)
        assert v[12] == 3 + bool(v[13] & skills.bit("leadership"))
        assert tuple(v[16:20]) == (14, 16, 14, 14)
        assert tuple(v[29:31]) == (arena.LIMIT, 2)
        rows = traces[lane, : v[28]]
        tokens = paths[:14, lane]
        states, actions = np.divmod(tokens & ((1 << 20) - 1), 9)
        assert np.all(mask[states, actions]) and np.all(actions > 0)
        pairs = paths[arena.LIMIT : arena.LIMIT + 14, lane]
        children, selected = np.divmod(pairs, 9)
        assert np.all(mask[children, selected])
        steps = rows[(rows[:, 0] & 255) == 24]
        np.testing.assert_array_equal(steps[:, 6], pairs)
        np.testing.assert_array_equal(steps[:, 5] & 0xFFFFFFFF, states)
        np.testing.assert_array_equal(steps[:, 5] >> 32, actions)

        def probabilities(q):
            return mask[q] / mask[q].sum(axis=-1, keepdims=True)

        raw = dict(
            rows=rows,
            moves=tokens.copy(),
            probs=probabilities(states),
            factors={int(i): probabilities(i).tolist() for i in children},
        )
        events, choices, _, timeline = replay.decode(raw)
        replay.recorded_rewards(events, choices, {"map": 14, "battle": 0})
        picks = [row for row in timeline if "skill" in row]
        assert [row["level"] for row in picks] == list(range(2, 16))
        assert [events[row["frame"]][3] for row in picks] == [2, *range(2, 15)]
        known, ranks = spec.initial, 0
        for row in picks:
            assert row["offered"] == skills.keys(spec.offers(row["level"], known, ranks))
            assert row["skill"] in row["offered"]
            known |= skills.bit(row["skill"])
            ranks += int(row["skill"] == "leadership")
            assert row["leadership"] == ranks and row["known"] == skills.keys(known)
        first.add(picks[0]["skill"])
        assert (v[14] & 0xFFFFFF) == known and v[15] == 3 + ranks
        assert tuple(v[20:25]) == (
            3 * bool(known & 1),
            2 * bool(known & 1),
            4 * bool(known & 4),
            8 * bool(known & 2),
            5,
        )
        assert v[25] == (252 if known & skills.bit("toughness") else 210)
        assert v[26] == events[-1][5] and v[27] == picks[-1]["sight"]
    assert first == set(skills.keys(spec.offers(2, spec.initial, 0)))
    print("All level-2 choices observed, 448 level decisions and replay masks OK", flush=True)

    for lane, v in enumerate(effects):
        assert tuple(v[:8]) == (0, 1, 1, 2, 42, 51, 1, 1)  # vision, forest, pathfinding
        assert tuple(v[8:10]) == (1 - lane % 2, lane % 2)  # scenario thief
        assert tuple(v[10:16]) == (108, 98, 124, 19, 44, 21)  # toughness, tonic and regeneration
        assert tuple(v[16:24]) == (124, 20, 96, 90, 50, 0, 25, 100)  # hero vs squire
        assert tuple(v[24:27]) == (1, 10, 2)  # weapon master
        assert tuple(v[27:32]) == (4, 0, 0, 4, 1)  # four wards, each consumed once
        assert (v[32] == 2 and v[33] in (7, 8)) or (v[32] == v[33] == 0)  # hit or miss
        assert tuple(v[34:42]) == (50, 0, 20, 124, 0, 4, 20, 124)  # transformation and slot exchange
        assert tuple(v[42:52]) == (0, 0, 1, 0, 0, 1, 0, 1, 3, 2)  # separate lore, tome and price
        assert tuple(v[52:60]) == (0, 100, 60, 89, 44, 3, 0, 205)  # rank 15 without skills
    assert np.any(effects[:, 32] == 2)
    print("Combat, march, gear, scouting and event effects OK", flush=True)


def frozen_rollouts(magic):
    """Match the two production paths under one fixed policy, without learning."""
    import ctypes
    import train
    from cuda_driver import I, U

    arena.configure_mission(
        "mizrael",
        300,
        6200,
        33,
        "menus",
        "legions",
        magic=magic,
        hero="counselor",
        lord="guildmaster",
        gate_stats=True,
        equipment=magic,
    )
    gpu = Cuda()
    try:
        gpu.build(train.cuda_source(arena), ["-DREST_HP=96", "-DCAST_HP=80"])
        arena.upload(gpu)
        counters = train.COUNTERS + arena.EXTRA_COUNTERS
        masks = arena.action_mask()
        # A purely random march usually dies before earning a single level.
        # Favour the compass, patrols, recruitment and attacks in this fixture.
        # Skill and spell distributions stay uniform over their legal masks.
        weights = masks.astype(np.float64)
        weights[: arena.GOAL, 0] *= 45
        weights[arena.GOAL : arena.LANDMARK, [0, 8]] *= [25, 28]
        weights[arena.LANDMARK : arena.FIELD, 8] *= 100
        weights[arena.SPECIAL : arena.DURATION, 0] *= 80
        weights[arena.TRAINER : arena.BUILD, 3] *= 50
        weights[arena.FIELD : arena.SLOT, [1, 2, 4, 7]] *= [8, 6, 12, 60]
        weights[arena.HIRE : arena.TONIC, 0] *= 10
        weights[arena.NAV : arena.EQUIP, :6] *= 100
        weights[arena.CIVIC : arena.TRAINER, 0] *= 12
        weights[arena.BUILD : arena.CAPITAL, 0] *= 12
        probs = weights / weights.sum(axis=1, keepdims=True)
        distribution = gpu.upload(np.ascontiguousarray(probs.cumsum(axis=1)[:, :8], dtype=np.float32))
        episodes, limit = 512, 800
        gpu.upload_global("mission_settings", np.array([33, 75, limit], np.uint32))
        extra = arena.joint_capacity(limit)
        out = gpu.alloc(len(counters) * 8)
        path = gpu.alloc((limit + extra) * episodes * 4)
        moments = gpu.alloc(12 + 12 * extra * episodes)
        stats = gpu.alloc(arena.STATES * 9 * 12)
        values = gpu.alloc(arena.STATES * 4)
        gpu.prepare("sample", episodes // LANES, LANES, distribution, values, out, U(0), U(42), I(0))()
        counts = gpu.download(out, len(counters), np.uint64)
        measurements = train.metrics(counts, episodes, arena=arena)
        gpu.clear(out, len(counters) * 8)
        gpu.prepare(
            "roll",
            episodes // LANES,
            LANES,
            distribution,
            values,
            path,
            stats,
            moments,
            out,
            U(0),
            U(42),
            ctypes.c_float(0.99),
            ctypes.c_float(0.95),
        )()
        np.testing.assert_array_equal(gpu.download(out, len(counters), np.uint64), counts)
        steps, _, pairs = map(int, gpu.download(moments, 3, np.uint32))
        n = measurements["totals"]["skill_picks"]
        assert steps == measurements["steps"] and n > 0
        assert pairs == n + measurements["totals"].get("cast_steps", 0)
        assert pairs <= extra * episodes
        samples = gpu.download(moments, (1 + pairs, 3))[1:]
        root, action = np.divmod(samples[:, 0], 9)
        leaf, pick = np.divmod(samples[:, 1], 9)
        assert np.all(masks[root, action]) and np.all(masks[leaf[action > 0], pick[action > 0]])
        hero = root >= arena.SKILLS.root
        assert np.sum(hero) == n and np.all(action[hero] > 0)
        assert np.all((leaf[hero] - arena.SKILLS.root) // 1024 == action[hero])
        assert np.all(leaf[~hero] < arena.SKILLS.root)
        print(
            f"Frozen policy, magic={magic}, {episodes} episodes, {steps} actions, "
            f"{n} skill picks, {pairs - n} spell decisions. Counters and factors OK",
            flush=True,
        )
    finally:
        gpu.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", action="store_true", help="Check both fixed-policy production paths too")
    args = parser.parse_args()
    check_catalogue()
    configure()
    verify(run_probe())
    if args.rollouts:
        frozen_rollouts(True)
        frozen_rollouts(False)
