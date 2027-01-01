"""Focused CUDA checks for victory healing. No training or saved weights."""

from pathlib import Path

import numpy as np

from cuda_driver import Cuda
import export_march as replay
import march as m


ROOT = Path(__file__).parent
ROWS = 32
LANES = 32
PROBE = r"""
EXPORT void check_healing(int *out,u64 *trace,u32 *path,const int *greedy) {
    int lane_id=threadIdx.x, test=lane_id%11;
    int *v=out+lane_id*16;
    Random r(lane_id,42);
    Agent agent{nullptr,greedy+(test==1?STATES:0),1,path+lane_id,32};
    Episode ep;
    ep.trace=trace+lane_id*32*TRACE_WORDS;
    Party p;
    p.hp.set(1,5);
    p.place(3,MEDIUM,45);
    p.place(4,CLERIC,70);
    if(test==2 || test==7) {
        p.place(3,PATRIARCH,125);
        p.place(4,CLERIC,0);
    }
    if(test==8) p.set_xp(1,unit_threshold[p.id(1)]-1);
    if(test==10) {
        p.place(3,SYLFID,95);
        p.place(4,CLERIC,0);
    }
    EVENT(0);
    int g=(test==4 || test==5 || test==9)?25:0;
    Combat b(g,p);
    b.prepare_map(p,ep,false);
    if(!g) {
        // The last goblin dies to its own DoT in round one. A paralysis,
        // a pending retreat and a curse must not suppress the final heal.
        b.foes=Six{};
        b.foes.set(0,1);
        b.foe_dot.set(0,0,0,1);
        b.share=25;
        b.paralyzed=b.active;
        if(test==0) {
            transform(b,p,3,U_SMALL_IMP);
            b.ally_imp=bit(3);
            b.fleeing=bit(3);
            b.ally_dot.set(0,3,0,45);
        }
        if(test==3) ep.moves=TRAJECTORY-1;
        if(test==6) {
            b.active=bit(1);
            b.escaped=bit(3);
            p.hp.set(4,0);
        }
        if(test==7) b.revived_once=bit(4);
    } else {
        b.active=0;
        b.escaped=p.live();
        b.foes.set(0,50);
        if(test==5) {
            p.hp=Six{};
            b.escaped=0;
            // Priest in slot 3, Cleric in slot 5, opposite their storage order.
            b.ids.set(1,CLERIC);
            b.ids.set(2,MEDIUM);
            b.foes.set(1,75);
            b.foes.set(2,0);
            b.slots=0x3450;
            b.imp=bit(3);
        }
        if(test==9) b.summoned=bit(3);
    }
    int result=fight<true>(b,p,agent,r,ep);
    if(agent.size) path[lane_id+(agent.size-1)*32]=agent.last;
    if(g) ep.set_health(g,b.persistent_hp());
    EVENT(16,g,result);
    v[0]=result;v[1]=ep.tactics;v[2]=ep.enemy_actions;v[3]=ep.init_rounds;
    v[4]=p.life(1);v[5]=p.life(3);v[6]=p.life(4);v[7]=p.exp(4);
    v[8]=ep.m[M_healed_by_units];v[9]=ep.m[M_patriarch_revives];v[10]=ep.m[M_xp];
    v[11]=lane(ep.health(g),0);v[12]=ep.written;v[13]=agent.size;v[14]=p.level();
    v[15]=b.active;
}
"""


def run():
    m.configure_mission("mizrael", 30, 64, 0, "menus", "empire", magic=True, equipment=True)
    ids = m.board.ID
    names = ("medium", "cleric", "patriarch", "sylfid")
    units = ", ".join(f"{key.upper()}={ids[key]}" for key in names)

    def code(name):
        return m.policy_source((ROOT / name).read_text(encoding="utf-8"))

    src = "\n".join((
        "#define RECORD_MARCH 1", f"constexpr int {units};", m.tables(),
        code("agent.cuh").split("// Whole warp")[0], *(code(h) for h in m.HEADERS),
        PROBE,
    ))
    masks = m.action_mask()
    pick = np.tile(masks.argmax(1).astype(np.int32), (2, 1))
    for row in range(m.POST_HEAL, m.POST_HEAL + 384):
        hint, targets = divmod(row - m.POST_HEAL, 64)
        assert list(np.flatnonzero(masks[row])) == [i for i in range(6) if targets & 1 << i] + [7]
        pick[:, row] = (hint if targets & 1 << hint else 7, 7)
    for flags in range(32):
        if flags & 8:
            assert masks[m.NAV + 448 * flags + 65, 6]  # ordinary area attacks
    gpu = Cuda()
    try:
        gpu.build(src, ["-DREST_HP=96", "-DCAST_HP=80", "--diag-suppress=177"])
        m.upload(gpu)
        spec = [((LANES, 16), np.int32), ((LANES, ROWS, m.TRACE_WORDS), np.uint64),
                ((m.LIMIT, LANES), np.uint32)]
        sizes = [int(np.prod(shape)) * dtype().itemsize for shape, dtype in spec]
        args = [gpu.alloc(size) for size in sizes]
        launch = gpu.prepare("check_healing", 1, LANES, *args, gpu.upload(pick))

        def sample():
            for ptr, size in zip(args, sizes, strict=True):
                gpu.clear(ptr, size)
            launch()
            return [gpu.download(ptr, *item) for ptr, item in zip(args, spec, strict=True)]

        data = sample()
        for a, b in zip(data, sample(), strict=True):
            np.testing.assert_array_equal(a, b)
        print(gpu.name, gpu.build_id, "identical traces and PPO paths", flush=True)
    finally:
        gpu.close()
    return data


def verify(summary, traces, paths):
    masks = m.action_mask()
    for lane, v in enumerate(summary):
        test = lane % 11
        rows = traces[lane, :v[12]]
        kinds = rows[:, 0] & 255
        words = paths[:v[13], lane]
        states, actions = np.divmod(words & ((1 << 20) - 1), 9)
        assert v[1] == len(words) == np.sum(kinds == 24)
        assert np.all(masks[states, actions])
        assert np.all((states >= m.POST_HEAL) & (states < m.POST_HEAL + 384))
        if test in (4, 5, 9):
            order = (rows[kinds == 21, 5] & 0xFFFFFFFF).tolist()
            assert order == {4: [3], 5: [3, 1], 9: []}[test]
            assert v[0] == -(test == 5) and v[2] == len(order) and not v[1]
            assert v[11] == {4: 90, 5: 110, 9: 50}[test]
            continue
        assert v[3] == 1
        if test == 3:
            assert v[0] == -2 and v[1] == 1 and not v[10] and v[4] == 30
            continue
        assert v[0] == 1
        if test == 6:
            assert not v[1] and v[4] == 5
            continue
        if test == 10:
            assert v[1] == 1 and v[4] == 60 and v[6] == 0
            continue
        if test in (2, 7):
            assert v[1] == 1
            assert bool(masks[states[0], 4]) == (test == 2)
            assert tuple(v[6:8]) == ((37, 1) if test == 2 else (0, 0))
            assert v[9] == (test == 2)
            continue
        assert (rows[kinds == 11, 5] & 0xFFFFFFFF).tolist() == [3, 4]
        assert v[8] == (0 if test == 1 else 50)
        assert v[6] == (70 if test == 1 else 75)
        assert v[4] == {0: 50, 1: 5, 8: m.board.UNITS[m.board.NEXT_RANK[m.board.ACADEMY.hero]].hp}[test]
        if test == 8:
            assert v[14] == 2 and np.flatnonzero(kinds == 8)[0] > np.flatnonzero(kinds == 11)[-1]
        raw = dict(rows=rows, moves=words, probs=np.eye(9)[actions], factors={})
        events, choices, _, _ = replay.decode(raw)
        replay.recorded_rewards(events, choices, {"map": 0, "battle": 2})
    print("Healing, skip, revival, XP, limits, enemy formation, saved HP and replay OK")


if __name__ == "__main__":
    verify(*run())
