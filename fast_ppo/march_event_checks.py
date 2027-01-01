"""Opt-in local CUDA regression for the Mizrael pass. No optimizer or learner."""

import argparse
from pathlib import Path

import numpy as np

from cuda_driver import Cuda, DEV, I, U
import replay80
import train
import march as arena
import march_map as board
import export_march as replay

ROOT = Path(__file__).parent
LANES = 32
LOG_LIMIT = replay80.MAX_ROWS
MOMENTS = (14, 15, 29, 30)
# Use ordinary night, movement, contact, battle, victory and replay functions.
# Inject positions and a party for the fight to avoid training a policy just
# to reach an exact tile on a particular date. Lanes run independent episodes.
PROBE = r"""
D int step_probe(Party &p,Episode &ep,Random &r,int &mp,int to) {
    int from=ep.pos, contact=enter_tile(p,ep,to,mp);
    EVENT(15,to>from?4:3,mp);
    event_changed(p,ep,r,mp,from);
    return contact;
}

EXPORT void check_pass(int *out,u64 *trace,u32 *path,unsigned char *owners) {
    int lane_id=threadIdx.x;
    int *v=out+lane_id*40;
    Agent agent{nullptr,nullptr,2,path+lane_id,32};
    Random r(lane_id,42);
    Party p;
    Episode ep;
    ep.trace=trace+lane_id*LOG_LIMIT*TRACE_WORDS;
    int mp=p.moves(),g=ev_group[0],pass=14*EV_WIDTH+38;
    bool occupy=lane_id&1, city=lane_id&2, visit=!(lane_id&4);
    event_init(ep);
    EVENT(0);
    event_day(p,ep,r,mp);
    v[0]=ep.remaining.has(g) || ep.story.killed(g) || ep.story.fired || ep.pos!=HOME || p.load;
    v[1]=p.count(1);v[2]=p.count(3);
    int snapshot=0;
    for(int day=2;day<=30;day++) {
        night<false>(p,agent,r,ep,mp);
        if(city && day==10) {
            victory(CITY_FIRST,CITY_FIRST,ep,p,mp);
            EVENT(16,CITY_FIRST,1);
            victory(CITY_FIRST,CAMPS,ep,p,mp);
            EVENT(16,CAMPS,1);
        }
        if(day==15 && visit) {
            ep.pos=pass-1;
            step_probe(p,ep,r,mp,pass);
            step_probe(p,ep,r,mp,pass-1);
            step_probe(p,ep,r,mp,pass);
        }
        if(day==29 && (!occupy || !visit)) ep.pos=pass-2;
        if(day==14 || day==15 || day==29 || day==30) {
            int q=3+snapshot*5;
            v[q]=ep.land.stage;
            v[q+1]=ep.remaining.has(g);
            v[q+2]=ep.story.pos[0];
            v[q+3]=march_zone(ep,pass-1)==g;
            // Decode the actual relative mask seen by a flying leader.
            int at=pass-1;
            u32 view=field[9*ep.land.stage*FIELD_STRIDE+MIZRAEL*NCELLS+at];
            for(int j=0;j<8;j++) if(delta[rotate_action[8*((view>>13)&7)+j]]==1)
                v[q+4]=bool((1|((view&127)<<1))&bit(j));
            for(int k=0;k<NCELLS;k++)
                owners[(lane_id*4+snapshot)*NCELLS+k]=ep.land.owner(k);
            snapshot++;
        }
    }
    v[23]=ep.m[M_event_count];v[24]=ep.m[M_event_spawns];
    v[25]=ep.m[M_event_potions];v[26]=ep.m[M_event_mountains];
    v[27]=p.count(1)-v[1];v[28]=p.count(3)-v[2];
    v[29]=ep.m[M_event_blocked];
    int to=ep.story.pos[0];
    if(to<0) return;
    ep.pos=to-2;
    v[30]=step_probe(p,ep,r,mp,to-1);
    // Two Hell Knights and a Modeus provide a reproducible winning fixture;
    // a solo Counselor exercises defeat and retreat paths.
    if(!(lane_id&8)) {
        int knight=FIXTURE_KNIGHT, mage=FIXTURE_MAGE;
        p.place(0,knight,unit_hp[knight]);
        p.place(1,knight,unit_hp[knight]);
        p.place(4,mage,unit_hp[mage]);
        p.load=3;
    }
    int result=battle<true>(g,p,agent,r,ep);
    int previous=ep.victories;
    if(result==1) victory(g,g,ep,p,mp);
    EVENT(16,g,result);
    if(agent.size) agent.path[(agent.size-1)*32]=agent.last;
    v[31]=result;v[32]=ep.victories-previous;v[33]=ep.story.killed(g);
    v[34]=ep.remaining.has(g);v[35]=march_zone(ep,to)==g;
    v[36]=ep.m[M_event_defeated];v[37]=ep.m[M_event_count];
    v[38]=ep.written;v[39]=agent.size;
}
"""


def source():
    def code(name):
        return arena.policy_source((ROOT / name).read_text(encoding="utf-8"))

    return "\n".join(
        (
            "#define RECORD_MARCH 1",
            f"constexpr int LOG_LIMIT={LOG_LIMIT};",
            f"constexpr int FIXTURE_KNIGHT={board.NUM[166]}, FIXTURE_MAGE={board.NUM[172]};",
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
        print("Compiling pass probe on", gpu.name, flush=True)
        gpu.build(source(), ["-DREST_HP=96", "-DCAST_HP=80"])
        arena.upload(gpu)
        # Reserve the same row limit as Episode.record(). Read back only the
        # used prefix of each lane so that long fights cannot cross into a peer.
        stride = LOG_LIMIT * arena.TRACE_WORDS * 8
        sizes = (LANES * 40 * 4, LANES * stride, arena.LIMIT * 2 * LANES * 4, LANES * len(MOMENTS) * board.N)
        ptrs = [gpu.alloc(size) for size in sizes]
        check = gpu.prepare("check_pass", 1, LANES, *ptrs)

        def sample():
            check()
            summary = gpu.download(ptrs[0], (LANES, 40))
            used = int(summary[:, 38].max())
            assert 0 < used < LOG_LIMIT
            traces = np.stack(
                [
                    gpu.download(DEV(ptrs[1].value + i * stride), (used, arena.TRACE_WORDS), np.uint64)
                    for i in range(LANES)
                ]
            )
            paths = gpu.download(ptrs[2], (arena.LIMIT * 2, LANES), np.uint32)
            owners = gpu.download(ptrs[3], (LANES, len(MOMENTS), board.N), np.uint8)
            return summary, traces, paths, owners

        result = sample()
        for size, ptr in zip(sizes, ptrs, strict=True):
            gpu.clear(ptr, size)
        for expected, actual in zip(result, sample(), strict=True):
            np.testing.assert_array_equal(actual, expected)
        print("CUDA replay identical across two launches", gpu.build_id, flush=True)
        return result
    finally:
        gpu.close()


def verify(data):
    summary, trace, paths, owners = data
    guard = arena.EVENTS.stack_ids["pass_guard"]
    passed = board.cell((14, 38))
    for stage, count in ((0, 269), (1, 265)):
        assert len(board.walls(stage)) == count
    assert board.walls() - board.walls(1) == arena.EVENTS.zones["pass"]
    assert board.SQUADS[guard] == (3, 7, 12)
    assert np.any(summary[:, 31] == 1), summary[:, 31]
    for lane, row in enumerate(summary):
        visit = not lane & 4
        alternate = bool(lane & 1 and visit)
        assert not row[0], (lane, row)
        for i, day in enumerate(MOMENTS):
            active = day >= 30
            pos = passed + board.WIDTH * alternate if active else -1
            np.testing.assert_array_equal(
                row[3 + i * 5 : 8 + i * 5], [day >= 15, active, pos, active, day >= 15]
            )
        n = 2 + visit
        np.testing.assert_array_equal(row[23:31], [n, 1, 2 * visit, 4, visit, visit, 0, guard])
        victory = row[31] == 1
        np.testing.assert_array_equal(row[32:38], [victory, victory, not victory, not victory, victory, n])
        written, steps = map(int, row[38:])
        assert 0 < written < LOG_LIMIT
        rows = trace[lane, :written]
        raw = dict(rows=rows, moves=paths[:steps, lane].copy(), probs=np.zeros((steps, 9)), factors={})
        events, choices, _, timeline = replay.decode(raw)
        assert len(choices) == steps
        triggered = [(e[1], e[3]) for e in events if e[0] == 51]
        assert triggered == ([(0, 15), (2, 15), (1, 30)] if visit else [(0, 15), (1, 30)])
        assert any(e[0] == 9 and e[1] == guard for e in events)
        assert events[-1][:3] == [16, guard, int(row[31])]
        assert events[-1][7] == int(victory) + 2 * bool(lane & 2)
        cells = np.zeros(board.N, np.uint8)
        for t in timeline:
            e = events[t["frame"]]
            cells[t["removed"] + t["foreign_removed"]] = 0
            cells[t["added"]] = 1
            cells[t["foreign_added"]] = 2
            if e[0] == 7 and e[3] in MOMENTS:
                np.testing.assert_array_equal(cells, owners[lane, MOMENTS.index(e[3])])
    print(
        "PASS days 14/15/29/30, entry, re-entry, occupied spawn, contact, land with/without city, reset and replay"
    )
    print(
        "Scripted combat results",
        {int(i): int(n) for i, n in zip(*np.unique(summary[:, 31], return_counts=True), strict=True)},
    )


def verify_clock():
    """Run the actual sample kernel with a fixed policy that stays at home."""
    gpu = Cuda()
    try:
        gpu.build(train.cuda_source(arena), ["-DREST_HP=96", "-DCAST_HP=80"])
        arena.upload(gpu)
        legal = arena.action_mask()
        policy = np.argmax(legal, axis=1).astype(np.int32)
        policy[: arena.GOAL] = np.where(legal[: arena.GOAL, 8], 8, policy[: arena.GOAL])
        best = gpu.upload(policy)
        counters = train.COUNTERS + arena.EXTRA_COUNTERS
        out = gpu.alloc(8 * len(counters))
        check = gpu.prepare("sample", 1, LANES, best, best, out, U(0), U(42), I(1))
        for day in MOMENTS:
            limits = np.array([arena.MIN_WINS, day, arena.LIMIT], np.uint32)
            gpu.upload_global("mission_settings", limits)
            gpu.clear(out, 8 * len(counters))
            check()
            counts = gpu.download(out, len(counters), np.uint64)
            result = train.metrics(counts, LANES, arena=arena)
            stats = result["events"]
            assert result["nights"] == day
            assert stats["triggers"] == {
                "open_pass": int(day >= 15),
                "guard_arrives": int(day >= 30),
                "pass_cache": 0,
            }
            assert stats["blocked"] == 0 and stats["removed_mountains"] == 4 * (day >= 15)
            assert stats["spawns"] == int(day >= 30)
            print("PASS end of day", day, stats["triggers"])
    finally:
        gpu.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--play-loop", action="store_true", help="Also check the production clock and counters"
    )
    args = parser.parse_args()
    arena.configure_mission(
        "mizrael",
        300,
        6200,
        33,
        "menus",
        "legions",
        magic=True,
        hero="counselor",
        lord="guildmaster",
        gate_stats=True,
        equipment=True,
    )
    verify(run_probe())
    if args.play_loop:
        verify_clock()


if __name__ == "__main__":
    main()
