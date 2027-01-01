"""Compare cached territory growth with a full scan on the saga and Simpler Times."""
from pathlib import Path

import numpy as np

from cuda_driver import Cuda
import march
from saga_replay import config


ROOT = Path(__file__).resolve().parent
LANES = 32
DAYS = 96

# Reuse the production call sites with a separate scalar, uncached spread.
# This exercises both the eight-way owner read and the exact quota boundary.
def reference_territory(header):
    source = header[header.index("struct Territory {"):]
    start = source.index("        int at=start+progress.resume(")
    end = source.index("    D void grow(", start)
    source = source[:start] + """        u32 touch=0;
        bool rod=source>=SG_FORTS;
        for(int p=start;p<end && quota;p++) {
            int tile=order[p];
            if(!claim(tile,side,rod)) continue;
            touch|=sg_touch[tile];
            --quota;
        }
        paint_mines(touch,side,rod);
    }
""" + source[end:]
    return source.replace("Territory", "ReferenceTerritory")

CHECK = r"""
EXPORT void compare_land(int *failure,const int *tiles) {
    int lane=threadIdx.x;
    Territory a;
#ifdef BROKEN_SEAL
    Territory b;
    int placed[SALT_MINES]={};
    constexpr int forts=N_TOWNS+2, sides=2;
#else
    ReferenceTerritory b;
    for(int t=0;t<NCELLS;t++) if(a.owner(t)!=sg_owner[t]) {
        failure[lane]=-CHECK_DAYS-1;return;
    }
    constexpr int forts=SG_FORTS, sides=4;
#endif
    for(int day=0;day<CHECK_DAYS;day++) {
        // Reinstall on a different approach, sometimes for the same side.
        // Also keep several rods active so their blocked paths overlap.
        int cycle=day/9,j=(lane+cycle/2)%SALT_MINES;
        int tile=tiles[(cycle&1)*SALT_MINES+j];
        int side=1+(lane+cycle/2+(lane%2)*(cycle&1))%sides;
#ifndef BROKEN_SEAL
        int stage=(day>=CHECK_DAYS/2)*(SG_PHASES-1);
        if(day==CHECK_DAYS/2) a.progress.reset();
#endif
        if(tile>=0 && day%9==0) {
            b.progress.reset();
#ifdef BROKEN_SEAL
            placed[j]=tile;
            a.remove_rods(1<<j);b.remove_rods(1<<j);
            (side==1?a.ours:a.rods)|=1<<j;
            (side==1?b.ours:b.rods)|=1<<j;
            a.rod_order[a.rod_count++]=b.rod_order[b.rod_count++]=j;
            a.grow_rod(tile,side,true);b.grow_rod(tile,side,true);
#else
            if(a.rods&(1u<<j)) {a.remove(j);b.remove(j);}
            a.plant(j,tile,stage,side);b.plant(j,tile,stage,side);
#endif
        }
        for(int f=0;f<forts;f++) {
            int owner=1+(lane+f+day/23)%sides,quota=1+(f+lane)%12;
            b.progress.reset();
#ifdef BROKEN_SEAL
            a.grow(f,quota,owner);b.grow(f,quota,owner);
#else
            a.grow(f,quota,owner,stage);b.grow(f,quota,owner,stage);
#endif
        }
        b.progress.reset();
#ifdef BROKEN_SEAL
        for(int i=0;i<a.rod_count;i++) {
            int k=a.rod_order[i],s=a.ours&(1<<k)?1:2;
            a.grow_rod(placed[k],s,false);b.grow_rod(placed[k],s,false);
        }
        if(a.area!=b.area || a.foreign!=b.foreign || a.mines()!=b.mines() ||
           a.enemy_mines()!=b.enemy_mines()) {failure[lane]=-day-1;return;}
#else
        a.grow_rods(stage);b.grow_rods(stage);
        if(a.rod_mines!=b.rod_mines) {failure[lane]=-day-1;return;}
#endif
        for(int t=0;t<NCELLS;t++) if(a.owner(t)!=b.owner(t)) {
            failure[lane]=1+day*NCELLS+t;return;
        }
        if(day%9==7 && tile>=0 && (j+lane)%2) {
#ifdef BROKEN_SEAL
            a.remove_rods(1<<j);b.remove_rods(1<<j);
#else
            a.remove(j);b.remove(j);
#endif
        }
    }
}
"""


def compare(i):
    if i == 1:
        march.configure_mission(march.SEAL, 100)
        geo = march.board.territory()
        touch = geo["salt_touch"]
        header = "seal_land.cuh"
    else:
        if i in march.SIMPLER_TIMES:
            march.configure_mission(i, 300)
            geo = march.board.geography()
        else:
            geo = config(i, None).geography()
        touch = geo["sg_touch"]
        header = "saga_land.cuh"
    n = len(march.board.MINES)
    tiles = np.full((2, n), -1, np.int32)
    for j in range(n):
        valid = np.flatnonzero((geo["rod_base"][:len(touch)] >= 0) & (touch == 1 << j))
        if len(valid):
            tiles[:, j] = valid[0], valid[-1]
    assert (tiles >= 0).any()
    src = march.tables() + f"""
#define D __device__ __forceinline__
#define EXPORT extern "C" __global__
#define CHECK_DAYS {DAYS}
using u32=unsigned;
using u64=unsigned long long;
"""
    for name in ("rod_land.cuh", header):
        src += (ROOT / name).read_text(encoding="utf-8") + "\n"
    if i != 1:
        src += reference_territory((ROOT / header).read_text(encoding="utf-8"))
    gpu = Cuda()
    try:
        gpu.build(src + CHECK, ["-w"])
        march.upload(gpu)
        result = gpu.alloc(LANES * 4)
        # A negative approach disables all plant/remove operations. Exercise
        # the same capture schedule with only cities and capitals expanding.
        cases = {"forts": np.full_like(tiles, -1), "forts_and_rods": tiles}
        for name, approaches in cases.items():
            gpu.clear(result, LANES * 4)
            gpu.prepare("compare_land", 1, LANES, result, gpu.upload(approaches))()
            failures = gpu.download(result, LANES)
            if failures.any():
                raise AssertionError((i, name, failures.tolist()))
        return len(cases) * LANES * DAYS * len(touch)
    finally:
        gpu.close()


if __name__ == "__main__":
    for mission in range(1, 8):
        print(f"S{99+mission} {compare(mission):,} tile comparisons OK", flush=True)
    # All three objectives use the same land and growth tables.
    print(f"Simpler Times {compare('default'):,} tile comparisons OK", flush=True)
