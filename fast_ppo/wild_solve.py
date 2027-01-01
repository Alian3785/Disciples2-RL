"""S143 campaign specialist. Use the same episode code for all three stages."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import march as m
import train
from march_screen import PRE

ROOT = Path(__file__).parent.resolve()
CACHE = ROOT / ".cache"
WIDTH = 112
DAYS, LIMIT = 500, 8000
DEFS = ("-DREST_HP=96", "-DCAST_HP=80")
HOST = PRE + r"""
#define HOST_GUIDE 1
#define __ffsll __builtin_ffsll
#define __clz __builtin_clz
#define __noinline__ __attribute__((noinline))
#define __expf __builtin_expf
#define __float_as_uint(x) __builtin_bit_cast(unsigned,float(x))
inline float4 make_float4(float a,float b,float c,float d){return {a,b,c,d};}
inline unsigned atomicAdd(unsigned*p,unsigned a){unsigned b=*p;*p+=a;return b;}
"""


def configure():
    m.configure_mission(m.WILD, DAYS, LIMIT, branch_entropy=12., reward_scale=.025)
    return list(train.COUNTERS + m.EXTRA_COUNTERS) + ["closest", "final_pos", "invalid", "last_foe"]


def source(*, recording=False, ppo=False):
    def read(f):
        return (ROOT / f).read_text(encoding="utf-8")
    sim = [read("agent.cuh").split("// Whole warp")[0], read("wild_guide.cuh")]
    if ppo:
        sim.insert(1, "#define WILD_PPO 1\n" + read("wild_policy.cuh"))
    sim.extend(map(read, m.HEADERS))
    sim.append(read(m.SOURCE).split("D void collect(")[0])
    sim.extend(map(read, ("wild_strategy.cuh", "wild_population.cuh")))
    if ppo:
        sim.append(read("wild_actor.cuh"))
        if not recording:
            sim.append(read("wild_ppo.cu"))
    if recording:
        sim.append(read("wild_record.cuh"))
    return ("#define RECORD_MARCH 1\n" if recording else "") + m.tables() + "\n#define WILD_GUIDE 1\n" + m.policy_source("\n".join(sim), wild_guide=True)


def initial():
    x = np.full(WIDTH, -1, np.int32)
    x[:16] = [77, 32, 90, 5, 3, 1, 850, 48, 650, 2000, 170, 140, 1, 0, 1, 3]
    route = [28, 21, 29, 27, 24, 25, 22, 23, 26, 66, 54, 51, 52]
    x[16:24] = [0, 0, 1, 0, 0, 0, 7, 1]
    x[24:32] = [0, 0, 0, 0, 0, 0, 0, 1]
    x[32:64] = 0
    x[64:64+len(route)] = route
    return x


def genome(values):
    a = np.asarray(values, np.int32)
    if a.ndim!=1 or a.size not in (72,80,96,WIDTH):
        raise ValueError("Unexpected S143 genome size")
    k = a.size-48
    x = initial()
    x[:k],x[-48:] = a[:k],a[-48:]
    return x


class Host:
    def __init__(self, *, recording=False, ppo=False):
        self.names = configure()
        arrays = m.buffers()
        # NVRTC --use_fast_math lowers spell percentages to multiplication
        # by a single-precision reciprocal. Match the CUDA simulation here:
        # e.g. 85/100 and 85*0.01f can round to different initiative rolls.
        sim = source(recording=recording,ppo=ppo).replace("float(amount)/100.f","float(amount)*.01f")
        code = HOST + sim + '\nAPI void *array(int i){switch(i){'
        code += ''.join(f'case {j}: return {name};' for j, name in enumerate(arrays))
        code += 'default:return nullptr;}}'
        tag = hashlib.sha256(code.encode()).hexdigest()[:16]
        lib = CACHE / f"guide-{tag}.dll"
        if not lib.exists():
            cpp = lib.with_suffix('.cpp')
            cpp.write_text(code, encoding="utf-8")
            zig = shutil.which("zig") or CACHE / "cpu-tools/ziglang/zig.exe"
            subprocess.run([zig, "c++", "-target", "x86_64-windows-gnu", "-mcpu=native", "-shared",
                            "-std=c++17", "-O3", "-nostdinc++", "-nostdlib++", "-fno-exceptions",
                            "-fno-rtti", "-Wno-unknown-pragmas", "-Wno-pass-failed", "-o", str(lib), str(cpp)],
                           cwd=CACHE, env={**os.environ, 'ZIG_GLOBAL_CACHE_DIR': str(CACHE/'zig-cache')},
                           check=True)
        self.lib = C.CDLL(str(lib))
        self.lib.array.restype = C.c_void_p
        for i, arr in enumerate(arrays.values()):
            assert arr.flags.c_contiguous
            C.memmove(self.lib.array(i), arr.ctypes.data, arr.nbytes)
        self.lib.screen.argtypes = [C.c_void_p, C.c_int, C.c_uint, C.c_uint, C.c_void_p, C.c_void_p]
        self.lib.screen.restype = None

    def play(self, x, n=1, seed=42, start=0, debug=False):
        x = np.ascontiguousarray(x, dtype=np.int32)
        assert x.shape == (WIDTH,) and n > 0
        out = np.empty((n, len(self.names)), np.int32)
        trace = np.zeros((LIMIT+1, 32), np.int32) if debug else None
        self.lib.screen(x.ctypes.data, n, start, seed, out.ctypes.data,
                        trace.ctypes.data if debug else None)
        if debug:
            return out, trace[:out[-1, 0]+out[-1, 1]]
        return out


class Device:
    def __init__(self, capacity=8192):
        from cuda_driver import Cuda
        self.names = configure()
        self.gpu = gpu = Cuda()
        self.src = source()
        gpu.build(self.src, DEFS)
        m.upload(gpu)
        self.genomes = gpu.alloc(capacity//32*WIDTH*4)
        self.output = gpu.alloc(capacity*len(self.names)*4)
        self.capacity = capacity

    def play(self, population, n, seed, start=0):
        from cuda_driver import I, U
        x = np.ascontiguousarray(population, dtype=np.int32).reshape(-1, WIDTH)
        total = len(x)*n
        assert n % 32 == 0 and 0 < total <= self.capacity
        self.gpu.upload(x, self.genomes)
        self.gpu.prepare("population", total//32, 32, self.genomes, self.output,
                         I(n), U(start), U(seed))()
        return self.gpu.download(self.output, (len(x), n, len(self.names)))


def summary(rows, names):
    d = {k: rows[:, i] for i, k in enumerate(names)}
    keys = "wins lost field_wins neutral_wins garrison_wins hero_levels peak_strength shornhelm_contact shornhelm allemon_killed gumtik_killed capital_losses closest invalid illegal_service".split()
    info = {k:round(float(d[k].mean()), 3) for k in keys}
    info.update(day=round(float(d["nights"].mean()+1), 2), best=int(d["closest"].min()),
                max_duke=int(d["field_wins"].max()), steps=int(d["map"].sum()+d["battle"].sum()),
                defeated=float(d["defeated"].mean()),city_percent=float(100*d["city_episodes"].mean()),
                won=int(d["wins"].sum()),episodes=len(rows),
                duke=float((d["defeated"]-d["garrison_wins"]-d["spell_kills"]-d["summon_wins"]).mean()))
    unique, counts = np.unique(d["last_foe"][d["lost"]>0], return_counts=True)
    info["last"] = sorted(zip(counts.tolist(), unique.tolist()), reverse=True)[:6]
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--genome", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    x = initial() if not args.genome else genome(json.loads(args.genome.read_text())["x"])
    sim = Device(max(args.n, 32)) if args.gpu else Host()
    t = time.perf_counter()
    if args.gpu:
        out = sim.play(x, args.n, args.seed, args.start)[0]
    else:
        out = sim.play(x, args.n, args.seed, args.start)
    print("seconds", round(time.perf_counter()-t, 3), summary(out, sim.names))
    if args.trace:
        if args.gpu:
            sim = Host()
        y, trace = sim.play(x, 1, args.seed, args.start, debug=True)
        np.testing.assert_array_equal(y[0], out[0])
        np.savez(args.trace, trace=trace, out=out, names=sim.names, x=x)


if __name__ == "__main__":
    main()
