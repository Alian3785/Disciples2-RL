"""Masked S106 specialist on the native CUDA March campaign simulator."""
from pathlib import Path
import numpy as np
import march as m
from cuda_driver import Cuda, DEV, U, I, S
import saga_replay as sr

HERE = Path(__file__).resolve().parent
WIDTH, NSTAT = 96, 66
FIELDS = sr.FIELDS + ("fallback", "waypoint", "pos", *(f"unit_{i}" for i in range(6)),
                      "ranks", "armor", "learned", "mana", "curses", "bark_left", "doses",
                      "buffs", "dragon_pos", "escort", "life_mana", "death_mana", "rune_mana", "tonics")
OPTS = ("-DREST_HP=96", "-DCAST_HP=80", "--diag-suppress=177", "--ptxas-options=-O1")


def config():
    b = sr.config(7, None)
    if (b.HOME != (12,16) or b.PLACES[b.CONTROL[0]] != b.HOME or b.CARRY !=
            dict(mission=0,level=1,skill_mask=1,items=[]) or m.PLANTERS != "none"):
        raise ValueError("S106 requires a fresh Duke at the capital and the default planter mode")
    # Use the same legal rows and menu callbacks as the standard guide in S143.
    # No contextual softmax for navigation. The specialist chooses a legal move.
    m.CONTEXT_ROUTES = False
    return b


def program():
    def read(name):
        return (HERE/name).read_text(encoding="utf-8")
    sim = [read("agent.cuh"), read("wild_guide.cuh")]
    sim.extend(read(f) for f in m.HEADERS if f != "saga_checks.cuh")
    sim.append(read(m.SOURCE).split("EXPORT void saga_eval(")[0])
    sim.extend(map(read, ("prince_battle.cuh", "prince_party.cuh", "prince_route.cuh")))
    # Keep the trailing separator in the signed program used by S106 replays.
    code = m.policy_source("\n".join(sim) + "\n", wild_guide=True)
    # Large functions forced inline into every turn substantially increase
    # NVRTC setup time. Share them between all callers in this inference build.
    code = code.replace("#define D __device__ __forceinline__", "#define D __device__ inline")
    return m.tables()+"\n#define WILD_GUIDE 1\n"+code


class Engine:
    def __init__(self, capacity=4096):
        self.board = config()
        self.capacity = capacity
        self.gpu = gpu = Cuda()
        self.source = program()
        self.signature = m.signature(self.source)
        print("CUDA", gpu.name, "building", self.signature[:16], flush=True)
        gpu.call("cuCtxSetLimit",0,S(65536))
        gpu.build(self.source, OPTS)
        m.upload(gpu)
        self.x = gpu.alloc(capacity*WIDTH*4)
        self.out = gpu.alloc(capacity*NSTAT*4)
        self.trace = gpu.alloc(131072*m.TRACE_WORDS*8)
        print("ready",gpu.build_id,flush=True)

    def simulate(self, pop, seed, repeats=1, offset=0, record=False):
        pop = np.atleast_2d(np.asarray(pop,np.int32))
        n = len(pop)*repeats
        if not (pop.shape[1]==WIDTH and 0<n<=self.capacity and (not record or n==1)):
            raise ValueError((pop.shape,n))
        gpu = self.gpu
        gpu.upload(pop,self.x)
        if record:
            gpu.clear(self.trace,131072*m.TRACE_WORDS*8)
        kernel = gpu.prepare("prince_games",(n+31)//32,32,self.x,self.out,
                             self.trace if record else DEV(0),U(offset),U(seed),I(n),I(repeats))
        kernel()
        out = gpu.download(self.out,(n,NSTAT))
        if (out[:,24:26].any() or out[:,43].any() or (out[:,1]==0).any() or
                (out[:,3]>m.LIMIT).any() or (out[:,2]>m.MAX_DAYS).any() or
                not np.array_equal(out[:,0],out[:,1]==7)):
            raise RuntimeError(f"Bad campaign outcome: {out[:,[0,1,2,3,24,25,43]].max(0)}")
        if not record:
            return out
        nrows = int(out[0,42])
        if nrows>=131072:
            raise RuntimeError("Truncated trace")
        tape = gpu.download(self.trace,(nrows,m.TRACE_WORDS),np.uint64)
        sr.verify_start(self.board,tape)
        sr.opening_choices(self.board,tape)
        if (int(tape[0,0])>>20)&16383 != self.board.cell(self.board.HOME):
            raise RuntimeError("Duke not at the capital")
        decisions = tape[(tape[:,0]&255)==24]
        if len(decisions)!=out[0,3] or not np.array_equal(decisions[:,0]>>34,np.arange(1,len(decisions)+1)):
            raise RuntimeError("Missing action")
        legal = m.inputs()[1]
        for row in decisions:
            s,a = int(row[5])&0xffffffff,int(row[5])>>32
            assert int(legal[s]) & (1<<a)
            if row[6]:
                s,a=divmod(int(row[6]),9)
                assert int(legal[s]) & (1<<a)
        return out[0],tape

    def close(self):
        self.gpu.close()


if __name__=="__main__":
    e=Engine()
    print(e.board.scenario_config())
    e.close()
