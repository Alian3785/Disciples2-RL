"""GPU training on the standalone CUDA arena, no JAX or other ML framework."""
from __future__ import annotations

import os
import sys
import time

# Driver setup can overlap Python/NumPy startup, even on a fresh process.
ENTRY=time.perf_counter()
LAUNCH=float(os.environ.get("FAST_SIX_T0",ENTRY))
if __name__=="__main__" and not {"-h","--help"}.intersection(sys.argv):
    import threading
    from cuda_driver import primary_context
    init_thread=threading.Thread(target=primary_context,args=(0,))
    init_thread.start()

import argparse
import ctypes as C
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from cuda_driver import Cuda, U, I
import scenario as game

if __name__=='__main__' and 'init_thread' in globals():
    init_thread.join()


ROOT = Path(__file__).resolve().parent
COUNTERS = ("map", "battle", "defeated", "wins", "lost", "nights",
            "rests", "enemy_turns", "guards", "survivors", "hp", "rounds")


def metrics(counts, n, elapsed=None, arena=game):
    a = {key:int(x) for key,x in zip(COUNTERS + arena.EXTRA_COUNTERS, counts, strict=True)}
    steps = a["map"]+a["battle"]
    goal=len(arena.SQUADS)
    # The guardian can be the first battle. Without a win at most the
    # other encounters can be completed in either mission.
    minimum = 1 if getattr(arena, "OBJECTIVE", "clear") in ("mizrael", "beast", "the_salty_dungeon") else goal
    scripted = getattr(arena, "EVENTS", None)
    if scripted and getattr(arena, "OBJECTIVE", "") == "clear":
        # Dormant and dismissed stacks do not count as kills.
        minimum = goal - len(scripted.mobile)
    ordinary = a["wins"] - a.get("event_wins", 0)
    # A scenario may finish or start a battle before the first map decision.
    first_move = 0 if scripted and scripted.flags & {"EVENT_ENDINGS","EVENT_BATTLES","EVENT_HERO_SPELL"} else n
    maximum=(goal-1)*n+a["wins"]
    if getattr(arena,"OBJECTIVE","") in getattr(arena,"SAGA",()):
        # A delivery can win without a battle. Recaptured settlements have a
        # new garrison and can therefore be defeated more than once.
        minimum=0
        first_move=0
        maximum=steps+a["ai_captures"]+n*goal
    if getattr(arena,"OBJECTIVE","")=="the_broken_seal":
        # The neutral event spell may finish an already wounded Gymner.
        # The Clans can summon a fresh Rukh on later days.
        minimum=1
        ordinary-=a["ritual_kill"]
        maximum=arena.board.ORIGINAL*n+n+a["clans_spells"]
    if getattr(arena,"OBJECTIVE","")=="wild_mountains":
        # Recurring templates can be killed several times, but a dormant
        # stack cannot count as a victory without a corresponding spawn.
        minimum=1
        maximum=arena.board.DORMANT[0]*n+a["spawned"]
    if not (minimum*ordinary <= a["defeated"] <= maximum
            and a["wins"]+a["lost"]<=n
            and first_move<=a["map"]<=n*arena.MAX_MAP_STEPS and a["battle"]<=n*arena.MAX_BATTLE_STEPS):
        raise RuntimeError(f"Invalid training counters {n} {a}")
    m = dict(episodes=n, goal=goal, steps=steps, win_rate=a["wins"]/n,
             loss_rate=a["lost"]/n, timeout_rate=1-(a["wins"]+a["lost"])/n,
             fights_won=a["defeated"]/n, map_steps=a["map"]/n, battle_steps=a["battle"]/n,
             manual_rests=a["rests"]/n, nights=a["nights"]/n, survivors=a["survivors"]/n,
             mean_hp=a["hp"]/n, totals=a)
    if arena.EXTRA_COUNTERS:
        m.update(arena.extra_metrics(a,n))
    if elapsed is not None:
        m.update(seconds=elapsed, steps_per_second=steps/elapsed,
                 map_steps_per_second=a["map"]/elapsed, episodes_per_second=n/elapsed)
    return m


def describe(name, m):
    speed = f"  {m['steps_per_second']/1e6:8.2f} M/s ({m['seconds']:.3f}s)" if 'seconds' in m else ""
    extras=(f"  buildings={m['houses']:.2f}  promotions={m['upgrades']:.2f}  "
            f"dragon={100*m['beat_dragon']:.1f}%" if "houses" in m else "")
    print(f"{name:>12s}{speed}  clear={m['win_rate']*100:6.2f}%  "
          f"wins={m['fights_won']:.3f}/{m['goal']}  death={m['loss_rate']*100:5.2f}%  "
          f"actions={m['map_steps']:.1f}+{m['battle_steps']:.1f}  "
          f"rest={m['manual_rests']:.2f}  survivors={m['survivors']:.2f}{extras}")


def arena_for(par):
    if par.arena=="march":
        import march
        return march
    if par.arena=="frontier":
        import frontier
        return frontier
    if par.arena=="expedition":
        import expedition
        return expedition
    return game


class Run:
    def __init__(self, par, arena=None, *, extra_cuda=""):
        arena=arena or arena_for(par)
        self.arena = arena
        self.par = par
        self.counters = COUNTERS + arena.EXTRA_COUNTERS
        self.counter_bytes = len(self.counters)*8
        self.gpu = gpu = Cuda()
        source = cuda_source(arena) + extra_cuda
        gpu.build(source, [f"-DREST_HP={par.rest_hp}",f"-DCAST_HP={par.cast_hp}"])
        if hasattr(arena, "upload"):
            arena.upload(gpu)
        s = arena.STATES
        h = 32
        self.features = x = gpu.upload(arena.features())
        self.banks = getattr(arena,"BANKS",1)
        size = self.banks*(32+16)*h*4
        self.weights = w = gpu.alloc(size)
        self.grad = dw = gpu.alloc(size)
        self.m = gpu.alloc(size)
        self.v = gpu.alloc(size)
        self.dist = gpu.alloc(s*32)
        self.greedy = gpu.alloc(s*4)
        self.old = gpu.alloc(s*9*4)
        self.last_old = gpu.alloc(s*9*4)
        self.values = gpu.alloc(s*4)
        self.raw = raw = gpu.alloc(s*16*4)
        self.active = gpu.alloc((self.banks+s)*4)
        self.stat_bytes = s*9*12
        self.stats = gpu.alloc(self.stat_bytes)
        self.joint_policy = hasattr(arena,"joint_capacity")
        max_len = getattr(arena,"LIMIT",arena.MAX_MAP_STEPS + arena.MAX_BATTLE_STEPS)
        self.moment_bytes = 12 if self.joint_policy else 8
        # Skill-only runs need at most fourteen auxiliary triplets per episode.
        extra = arena.joint_capacity(max_len) if self.joint_policy else 0
        joint_bytes = par.batch*extra*12
        self.moments = gpu.alloc(self.moment_bytes+joint_bytes,clear=False)
        self.counts = gpu.alloc(self.counter_bytes)
        rewards = arena.reward_capacity(max_len) if hasattr(arena,"reward_capacity") else 0
        path_bytes = (max_len+extra+rewards)*4 if self.joint_policy else max_len*arena.PATH_BYTES
        self.path = gpu.alloc(par.batch*path_bytes,clear=False)
        self.index = U(0)
        self.seed = U(par.seed)
        self.eval_mode = I(0)
        self.rate = C.c_float(par.lr)
        self.entropy = C.c_float(par.entropy)
        self.step = I(0)
        self.nav_policy = getattr(arena,"CONTEXT_ROUTES",False)
        if self.nav_policy:
            # At most one contextual choice per decision. Allocate once,
            # retaining only the visited contexts across the PPO epochs.
            rows=gpu.alloc(par.batch*max_len*52,clear=False)
            self.nav_reset=gpu.prepare("nav_reset",1,1,rows)
            self.nav_loss=gpu.prepare("nav_loss",512,128,self.moments,self.stats,dw,
                                      C.c_float(par.clip),self.entropy)
        threads = par.threads
        self.roll = gpu.prepare("roll",par.batch//threads,threads,self.dist,self.values,self.path,
                                self.stats,self.moments,self.counts,self.index,self.seed,
                                C.c_float(par.gamma),C.c_float(par.gae))
        self.archive=None
        if getattr(arena,"OBJECTIVE","") in getattr(arena,"SAGA",()):
            self.winner=gpu.alloc(size)
            self.winner_index=gpu.alloc(4)
            self.archive=gpu.prepare("saga_archive",(size//4+127)//128,128,w,
                                     self.winner,self.winner_index,self.index,U(par.batch),U(size//4))
        self.sample = gpu.prepare("sample",par.control//threads,threads,self.dist,self.greedy,
                                  self.counts,self.index,self.seed,self.eval_mode)
        self.holdout = gpu.prepare("sample",par.holdout//threads,threads,self.dist,self.greedy,
                                  self.counts,self.index,self.seed,self.eval_mode)
        self.infer = gpu.prepare("predict",(s+63)//64,128,x,w,raw,self.old,self.values,self.dist,self.greedy)
        self.select = gpu.prepare("select_active",(s+255)//256,256,self.stats,self.active)
        if self.joint_policy:
            # raw is scratch between two predict calls. Neither old nor values
            # may be overwritten during the epochs of an on-policy batch.
            self.cast_ratios = gpu.prepare("cast_ratios",(s+63)//64,128,x,w,self.active,
                                           self.old,raw,self.stats)
            self.cast_loss = gpu.prepare("cast_loss",512,128,self.moments,raw,self.stats,C.c_float(par.clip))
        self.loss = gpu.prepare("gradient_step",(s+63)//64,128,x,w,self.active,self.old,self.values,
                                self.stats,self.moments,dw,C.c_float(par.clip),self.entropy,C.c_float(par.vf))
        self.adam = gpu.prepare("adam",self.banks,256,w,dw,self.m,self.v,self.rate,self.step,C.c_float(par.grad_clip))
        print(f"{gpu.name} sm_{gpu.sm}  SM={gpu.multiprocessors}  build={gpu.build_id}  "
              f"registers={self.roll.regs} local_bytes={self.roll.local}  PPO {self.banks} x 32x{h}x16")

    def start(self):
        self.seed.value=self.par.seed
        gen=np.random.default_rng(self.par.seed)
        h=32
        layers=[]
        for _ in range(self.banks):
            w1=gen.standard_normal((32,h))*np.sqrt(2/(32+h))
            w2=gen.standard_normal((h,16))*.02/np.sqrt(h)
            w2[:,[9] if self.arena.NAME=="frontier" else [9,14]]*=20
            if getattr(self.par, "uniform_start", False):
                # With a random hidden layer, equal initial logits give uniform
                # play and nonzero gradients for all legal actions.
                w2[:, :9] = 0.
            layers.extend((w1.ravel(),w2.ravel()))
        self.initial=np.concatenate(layers).astype(np.float32)
        if self.nav_policy:
            self.arena.init_route_weights(self.initial)
            if getattr(self.arena,"WILD_DEFENSE",False):
                self.arena.init_defense_weights(self.initial)
        self.gpu.upload(self.initial,self.weights)
        self.gpu.clear(self.m,self.initial.nbytes)
        self.gpu.clear(self.v,self.initial.nbytes)
        self.step.value=0
        self.predict()
        self.gpu.sync()

    def predict(self):
        self.infer()

    def control(self, mode=1, seed=None, *, held=False, first=0):
        self.gpu.clear(self.counts,self.counter_bytes)
        self.index.value=first
        self.seed.value=seed if seed is not None else self.par.seed ^ 0x85e2a29b
        self.eval_mode.value=mode
        kernel,n=(self.holdout,self.par.holdout) if held else (self.sample,self.par.control)
        kernel()
        return metrics(self.gpu.download(self.counts,len(self.counters),np.uint64),n,arena=self.arena)

    def chunk(self,first,updates,entropy,rate):
        self.seed.value=self.par.seed
        self.entropy.value=entropy
        self.rate.value=rate
        self.gpu.clear(self.counts,self.counter_bytes)
        self.gpu.sync()
        clock=time.perf_counter()
        for i in range(first,first+updates):
            self.index.value=i*self.par.batch
            self.gpu.clear(self.stats,self.stat_bytes)
            self.gpu.clear(self.moments,self.moment_bytes)
            self.gpu.clear(self.active,self.banks*4)
            if self.nav_policy:
                self.nav_reset()
            self.roll()
            if self.archive:
                self.archive()
            self.select()
            for epoch in range(self.par.epochs):
                if self.joint_policy:
                    self.cast_ratios()
                    self.cast_loss()
                if self.nav_policy:
                    self.nav_loss()
                self.loss()
                self.step.value+=1
                self.adam()
            if i+1==self.par.updates or (self.par.stop_at and i+1==first+updates):
                self.gpu.call("cuMemcpyDtoDAsync_v2",self.last_old,self.old,C.c_size_t(self.arena.STATES*9*4),None)
            self.infer()
        self.gpu.sync()
        elapsed=time.perf_counter()-clock
        counts=self.gpu.download(self.counts,len(self.counters),np.uint64)
        return metrics(counts,self.par.batch*updates,elapsed,self.arena)

    def save(self,dest):
        w=self.gpu.download(self.weights,self.initial.shape,np.float32)
        if not np.all(np.isfinite(w)) or np.array_equal(w,self.initial):
            raise RuntimeError("PPO did not produce updated finite parameters")
        w=w.reshape(self.banks,-1)
        batch=(self.banks,) if self.banks>1 else ()
        np.savez(dest/"agent.npz",w1=w[:,:1024].reshape(*batch,32,32),
                 w2=w[:,1024:].reshape(*batch,32,16))

    def close(self):
        self.gpu.close()


def cuda_source(arena):
    files = ("agent.cuh", *getattr(arena,"HEADERS",()), arena.SOURCE, "rollout.cu", "ppo.cu", "mlp.cu")
    src = "\n".join((ROOT/f).read_text(encoding="utf-8") for f in files)
    if hasattr(arena, "policy_source"):
        src = arena.policy_source(src)
    return arena.tables()+src


def thresholds(logs,final,levels=(.8,.9)):
    """Two consecutive checks plus a fresh, independent final confirmation."""
    hits={}
    for target in levels:
        hit=None
        if final["win_rate"]>=target:
            for a,b in zip(logs,logs[1:]):
                if min(a["control"]["win_rate"],b["control"]["win_rate"])>=target:
                    hit={k:b[k] for k in ("update","from_launch","from_train","training_seconds","steps")}
                    break
        hits[f"{target:.0%}"]=hit
    return hits


def run(par,arena=None):
    arena=arena or arena_for(par)
    tic=time.perf_counter()
    launch=LAUNCH if __name__=="__main__" else tic
    dest=ROOT/"runs"/par.name if par.name else None
    if dest is not None:
        dest.mkdir(parents=True,exist_ok=False)
    train=Run(par,arena)
    try:
        train.start()
        start_control=train.control(2,held=True)
        describe("random",start_control)
        greedy=train.control()
        describe("untrained",greedy)
        summary=dict(start_utc=datetime.now(timezone.utc).isoformat(),args=vars(par),gpu=train.gpu.name,
                     build=train.gpu.build_id,arena=arena.NAME,random=start_control, initial=greedy)
        if hasattr(arena,"signature"):
            summary["arena_signature"]=arena.signature(cuda_source(arena))
        logs=[]
        start=time.perf_counter()
        summary["setup_seconds"]=start-tic
        summary["launch_to_training_seconds"]=start-launch
        seconds=0.
        steps=0
        for i in range(0,par.updates,par.interval):
            n=min(par.interval,par.updates-i)
            fraction=min(1.,i/(par.updates*.85))
            entropy=par.entropy+(par.final_entropy-par.entropy)*fraction
            rate=par.lr+(par.final_lr-par.lr)*fraction
            m=train.chunk(i,n,entropy,rate)
            control=train.control(first=(len(logs)+1)*par.control)
            now=time.perf_counter()
            steps+=m["steps"]
            seconds+=m["seconds"]
            describe(f"train {i+n}",m)
            describe("greedy",control)
            logs.append(dict(update=i+n,updates=n,entropy=entropy,lr=rate,train=m,control=control,
                             from_train=now-start,from_launch=now-launch,training_seconds=seconds,steps=steps))
            if (par.stop_at and len(logs)>1 and min(control["win_rate"],
                    logs[-2]["control"]["win_rate"])>=par.stop_at
                    and min(m["win_rate"],logs[-2]["train"]["win_rate"])>=par.stop_train):
                break
        wall=time.perf_counter()-start
        counts=[sum(row["train"]["totals"][k] for row in logs) for k in train.counters]
        final=train.control(1,par.seed^0x5794dc23,held=True)
        stochastic=train.control(0,par.seed^0x5794dc23,held=True)
        confirmed=time.perf_counter()
        completed=logs[-1]["update"]
        total=metrics(counts,par.batch*completed,seconds,arena)
        summary.update(updates=completed,early_stop=completed<par.updates)
        summary.update(training=total,final=final,stochastic=stochastic,
                       seconds_per_million=1e6/total["steps_per_second"],
                       elapsed_including_control_seconds=wall,wall_steps_per_second=steps/wall,
                       confirmed_from_launch=confirmed-launch,confirmed_from_train=confirmed-start,
                       thresholds=thresholds(logs,final))
        describe("training",total)
        describe("held out",final)
        describe("sampled",stochastic)
        print(f"Start to held-out confirmation {confirmed-launch:.4f}s, of which "
              f"{confirmed-start:.4f}s from first update, {seconds:.4f}s training")
        if dest:
            train.save(dest)
            from measure import policy_metrics
            summary["last_batch"]=policy_metrics(train)
            with (dest/"curve.jsonl").open("w",encoding="utf-8") as out:
                for row in logs:
                    print(json.dumps(row,ensure_ascii=False),file=out)
            (dest/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        return summary
    finally:
        train.close()


def parse(argv=None,defaults=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arena',choices=['six','expedition','frontier','march'],default='six')
    p.add_argument("--batch",type=int,default=2048,help="parallel complete episodes per PPO iteration")
    p.add_argument("--updates",type=int,default=420)
    p.add_argument("--interval",type=int,default=42)
    p.add_argument("--control",type=int,default=8192)
    p.add_argument("--stop-at",type=float,help="stop after two controls at this win fraction")
    p.add_argument("--stop-train",type=float,default=0.,
                   help="also require two training windows above this fraction when using --stop-at")
    p.add_argument("--holdout",type=int,default=65536)
    p.add_argument("--rest-hp",type=int,default=97)
    p.add_argument("--cast-hp",type=int,default=25)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--gamma",type=float,default=.998)
    p.add_argument("--gae",type=float,default=1.)
    p.add_argument("--clip",type=float,default=.2)
    p.add_argument("--vf",type=float,default=.075)
    p.add_argument("--entropy",type=float,default=.05)
    p.add_argument("--final-entropy",type=float,default=.003)
    p.add_argument("--grad-clip",type=float,default=.5)
    p.add_argument("--lr",type=float,default=.018)
    p.add_argument("--final-lr",type=float,default=.002)
    p.add_argument("--threads",type=int,default=32,choices=[32,64,96,128,192,256,512])
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--name",help="new subdirectory of runs for summary, curve and weights")
    arena_name=p.parse_known_args(argv)[0].arena
    if arena_name in ("frontier","march"):
        p.set_defaults(batch=1024,control=2048,holdout=16384,rest_hp=96,cast_hp=80,
                       updates=1600,interval=80,gamma=.9995,gae=.99,lr=.014,
                       entropy=.035,final_entropy=.001)
    if arena_name=="expedition":
        p.set_defaults(batch=1024,control=2048,holdout=16384,rest_hp=96,cast_hp=80,
                       updates=2400,interval=120,gamma=.999,gae=.995,lr=.014,
                       entropy=.038,final_entropy=.001)
    if defaults:
        p.set_defaults(**defaults)
    par=p.parse_args(argv)
    if par.name and (Path(par.name).name!=par.name or par.name in (".","..")):
        p.error("name should be a directory name, not a path")
    if min(par.batch,par.updates,par.interval,par.control,par.holdout,par.epochs)<1 or any(
            x%par.threads for x in (par.control,par.batch,par.holdout)):
        p.error("positive parameters required, batch and control must be multiples of threads")
    if par.batch>524288 or par.batch*par.updates>=2**32:
        p.error("batch exceeds memory or RNG bound")
    if not (0<=par.seed<2**32 and all(0<=x<=1 for x in (par.gamma,par.gae,par.lr,par.final_lr,par.clip))):
        p.error("check RNG seed, GAE and learning rates")
    windows=(par.updates+par.interval-1)//par.interval
    if par.holdout>2**22 or (windows+1)*par.control>=2**32:
        p.error("holdout or control sample too large")
    arena=arena_for(par)
    if par.batch*getattr(arena,"LIMIT",arena.MAX_MAP_STEPS+arena.MAX_BATTLE_STEPS)*arena.PATH_BYTES>1_500_000_000:
        p.error("trajectory buffer exceeds the 1.5 GB limit")
    max_front,max_rear=(120,45) if par.arena=="six" else (100,100)
    if not (1<=par.rest_hp<=max_front and 1<=par.cast_hp<=max_rear):
        p.error("check HP thresholds")
    if not all(0<=v<100 for v in (par.vf,par.grad_clip,par.entropy,par.final_entropy)):
        p.error("check PPO coefficients")
    if par.stop_at is not None and not 0<par.stop_at<=1:
        p.error("stop-at must be a positive fraction at most one")
    if not 0<=par.stop_train<=1 or (par.stop_train and not par.stop_at):
        p.error("stop-train needs --stop-at and a fraction in [0,1]")
    return par


if __name__=="__main__":
    run(parse())
