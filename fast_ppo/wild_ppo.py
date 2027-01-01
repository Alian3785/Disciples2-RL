"""Train an S143 PPO actor over all legal actions, ranked by an evolved heuristic.

No behavior-cloning loss, demonstrations or saved game states. The table is a
linear softmax on one-hot menu/context features with a separate value head.
Only the initial preference and action ranking come from the supplied genome.
"""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from cuda_driver import Cuda, I, U
from wild_evolve import record
from wild_solve import DEFS, DAYS, LIMIT, WIDTH, configure, genome, source, summary

F = C.c_float
ROWS = 52*8*9*9
PARAMS = (ROWS,10)
METER = ("kl","clipped","entropy","mse","adv2","count","joints","off_prior")


def initial_weights(exploration):
    row = np.arange(ROWS)
    family = row//(8*81)
    n = row%9+1
    # Probability of leaving the proposed action. Navigation has many more
    # repeated decisions than research, defense or promotion.
    eps = np.full(ROWS,.00025)
    eps[np.isin(family,[0,9,10,11,12,13,20,25,40,44])] = .00008
    eps[np.isin(family,[3,4,5,6,7,8,19,21,24,27,30,41,42,45,46,47])] = .002
    eps[np.isin(family,[14,15,16,17,18,32,33,34,35,36,37,38,39])] = .001
    eps = np.clip(eps*exploration,.00003,.40)
    gap = np.log((1-eps)*np.maximum(1,n-1)/eps)
    w = np.zeros(PARAMS,np.float32)
    w[:,1:9] = -np.minimum(gap[:,None],12.75)
    return w


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def validate_actor(actor):
    assert actor.dtype==np.uint32 and actor.shape==PARAMS
    cdf = actor[:,:9].copy().view(np.float32)
    probs = np.diff(np.column_stack((np.zeros(ROWS),cdf)),axis=1)
    n = np.arange(ROWS)%9+1
    valid = np.arange(9)[None,:]<n[:,None]
    assert np.isfinite(cdf).all() and (cdf[:,-1]==1).all()
    assert (probs[valid]>0).all() and (probs[~valid]==0).all()
    assert (actor[:,9]<n).all()
    return probs


def stats(y,names):
    d = summary(y,names)
    def col(k):
        return y[:,names.index(k)]
    won = y[:,3]!=0
    d.update(wins=float(won.mean()),cohort=len(y),
             victory_days=np.quantile(col("won_days")[won],[0,.1,.5,.9,1]).tolist() if won.any() else [],
             lost_by_capital=int(col("capital_losses").sum()),
             city_count=int(col("shornhelm").sum()),allemon_count=int(col("allemon_killed").sum()),
             gumtik_count=int(col("gumtik_killed").sum()),
             cap=int((y[:,0]+y[:,1]>=LIMIT).sum()))
    assert not col("invalid").any() and not col("illegal_service").any()
    assert np.all(col("wild_start")) and (col("nights")<=DAYS).all()
    assert (y[:,0]+y[:,1]<=LIMIT).all()
    for k in ("shornhelm","allemon_killed","gumtik_killed"):
        assert col(k)[won].all()
    return d


class Learner:
    def __init__(self,x,capacity,exploration=1.):
        if capacity<32 or capacity%32:
            raise ValueError("Rollout capacity must contain whole warps")
        self.names = configure()
        self.gpu = gpu = Cuda()
        self.capacity = capacity
        code = source(ppo=True)
        self.signature = hashlib.sha256(code.encode()).hexdigest()
        gpu.build(code,DEFS)
        from march import upload
        upload(gpu)
        self.x = genome(x)
        self.strategy = gpu.upload(self.x)
        self.before = gpu.upload(initial_weights(exploration))
        self.current = gpu.upload(initial_weights(exploration))
        self.old = gpu.alloc(ROWS*40)
        self.now = gpu.alloc(ROWS*40)
        self.grad = gpu.alloc(ROWS*44)
        self.m = gpu.alloc(ROWS*40)
        self.v = gpu.alloc(ROWS*40)
        self.meter = gpu.alloc(32)
        self.lengths = gpu.alloc(capacity*4)
        self.output = gpu.alloc(capacity*len(self.names)*4)
        self.path = gpu.alloc(capacity*LIMIT*8)
        self.codes = gpu.alloc(capacity*LIMIT*8)
        self.adv = gpu.alloc(capacity*LIMIT*4)
        self.dist = gpu.prepare("distribution",(ROWS+127)//128,128,self.current,self.now)
        self.dist()
        self.iteration = 0

    def snapshot(self):
        w = self.gpu.download(self.current,PARAMS,np.float32)
        actor = self.gpu.download(self.now,PARAMS,np.uint32)
        assert np.isfinite(w).all()
        validate_actor(actor)
        return w,actor

    def load(self,file):
        with np.load(file,allow_pickle=False) as ckpt:
            if str(ckpt["signature"])!=self.signature or not np.array_equal(ckpt["x"],self.x):
                raise ValueError("Checkpoint does not match the solver")
            if ckpt["weights"].shape!=PARAMS or ckpt["weights"].dtype!=np.float32:
                raise ValueError("Invalid checkpoint")
            self.gpu.upload(ckpt["weights"],self.current)
            self.dist()
            np.testing.assert_array_equal(self.snapshot()[1],ckpt["actor"])

    def save(self,path):
        w,actor = self.snapshot()
        np.savez_compressed(path,weights=w,actor=actor,x=self.x,signature=self.signature)
        return digest(w)

    def simulate(self,n,seed,start=0,mode="sampled",gamma=1.,gae=1.,dense=0.):
        if n>self.capacity or n<32 or n%32:
            raise ValueError("Invalid GPU batch")
        how = dict(train=-1,greedy=1,sampled=0)[mode]
        self.gpu.prepare("guided_games",n//32,32,self.strategy,self.now,self.current,self.path,
                         self.codes,self.adv,self.output,self.lengths,U(start),U(seed),I(how),
                         F(gamma),F(gae),F(dense))()
        return self.gpu.download(self.output,(n,len(self.names)))

    def check(self,n,seed,mode="sampled"):
        return np.concatenate([self.simulate(min(self.capacity,n-i),seed,i,mode)
                               for i in range(0,n,self.capacity)])

    def update(self,y,args,lr):
        gpu = self.gpu
        horizon = int((y[:,0]+y[:,1]).max())
        horizon = (horizon+7)//8*8
        gpu.clear(self.meter,32)
        for src,dst in [(self.current,self.before),(self.now,self.old)]:
            gpu.call("cuMemcpyDtoD_v2",dst,src,C.c_size_t(ROWS*40))
        n = len(y)//args.minibatches
        for epoch in range(args.epochs):
            for batch in range(args.minibatches):
                self.iteration+=1
                bias = (1-.999**self.iteration)**.5/(1-.9**self.iteration)
                offset = n*((batch+epoch)%args.minibatches)
                gpu.prepare("gradient",n*horizon//256,256,self.codes,self.lengths,self.adv,
                            self.old,self.now,self.before,self.current,self.grad,self.meter,
                            F(args.clip),I(offset),I(horizon))()
                gpu.prepare("improve",(ROWS+127)//128,128,self.current,self.m,self.v,self.now,
                            self.grad,self.meter,F(bias),F(lr),F(args.value_lr),F(args.entropy),F(args.nav_rate))()
                self.dist()
        meter = self.gpu.download(self.meter,(8,),np.float32).astype(float)
        assert np.isfinite(meter).all() and meter[5]>0
        # The concatenation counts all decisions. A conditional factor never
        # turns into another environment step or a second reward.
        expected = args.epochs*int(y[:,:2].sum())
        assert abs(meter[5]-expected)<max(1.,expected*1.e-5)
        return {key:float(v) for key,v in zip(METER,meter/meter[5]) if key!="count"}


def test_seed(learner,folder,mode,n,seed):
    y = learner.check(n,seed,mode)
    metrics = stats(y,learner.names)
    wins = np.flatnonzero(y[:,3])
    if len(wins):
        # First win of this frozen policy on the untouched test seeds.
        i = int(wins[0])
        record(folder/(mode+"-win.json"),dict(x=learner.x.tolist(),seed=seed,index=i,mode=mode,
               weights="policy.npz",stats=dict(zip(learner.names,map(int,y[i]))),build=learner.gpu.build_id))
    return metrics


def train(args):
    folder = args.output
    folder.mkdir(parents=True,exist_ok=False)
    expert = json.loads(args.expert.read_text(encoding="utf-8"))
    ready = time.perf_counter()
    learner = Learner(expert["x"],args.batch,args.exploration)
    w0,actor0 = learner.snapshot()
    assert not actor0[:,9].any()
    print("CUDA",learner.gpu.name,learner.gpu.build_id,"ready",round(time.perf_counter()-ready,2),flush=True)
    config = dict(vars(args))
    config.update(expert=str(args.expert),output=str(folder),strategy=learner.x.tolist(),
                  signature=learner.signature,device=learner.gpu.name,days=DAYS,limit=LIMIT,
                  initial_sha=digest(w0),method="PPO ranked categorical, evolved S143 proposal")
    record(folder/"config.json",config)
    start = time.perf_counter()
    total = 0
    training_time = 0.
    best = (-1,-1)
    best_update = 0
    valid_seed = args.seed+500000000
    hist = folder/"curve.jsonl"
    def log(row):
        with hist.open("a",encoding="utf-8") as file:
            print(json.dumps(row),file=file)
    transfer = stats(learner.check(args.validate,valid_seed,"greedy"),learner.names)
    print("transfer",transfer["won"],"/",args.validate,flush=True)
    for it in range(args.updates+1):
        if it:
            check = time.perf_counter()
            lr = args.lr*(1.-.85*(it-1)/max(1,args.updates-1))
            batch = learner.simulate(args.batch,args.seed+it,mode="train",
                                     gamma=args.gamma,gae=args.gae,dense=args.dense)
            if np.any(batch[:,learner.names.index("invalid")]) or np.any(batch[:,learner.names.index("illegal_service")]):
                raise RuntimeError("Strategy attempted an invalid action")
            info = learner.update(batch,args,lr)
            total += int(batch[:,:2].sum())
            training_time += time.perf_counter()-check
            log(dict(phase="train",update=it,steps=total,elapsed=time.perf_counter()-start,lr=lr,
                     sps=total/training_time,wins=float(batch[:,3].mean()),**info))
        if it%args.interval==0 or it==args.updates:
            y = learner.check(args.validate,valid_seed)
            val = stats(y,learner.names)
            greedy = stats(learner.check(args.validate,valid_seed,"greedy"),learner.names) if it else transfer
            # Use validation for both deployment modes. Neither part of
            # this objective sees any of the final test episodes.
            cur = (min(greedy["won"],val["won"]),greedy["won"]+val["won"])
            if it and cur>best:
                best = cur
                best_update = it
                learner.save(folder/"policy.npz")
            if not it:
                prior = val
            w,actor = learner.snapshot()
            log(dict(phase="control",update=it,steps=total,elapsed=time.perf_counter()-start,
                     validation=val,greedy=greedy,changed_modes=int(np.count_nonzero(actor[:,9])),sha=digest(w)))
            print(f"{it} {total/1e6:.1f}M {total/max(.001,training_time)/1e6:.2f}M/s"
                  f" sampled={val['won']}/{args.validate} greedy={greedy['won']} day={val['day']} field={val['field_wins']}"
                  f" peak={best_update} modes={np.count_nonzero(actor[:,9])}",flush=True)
    last = learner.save(folder/"last.npz")
    learner.load(folder/"policy.npz")
    w,actor = learner.snapshot()
    assert not np.array_equal(w[:,:9],w0[:,:9]) and not np.array_equal(w[:,9],w0[:,9])
    test = {mode:test_seed(learner,folder,mode,args.test,args.test_seed) for mode in ("sampled","greedy")}
    # Same held-out episodes and PRNG convention for a paired comparison.
    learner.gpu.upload(w0,learner.current)
    learner.dist()
    baseline = {mode:stats(learner.check(args.test,args.test_seed,mode),learner.names)
                for mode in ("sampled","greedy")}
    result = dict(phase="complete",updates=args.updates,steps=total,training_seconds=training_time,
                  elapsed=time.perf_counter()-start,sps=total/training_time,best_update=best_update,
                  best_sha=digest(w),last_sha=last,initial_sha=digest(w0),transfer=transfer,prior=prior,
                  changed_modes=int(np.count_nonzero(actor[:,9])),test=test,baseline=baseline,
                  validation_seed=valid_seed,test_seed=args.test_seed,adam_steps=learner.iteration)
    record(folder/"result.json",result)
    for mode in test:
        print(mode,"prior",baseline[mode]["wins"],"PPO",test[mode]["wins"],"n",args.test,flush=True)
    learner.gpu.close()


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expert",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=1730000)
    p.add_argument("--test-seed",type=int,required=True)
    p.add_argument("--batch",type=int,default=1024)
    p.add_argument("--minibatches",type=int,default=2)
    p.add_argument("--updates",type=int,default=400)
    p.add_argument("--interval",type=int,default=20)
    p.add_argument("--validate",type=int,default=2048)
    p.add_argument("--test",type=int,default=8192)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--lr",type=float,default=.035)
    p.add_argument("--nav-rate",type=float,default=.04,help="Actor learning-rate multiplier for route and step menus")
    p.add_argument("--value-lr",type=float,default=.02)
    p.add_argument("--clip",type=float,default=.2)
    p.add_argument("--entropy",type=float,default=.001)
    p.add_argument("--exploration",type=float,default=1.)
    p.add_argument("--gamma",type=float,default=.99997)
    p.add_argument("--gae",type=float,default=.9998)
    p.add_argument("--dense",type=float,default=.0001)
    args = p.parse_args()
    if min(args.minibatches,args.epochs,args.interval,args.updates)<1 or args.batch%(32*args.minibatches):
        p.error("Use positive budgets with whole warps per minibatch")
    if min(args.batch,args.test,args.validate)<32 or args.validate%32 or args.test%32:
        p.error("Control and test require whole warps")
    if not (0<args.nav_rate<=1 and 0<args.clip<1 and 0<args.gamma<=1 and 0<=args.gae<=1):
        p.error("Invalid routing multiplier, PPO clip, discount or GAE parameter")
    if min(args.seed,args.test_seed)<0 or args.test_seed<=args.seed+500000000:
        p.error("Set a distinct test seed above the control seed")
    train(args)


if __name__=="__main__":
    cli()
