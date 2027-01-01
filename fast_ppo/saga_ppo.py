"""Train a single independent Legions mission or a sequential CUDA March course."""
import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import json
from time import perf_counter
import os
import shutil
import numpy as np
import march as m
import train
import saga_carry as carry
from saga_rules import DAYS, LIMITS, MAP_DIR, NAMES, TITLES, DUKE_REWARDS, OPENING_REWARDS, scenario
from saga_rules import TOWN_DUKE_REWARDS, TOWN_PROFILES
from saga_replay import Audit, FIELDS, TERMINAL, assertions, config, save_weights, load_weights

SEED=202612433


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path,d):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def params(i,batch,control,holdout,profile="standard"):
    result=train.parse(["--arena","march"],defaults=dict(seed=SEED+i-2,updates=500000,interval=64,
          batch=batch,control=control,holdout=holdout,threads=64,epochs=3,gamma=.99975,gae=.998,
          vf=.018,clip=.2,lr=.0035,final_lr=.0003,entropy=.021,final_entropy=.0005))
    result.uniform_start=True
    if profile=="salt-exploration":
        if i!=4:
            raise ValueError("The salt exploration profile requires S103")
        # A fresh actor, critic and optimizer. Increase the exploration floor
        # and shorten credit assignment on trajectories of 1,000+ decisions.
        result.profile=profile
        result.seed+=100000
        result.lr,result.final_lr=.0024,.00025
        result.entropy,result.final_entropy=.036,.004
        result.clip,result.gamma,result.gae=.18,.9996,.995
    elif profile=="salt-clearing":
        if i!=4:
            raise ValueError("The salt clearing profile requires S103")
        # Match the successful early combat settings, with a higher entropy
        # floor for route diversity and a slightly shorter advantage trace.
        result.profile=profile
        result.seed+=200000
        result.lr,result.final_lr=.0035,.00035
        result.entropy,result.final_entropy=.023,.002
        result.clip,result.gamma,result.gae=.2,.99975,.997
    elif profile in TOWN_PROFILES:
        if i!=5:
            raise ValueError("The three towns profile requires S104")
        result.profile=profile
        result.lr=result.final_lr=.0014
        result.entropy=result.final_entropy=.0035
        result.gae,result.vf=.997,.004
    elif profile!="standard":
        raise ValueError(profile)
    return result


def short(d):
    return {k:v for k,v in d.items() if k not in ("totals","records")}


def validation(a):
    field={k:a[:,i] for i,k in enumerate(FIELDS)}
    n=len(a)
    out={"episodes":n,"wins":int(field["won"].sum()),"win_rate":float(field["won"].mean()),
         "losses":{TERMINAL[k]:int(np.count_nonzero(field["reason"]==k)) for k in range(1,7)}}
    for key in ("day","steps","duke","direct_duke","beth","victories","level","xp","remaining","contact","casts",
                "paralysis","ai_battles","towns","key","pass","joined","transfers","switches",
                "secondary_losses","baroness","rods","explored","captures","guard_wins",
                "boss_fights","boss_peak","boss_kill","duke_xp_gained","duke_training_xp",
                "duke_level_gains","duke_leadership_gains"):
        out[key]=float(field[key].mean())
    out["boss_engaged"]=float((field["boss_fights"]>0).mean())
    out["max_boss_peak"]=int(field["boss_peak"].max())
    out["max_day"]=int(field["day"].max())
    out["max_victories"]=int(field["victories"].max())
    out["max_direct_duke"]=int(field["direct_duke"].max())
    out["max_towns"]=int(field["towns"].max())
    out["at_least_one"]=int(np.count_nonzero(field["towns"]>=1))
    out["at_least_two"]=int(np.count_nonzero(field["towns"]>=2))
    out["max_marks"]=int(field["marks"].max())
    out["min_remaining"]=int(field["remaining"].min())
    out["win_day"]=float(field["day"][field["won"]==1].mean()) if out["wins"] else None
    out["winning_dukes"]={}
    for level in np.unique(field["level"][field["won"]==1]):
        xp=field["xp"][(field["won"]==1)&(field["level"]==level)]
        out["winning_dukes"][str(level)]=dict(count=len(xp),mean_xp=float(xp.mean()),max_xp=int(xp.max()))
    return out


def attempt_keys(i,a):
    # These are display criteria on saved outcomes. They never enter PPO.
    c={key:a[:,j] for j,key in enumerate(FIELDS)}
    if i<=3:
        primary=-c["remaining"]
    elif i==4:
        primary=1024*(c["key"]+c["pass"])+512*c["contact"]-c["remaining"]
    elif i==5:
        primary=c["towns"]
    else:
        primary=4*c["boss_peak"]+2*(c["boss_fights"]>0)+c["contact"]
    return primary,c["marks"],c["victories"],c["duke"],c["day"]


def representative(i,a):
    # A real successful episode is always preferred. On a failure-only
    # run, show the most advanced attempt and preserve the previous Duke.
    won=np.flatnonzero(a[:,0])
    if len(won):
        # A living Duke, a full handoff inventory and a victory by the
        # player's own troops are preferred to a kill by a third faction.
        rank=(-a[won,2],a[won,5],a[won,FIELDS.index("xp")],a[won,7],a[won,35],
              np.minimum(carry.ITEM_LIMIT,a[won,31]),a[won,32])
        return int(won[np.lexsort(rank)[-1]])
    return int(np.lexsort(attempt_keys(i,a)[::-1])[-1])


def select(g,audit,folder,history,best,first_win):
    seed=g.par.seed^0x9e3779b9
    n=g.par.holdout
    final=audit.weights()
    g.save(folder)
    policies=[("final",final)]
    if best is not None and not np.array_equal(best,final):
        policies.append(("validation",best))
    winners=[]
    attempts=[]
    saved={}
    metrics={}
    for name,w in policies:
        audit.load(w)
        metrics[name]={}
        for mode,label in enumerate(("sampled","greedy")):
            out=audit.evaluate(n,seed,mode)
            saved[name+"_"+label]=out
            s=metrics[name][label]=validation(out)
            print(f"holdout {name} {label}: {s['wins']}/{n}  days {s['day']:.2f}  "
                  f"victories {s['victories']:.2f}  level {s['level']:.2f}",flush=True)
            index=representative(m.board.MISSION,out)
            if s["wins"]:
                winners.append((mode,-s["win_rate"],name,index))
            else:
                score=tuple(int(col[0]) for col in attempt_keys(m.board.MISSION,out[index:index+1]))
                attempts.append((score,-mode,name=="final",name,index,label))
    np.savez_compressed(folder/"outcomes.npz",fields=np.array(FIELDS),**saved)
    if winners:
        mode,_,name,index=min(winners)
        audit.load(dict(policies)[name])
        expected=saved[name+("_sampled" if mode==0 else "_greedy")][index]
        meta=audit.export(folder,"holdout",index,seed,mode,expected,name)
        if first_win is not None and m.board.TOWN_FOCUS:
            # Keep the actual first training win available for inspection,
            # without changing which Duke is selected for the campaign.
            first=folder/"first-win"
            first.mkdir(exist_ok=True)
            audit.load(load_weights(folder/"first-win.npz"))
            opening=audit.export(first,"training",first_win,g.par.seed,0,None,"first-win")
            if not opening["won"]:
                raise RuntimeError("Training winner replay mismatch")
    elif first_win is not None:
        w=load_weights(folder/"first-win.npz")
        audit.load(w)
        meta=audit.export(folder,"training",first_win,g.par.seed,0,None,"first-win")
        if not meta["won"]:
            raise RuntimeError("Training winner replay mismatch")
    elif history["wins"]:
        audit.load(best)
        meta=audit.export(folder,"validation",history["index"],history["seed"],0,None,"validation")
        if not meta["won"]:
            raise RuntimeError("Control winner replay mismatch")
    else:
        _,neg_mode,_,name,index,label=max(attempts)
        audit.load(dict(policies)[name])
        expected=saved[name+"_"+label][index]
        meta=audit.export(folder,"attempt",index,seed,-neg_mode,expected,name)
    audit.load(final)
    return metrics,meta


def save_progress(folder,audit,entry,history,control_index,next_check,wall):
    g=audit.g
    filename=folder/"progress.npz"
    tmp=folder/"progress.partial"
    with tmp.open("wb") as stream:
        np.savez(stream,weights=audit.weights(),adam_step=g.step.value,
                 m=g.gpu.download(g.m,g.initial.shape,np.float32),
                 v=g.gpu.download(g.v,g.initial.shape,np.float32),
                 record=json.dumps(dict(status=entry,best=history,controls=control_index,
                                        next_check=next_check,wall=wall),allow_nan=False))
    tmp.replace(filename)


def load_progress(folder,audit):
    g=audit.g
    with np.load(folder/"progress.npz",allow_pickle=False) as data:
        for key,pointer in (("m",g.m),("v",g.v),("weights",g.weights)):
            w=data[key]
            if w.shape!=g.initial.shape or w.dtype!=np.float32 or not np.isfinite(w).all():
                raise ValueError(f"Bad learner state for {key}")
            g.gpu.upload(w,pointer)
        g.step.value=int(data["adam_step"])
        g.predict()
        g.gpu.sync()
        d=json.loads(str(data["record"]))
    d["best"]["key"]=tuple(d["best"]["key"])
    return d


def town_transfer(parent,par):
    """Validate the exact old S104 program before switching its training objective."""
    prev=json.loads((parent/"final.json").read_bytes())
    if prev["params"].get("profile","standard")==par.profile:
        return None
    finish=par.profile=="town-finish"
    old_profile="three-towns" if finish else "standard"
    old=params(5,par.batch,par.control,par.holdout,old_profile)
    rewards=TOWN_DUKE_REWARDS if finish else DUKE_REWARDS
    if prev["mission"]!=5 or prev["params"]!=vars(old) or prev["duke_rewards"]!=rewards:
        raise ValueError("Three towns requires a compatible S104 learner")
    config(5,parent/"start.json",profile=old_profile,planters=prev.get("planters","both"))
    source=train.cuda_source(m)
    if (m.signature(source)!=prev["signature"] or
            (parent/"source"/"kernel.cu").read_bytes()!=source.encode()):
        raise ValueError("The original simulation or observations have changed")
    if finish:
        # This unused bank becomes an independent post-pair exploration
        # head. Leave every previously used logit and the critic intact.
        bank=m.PHASES.index(m.LANDMARK+6144)
        if m.PHASES[bank+1]!=m.FIELD or bank in m.route_banks():
            raise ValueError("Expected a spare S104 navigation bank")
        return dict(signature=prev["signature"],bank=bank,logit_factor=0.,kind="post_pair_frontier")
    # This bank serves all nine Duke destinations after the pass opens.
    # Apply the same temperature to every legal logit, including its residual.
    bank=m.PHASES.index(m.GOAL+4096)
    if m.PHASES[bank+1]!=m.GOAL+6144 or bank not in m.route_banks():
        raise ValueError("Different S104 route layout")
    return dict(signature=prev["signature"],bank=bank,logit_factor=.10)


def town_weights(w,transfer):
    result=w.copy()
    layer=result.reshape(-1,1536)[transfer["bank"],1024:].reshape(32,16)
    layer[:,:9]*=transfer["logit_factor"]
    layer[:20,12:16]*=transfer["logit_factor"]
    return result


def continue_learner(parent,base,start,audit,transfer=None):
    """Begin a new timed block, preserving Adam and both episode streams."""
    prev=json.loads((parent/"final.json").read_bytes())
    if prev.get("planters","both")!=base["planters"]:
        raise ValueError("Different rod planter mode in previous PPO run")
    keys=("mission","source","algorithm","pretraining","heuristic_policy","limit","days")
    if not transfer:
        keys+=("params","signature")
    for key in keys:
        if prev[key]!=base[key]:
            raise ValueError(f"Different {key} in previous PPO run")
    if json.loads((parent/"start.json").read_bytes())!=start:
        raise ValueError("The inherited Duke must match the previous run")
    state=load_progress(parent,audit)
    last=state["status"]
    previous=prev.get("continuation",{})
    offset=previous.get("rng_start",0)+prev["updates"]+sum(
        e["reserved_updates"] for e in prev.get("incomplete",[]))
    adam=previous.get("adam_step",0)+prev["updates"]*prev["params"]["epochs"]
    if (last["updates"]!=prev["updates"] or last["total_steps"]!=prev["training_steps"]
            or last["episodes"]!=prev["episodes"] or audit.g.step.value!=adam
            or not np.array_equal(audit.weights(),load_weights(parent/"agent.npz"))):
        raise ValueError("Previous learner state does not match the final checkpoint")
    if transfer:
        if prev["signature"]!=transfer["signature"] or base["params"]["profile"] not in TOWN_PROFILES:
            raise ValueError("Incorrect town objective transfer")
        w=town_weights(audit.weights(),transfer)
        audit.load(w)
        if not np.array_equal(audit.weights(),w):
            raise RuntimeError("Incorrect S104 navigation transfer")
        transfer["weights_sha256"]=hashlib.sha256(w.tobytes()).hexdigest()
        base["town_transfer"]=transfer
    return dict(parent=parent.resolve().as_posix(),rng_start=offset,controls=state["controls"],
                adam_step=adam,prior_steps=previous.get("prior_steps",0)+prev["training_steps"],
                prior_seconds=previous.get("prior_seconds",0)+prev["seconds"],
                progress_sha256=hashlib.sha256((parent/"progress.npz").read_bytes()).hexdigest(),
                lr=base["params"]["final_lr"],entropy=base["params"]["final_entropy"])


def recover_clock(folder,base,entry):
    """Debit a failed CUDA launch once, even if resume itself is interrupted."""
    events=list(base.get("incomplete",[]))
    accounted=entry.get("unrecovered_seconds",sum(v["seconds"] for v in events))
    stamps={v["when"] for v in events}
    for path in sorted(folder.glob("source*/interrupted.json")):
        failure=json.loads(path.read_bytes())
        if failure["when"] in stamps:
            continue
        if (failure["confirmed_updates"]!=entry["updates"] or failure["seconds"]<0
                or failure["reserved_updates"]<1):
            raise ValueError(f"Unmatched interruption {path}")
        events.append(failure)
        stamps.add(failure["when"])
    duration=sum(v["seconds"] for v in events)
    if duration<accounted:
        raise ValueError("Missing recovery record")
    if events:
        base["incomplete"]=events
    return duration,duration-accounted,sum(v["reserved_updates"] for v in events)


def set_growth_boost(g,active):
    """Only the CUDA reward flag changes. Confirm its value and both payouts."""
    g.gpu.upload_global("sg_growth_boost",np.array([int(active)],np.int32))
    return assertions(g,boost=active)


def train_mission(args,i,carry_path):
    started=perf_counter()
    folder=args.output/f"{i:02d}-{NAMES[i-1]}"
    folder.mkdir(parents=True,exist_ok=True)
    resume=bool(args.resume and i==args.mission)
    if not resume and any(folder.iterdir()):
        raise FileExistsError(f"Use an empty output folder: {folder}")
    prior=None
    if resume:
        if (folder/"final.json").exists() or not (folder/"progress.npz").exists():
            raise ValueError("Resume requires an interrupted run with a learner state.")
        prior=json.loads((folder/"run.json").read_bytes())
        if (prior["train_seconds"]!=args.seconds or prior["mission"]!=i or
                prior.get("planters","both")!=args.planters or
                json.loads((folder/"start.json").read_bytes())!=carry.read(carry_path,i)):
            raise ValueError("Budget, mission, rod planter mode or inherited Duke changed")
    # Keep the exact local program with the weights. This also makes runs
    # inspected after later changes to the game rules independently auditable.
    generation=2
    while prior and (folder/f"source-{generation}").exists():
        generation+=1
    archive=folder/(f"source-{generation}" if prior else "source")
    archive.mkdir()
    for pattern in ("saga*.py","saga*.cu*","rod_land.*","march*.py","march*.cuh","wild_route*.cuh",
                    "train.py","agent.cuh","mlp.cu","rollout.cu","ppo.cu"):
        for src in Path(__file__).parent.glob(pattern):
            shutil.copyfile(src,archive/src.name)
    par=params(i,args.batch,args.control,args.holdout,args.profile)
    transfer=town_transfer(args.continue_from,par) if args.continue_from and args.profile in TOWN_PROFILES else None
    b=config(i,carry_path,profile=args.profile,planters=args.planters)
    shutil.copyfile(MAP_DIR/(b.MAP+".json"),archive/"scenario.json")
    if par.batch*par.updates>=2**32 or par.holdout%par.control:
        raise ValueError("Check batch and holdout dimensions")
    base=dict(mission=i,map=b.MAP,title=TITLES[i-1],source=b.SOURCE_HASH,planters=m.PLANTERS,
              algorithm="PPO",uniform_start=True,pretraining=False,heuristic_policy=False,
              train_seconds=args.seconds,params=vars(par),days=DAYS[i-1],limit=LIMITS[i-1],
              duke_from=b.CARRY["mission"],skipped=list(range(b.CARRY["mission"]+1,i)),
              reward_scale=m.REWARD_SCALE,branch_entropy=m.BRANCH_ENTROPY,created=stamp(),
              duke_rewards=TOWN_DUKE_REWARDS if b.TOWN_FOCUS else DUKE_REWARDS)
    if b.TOWN_FOCUS:
        base["town_targets"]=[b.FORTS[j]["name"] for j in b.CITY_GOALS]
    switch_at=args.duke_xp_after if i==3 else None
    if prior and switch_at is None:
        switch_at=prior.get("duke_schedule",{}).get("after_seconds")
    if switch_at is not None:
        base["duke_schedule"]=dict(after_seconds=switch_at,opening=OPENING_REWARDS)
    if prior:
        if (prior["params"]!=json.loads(json.dumps(base["params"])) or prior["source"]!=base["source"]
                or prior.get("duke_rewards")!=base["duke_rewards"]
                or prior.get("duke_schedule")!=base.get("duke_schedule")):
            raise ValueError("Map data, reward schedule or PPO settings changed")
        base.update(prior)
    write(folder/"start.json",b.CARRY)
    if not resume: write(folder/"run.json",base)
    write(folder/"status.json",dict(phase="building",time=stamp()))
    print(f"{stamp()} S{99+i}: {b.MAP}, {args.seconds:g} s PPO, batch {par.batch}, "
          f"Duke from {base['duke_from']}, level {b.CARRY['level']}, XP {b.CARRY.get('xp',0)}, "
          f"profile {args.profile}, planters {m.PLANTERS}, skipped {base['skipped']}",flush=True)
    g=train.Run(par,arena=m)
    try:
        # A triggered fight can nest several device functions. Keep a fixed
        # stack reservation in this CUDA process, including for rare branches.
        from cuda_driver import S, REF
        stack=S()
        g.gpu.call("cuCtxGetLimit",REF(stack),0)
        if stack.value<65536:
            g.gpu.call("cuCtxSetLimit",0,S(65536))
        g.gpu.call("cuCtxGetLimit",REF(stack),0)
        base["cuda_stack"]=stack.value
        g.start()
        audit=Audit(g)
        checks=assertions(g)
        if switch_at is not None:
            base["opening_checks"]=set_growth_boost(g,False)
            print(f"{stamp()} Duke XP: {OPENING_REWARDS} until {switch_at:g} training s, then {DUKE_REWARDS}",flush=True)
        control=g.control(mode=2)
        tape,initial=audit.replay(0,par.seed^0x85e2a29b,2)
        from saga_replay import opening_choices
        opening=opening_choices(b,tape)
        if opening:
            print(f"{stamp()} opening skill menu verified in uniform replay: {opening}",flush=True)
        values=audit.evaluate(par.control,par.seed^0x85e2a29b,2)
        if int(values[:,0].sum())!=control["totals"]["wins"] or initial["steps"]!=values[0,3]:
            raise RuntimeError("Validation and training episode kernels disagree")
        source=train.cuda_source(m)
        (archive/"kernel.cu").write_bytes(source.encode("utf-8"))
        base.update(build=g.gpu.build_id,device=g.gpu.name,scenario=b.scenario_config(),context_routes=m.CONTEXT_ROUTES,
                    signature=m.signature(source),checks=checks,uniform=short(control),uniform_opening=opening)
        if args.continue_from:
            base["continuation"]=continue_learner(args.continue_from,base,b.CARRY,audit,transfer)
            base["uniform_start"]=False
        continuation=base.get("continuation")
        setup=perf_counter()-started
        if prior:
            base["resumes"]=[*prior.get("resumes",[]),dict(previous_build=prior["build"],
                resumed=stamp(),setup=setup,previous_signature=prior["signature"])]
            base["setup_seconds"]+=setup
        else:
            base.update(setup_seconds=setup,training_start=stamp())
        write(folder/"run.json",base)
        print(f"{stamp()} checks passed, uniform {control['win_rate']:.3%}, "
              f"days {control['days']:.2f}, setup {setup:.1f} s",flush=True)
        if args.check_only:
            write(folder/"status.json",dict(phase="checked",time=stamp()))
            return carry_path
        n=steps=win=updates=0
        elapsed=0.
        first_win=None
        step_duration=0.
        next_check=0.;control_index=0
        best=None
        history={"wins":0,"key":(-1.,)}
        previous_wall=0.
        skipped_seconds=0.
        rng_start=0
        if continuation:
            control_index=continuation["controls"]
            print(f"{stamp()} continuing at Adam {continuation['adam_step']}, "
                  f"RNG offset {continuation['rng_start']}, lr {par.final_lr}, "
                  f"entropy {par.final_entropy}",flush=True)
        if resume:
            progress=load_progress(folder,audit)
            entry=progress["status"]
            n,steps,win=entry["episodes"],entry["total_steps"],entry["wins"]
            first_win,updates,elapsed=entry["first_win"],entry["updates"],entry["seconds"]
            next_check,control_index=progress["next_check"],progress["controls"]
            previous_wall=progress["wall"]
            history=progress["best"]
            skipped_seconds,delay,rng_start=recover_clock(folder,base,entry)
            final_update=entry.get("train",{}).get("seconds",0)
            elapsed+=delay
            previous_wall+=delay
            if history["key"][0]>=0: best=load_weights(folder/"validation.npz")
            if n!=par.batch*updates or not 0<=elapsed<=args.seconds+final_update+skipped_seconds:
                raise ValueError("Inconsistent episode counter or elapsed time")
            write(folder/"run.json",base)
            print(f"{stamp()} resumed at update {updates} after {elapsed:.3f}s, "
                  f"Adam {g.step.value}, remaining {max(0.,args.seconds-elapsed):.3f}s",flush=True)
        if continuation:
            rng_start+=continuation["rng_start"]
        boosted=switch_at is None
        start_clock=perf_counter()
        write(folder/"status.json",dict(phase="training",seconds=elapsed,time=stamp()))
        with (folder/"curve.jsonl").open("a" if resume else "w",encoding="utf-8",buffering=1) as stream:
            while elapsed<args.seconds:
                # Do not restart the high initial learning rate on a trained policy.
                ratio=1. if continuation else elapsed/args.seconds
                entropy=par.entropy+(par.final_entropy-par.entropy)*ratio
                lr=par.lr+(par.final_lr-par.lr)*ratio
                left=args.seconds-elapsed
                if updates and left<.5*step_duration: break
                # All games in the batch share a rate. There is no reset of
                # Adam, policy, critic, RNG cursor or annealing at this point.
                if not boosted and elapsed-skipped_seconds>=switch_at:
                    check=set_growth_boost(g,True)
                    boosted=True
                    if "duke_switch" not in base:
                        base["duke_switch"]=dict(seconds=elapsed-skipped_seconds,steps=steps,
                            updates=updates,episodes=n,wins=win,adam=g.step.value,checks=check)
                        write(folder/"run.json",base)
                    print(f"{stamp()} Duke XP boost ON at {elapsed-skipped_seconds:.3f}s, "
                          f"Adam {g.step.value}, {steps:,} steps, {win:,} wins",flush=True)
                # Save the policy, both Adam moments and the exact RNG cursor
                # after every update. The training budget excludes checkpoint I/O.
                chunk=1
                if rng_start+updates+chunk>par.updates:
                    raise RuntimeError("RNG index budget exhausted")
                attempt=perf_counter()
                try:
                    result=g.chunk(rng_start+updates,chunk,entropy,lr)
                except Exception as exc:
                    write(archive/"interrupted.json",dict(seconds=perf_counter()-attempt,
                        when=stamp(),reason=str(exc),first=(rng_start+updates)*par.batch,
                        reserved_updates=chunk,confirmed_updates=updates))
                    raise
                updates+=chunk
                elapsed+=result["seconds"]
                n+=result["episodes"];steps+=result["steps"];win+=result["totals"]["wins"]
                if result["totals"]["frozen_moves"]:
                    raise RuntimeError("Movement during paralysis")
                dt=result["seconds"]/chunk
                step_duration=max(dt,.5*step_duration+.5*dt)
                if first_win is None and win:
                    index=int(g.gpu.download(g.winner_index,1,np.uint32)[0])-1
                    if index<0 or index>=n+rng_start*par.batch:
                        raise RuntimeError("First success not captured")
                    first_win=index
                    save_weights(folder/"first-win.npz",g.gpu.download(g.winner,g.initial.shape,np.float32))
                    print(f"{stamp()} FIRST WIN {first_win}, elapsed <= {elapsed:.3f}s",flush=True)
                entry=dict(time=stamp(),seconds=elapsed,unrecovered_seconds=skipped_seconds,
                           updates=updates,total_steps=steps,episodes=n,
                           wins=win,first_win=first_win,avg_speed=steps/(elapsed-skipped_seconds),lr=lr,entropy=entropy,
                           train=short(result))
                if switch_at is not None:
                    entry["duke_boost"]=boosted
                if elapsed>=next_check or elapsed>=args.seconds:
                    held=par.seed^0x85e2a29b
                    a=audit.evaluate(par.control,held,0,control_index)
                    val=entry["validation"]=validation(a)
                    # The automatic day-35 opening in S104 is not the goal.
                    progress=(val["towns"] if i==5 else val["key"]+val["pass"] if i==4
                              else val["boss_peak"] if i>=6 else -val["remaining"])
                    if b.TOWN_FOCUS:
                        key=(val["wins"],val["at_least_two"],val["at_least_one"],val["duke"])
                    elif args.profile=="salt-clearing":
                        key=(val["win_rate"],val["pass"],val["key"],val["duke"],
                             val["level"],val["contact"],-val["remaining"])
                    elif args.profile=="salt-exploration":
                        key=(val["win_rate"],val["pass"],val["key"],val["contact"],
                             -val["remaining"],val["victories"])
                    else:
                        key=(val["win_rate"],progress,val["victories"])
                    if key>history["key"]:
                        best=audit.weights()
                        save_weights(folder/"validation.npz",best)
                        history=dict(key=key,wins=val["wins"],index=control_index+representative(i,a),
                                     seed=held,seconds=elapsed,updates=updates)
                    control_index+=par.control
                    next_check=elapsed+min(30.,args.seconds/8)
                    print(f"{stamp()} {elapsed:.2f}s {steps:,} steps {entry['avg_speed']/1e6:.3f} M/s "
                          f"sampled {val['wins']}/{par.control}, day {val['day']:.2f}, "
                          f"fights {val['victories']:.2f}, Duke {val['duke']:.2f}, total wins {win}",flush=True)
                    save_weights(folder/"latest.npz",audit.weights())
                save_progress(folder,audit,entry,history,control_index,next_check,previous_wall+perf_counter()-start_clock)
                stream.write(json.dumps(entry,ensure_ascii=False,allow_nan=False)+"\n")
                write(folder/"status.json",dict(phase="training",**entry))
        end_clock=perf_counter()
        totals=dict(seconds=elapsed,wall_seconds=previous_wall+end_clock-start_clock,episodes=n,training_steps=steps,
                    confirmed_seconds=elapsed-skipped_seconds,unrecovered_seconds=skipped_seconds,
                    updates=updates,training_wins=win,first_win=first_win,speed=steps/(elapsed-skipped_seconds),
                    training_end=stamp(),best_control=history)
        write(folder/"status.json",dict(phase="evaluating",**totals))
        metrics,tape=select(g,audit,folder,history,best,first_win)
        if tape["won"]:
            carry_path=folder/"duke.json"
        else:
            # A failed mission cannot alter the last victorious Duke or his inventory.
            (folder/"unchanged.json").write_bytes(Path(carry_path).read_bytes())
        summary=dict(**base,**totals,holdout=metrics,replay=tape,advanced=tape["won"],
                     next_duke_from=carry.read(carry_path,i+1)["mission"],ended=stamp())
        write(folder/"final.json",summary)
        write(folder/"status.json",dict(phase="complete",**totals,won=tape["won"]))
        print(f"{stamp()} complete S{99+i}: {elapsed:.2f} s, {steps:,} steps, "
              f"replay {tape['mode']} {tape['index']}, day {tape['day']}, {tape['reason_text']}",flush=True)
        return carry_path
    finally:
        g.close()

def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mission",type=scenario,required=True)
    cli.add_argument("--through",type=scenario)
    cli.add_argument("--carry",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--seconds",type=float,default=900.)
    cli.add_argument("--batch",type=int,default=2048)
    cli.add_argument("--control",type=int,default=1024)
    cli.add_argument("--holdout",type=int,default=8192)
    cli.add_argument("--duke-xp-after",type=float,metavar="SECONDS",
                     help="In mission 3, start at 1/32 per earned XP and activate the victory XP bonus after this many seconds")
    cli.add_argument("--profile",choices=("standard","salt-exploration","salt-clearing",*TOWN_PROFILES),default="standard")
    # Distinguish an explicit override from automatic restore.
    m.add_planters_argument(cli,default=None)
    cli.add_argument("--check-only",action="store_true")
    how=cli.add_mutually_exclusive_group()
    how.add_argument("--resume",action="store_true",help="Continue an interrupted mission within its original budget")
    how.add_argument("--continue-from",type=Path,help="Extend a completed mission in a new directory at its final LR and entropy")
    args=cli.parse_args(argv)
    last=args.through or args.mission
    if args.continue_from and last!=args.mission:
        cli.error("--continue-from extends one mission at a time")
    if args.resume or args.continue_from:
        saved = (args.output/f"{args.mission:02d}-{NAMES[args.mission-1]}"/"run.json"
                 if args.resume else args.continue_from/"final.json")
        try:
            mode = json.loads(saved.read_bytes()).get("planters","both")
        except (OSError,ValueError) as error:
            cli.error(f"Cannot read previous mission settings: {error}")
        if mode not in m.PLANTER_MODES or args.planters not in (None,mode):
            cli.error(f"Continuation requires the saved rod planter mode ({mode})")
        args.planters=mode
    elif args.planters is None:
        args.planters=m.DEFAULT_PLANTERS
    if args.profile in TOWN_PROFILES and (args.mission!=5 or last!=5):
        cli.error("The three towns profile is specific to mission 5")
    if args.profile.startswith("salt-") and (args.mission!=4 or last!=4):
        cli.error("Salt profiles are only available for mission 4")
    if not 2<=args.mission<=last<=7 or not 0<args.seconds<=86400:
        cli.error("Choose missions 2 through 7 and a finite time budget.")
    if args.duke_xp_after is not None and not (args.mission<=3<=last and 0<args.duke_xp_after<args.seconds):
        cli.error("--duke-xp-after requires mission 3 and a time inside its training budget")
    os.environ.setdefault("NUMBERGRID_COMET_VIEW_SCOPE",os.environ.get("COMET_PROJECT_NAME","legions-cuda"))
    path=args.carry
    for i in range(args.mission,last+1):
        path=train_mission(args,i,path)


if __name__=="__main__":
    main()
