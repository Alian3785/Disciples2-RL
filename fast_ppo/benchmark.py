"""Time independent training runs in new OS processes, including initialization."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def summarize(rows):
    thresholds={}
    for level in ("80%","90%"):
        hits=[q["thresholds"][level] for q in rows if q["thresholds"][level]]
        thresholds[level]=dict(reached=len(hits),total=len(rows),
                               median_from_launch=median(a["from_launch"] for a in hits) if hits else None,
                               median_from_train=median(a["from_train"] for a in hits) if hits else None)
    wins=sum(r["final"]["totals"]["wins"] for r in rows)
    sampled=sum(r["stochastic"]["totals"]["wins"] for r in rows)
    episodes=sum(r["final"]["episodes"] for r in rows)
    steps=sum(r["training"]["steps"] for r in rows)
    dur=sum(r["training"]["seconds"] for r in rows)
    return dict(n=len(rows),seeds=[r["args"]["seed"] for r in rows],thresholds=thresholds,
                wins=wins,episodes=episodes,win_rate=wins/episodes,stochastic=sampled/episodes,
                median_win_rate=median(r["final"]["win_rate"] for r in rows),
                range_win_rate=[min(r["final"]["win_rate"] for r in rows),max(r["final"]["win_rate"] for r in rows)],
                median_launch_to_train=median(r["launch_to_training_seconds"] for r in rows),
                median_training=median(r["training"]["seconds"] for r in rows),
                median_confirmation=median(r["confirmed_from_launch"] for r in rows),
                median_including_control=median(r["confirmed_from_train"] for r in rows),
                median_process=median(r["process_seconds"] for r in rows),
                total_steps=steps,mean_steps=steps/len(rows),steps_per_second=steps/dur,
                map_per_second=sum(r["training"]["totals"]["map"] for r in rows)/dur)


def series(label,first,count,opts):
    if Path(label).name!=label or label in ("",".",".."):
        raise ValueError("Invalid run label")
    dest=ROOT/"runs"/(label+"_times.json")
    if dest.exists():
        raise FileExistsError(dest)
    rows=[]
    for seed in range(first,first+count):
        name=f"{label}_{seed}"
        run=ROOT/"runs"/name
        if run.exists():
            raise FileExistsError(run)
        args=[sys.executable,"-B",str(ROOT/"train.py"),*opts,"--seed",str(seed),"--name",name]
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1")
        start=time.perf_counter()
        env["FAST_SIX_T0"]=str(start)
        # This Windows host intermittently fails to start new processes
        # (both PowerShell and Python). Include all such time in the clock.
        for attempt in range(5):
            proc=subprocess.run(args,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,text=True)
            if (proc.returncode!=0xc0000005 or run.exists() or proc.stdout or proc.stderr):
                break
        end=time.perf_counter()
        if proc.stderr:
            print(proc.stderr,file=sys.stderr)
        if proc.returncode:
            print(proc.stdout)
            proc.check_returncode()
        meta=json.loads((run/"summary.json").read_text(encoding="utf-8"))
        meta["process_seconds"]=end-start
        meta["startup_retries"]=attempt
        rows.append(meta)
        print(f"{seed}  train {meta['training']['seconds']:.3f}s  "
              f"confirmed {meta['confirmed_from_launch']:.3f}s  process {end-start:.3f}s  "
              f"clear {meta['final']['win_rate']:.2%}  sampled {meta['stochastic']['win_rate']:.2%}",flush=True)
    stats=summarize(rows)
    report=dict(summary=stats,runs=[dict(name=r["args"]["name"],process_seconds=r["process_seconds"],startup_retries=r["startup_retries"]) for r in rows])
    dest.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("--first",type=int,default=200)
    p.add_argument("--count",type=int,default=10)
    args,opts=p.parse_known_args()
    if args.count<=0 or "--name" in opts or "--seed" in opts:
        p.error("positive count and unique automatically assigned run names/seeds required")
    series(args.label,args.first,args.count,opts)
