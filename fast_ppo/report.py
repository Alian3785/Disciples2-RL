from pathlib import Path
import json
from statistics import median,mean
import numpy as np
import scenario as g
import replay

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/"runs"
OUT=ROOT/"results"
LABELS=("native_512","native_2048","native_8192","native_262144")
FOCUS="native_2048"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def pack():
    data=dict(groups=[],policy_runs=[])
    for label in LABELS:
        group=read(RUNS/(label+"_times.json"))
        first=read(RUNS/group["runs"][0]["name"]/"summary.json")
        data["gpu"]=first["gpu"]
        data["groups"].append(dict(batch=first["args"]["batch"],stats=group["summary"],
                                   startup_retries=sum(r["startup_retries"] for r in group["runs"])))
        if label!=FOCUS:
            continue
        data["parameters"]=first["args"].copy()
        for k in ("name","seed"):
            data["parameters"].pop(k)
        curves=[]
        for r in group["runs"]:
            path=RUNS/r["name"]
            s=read(path/"summary.json")
            data["policy_runs"].append(dict(seed=s["args"]["seed"], win=s["final"]["win_rate"],
                 sampled=s["stochastic"]["win_rate"],random=s["random"]["win_rate"],
                 untrained=s["initial"]["win_rate"],time=s["confirmed_from_launch"],
                 steps=s["training"]["steps"],guards=s["final"]["totals"]["guards"]/s["final"]["episodes"],
                 defeated=s["final"]["fights_won"],rest=s["final"]["manual_rests"],
                 survivors=s["final"]["survivors"],thresholds=s["thresholds"]))
            curve=[json.loads(line) for line in (path/"curve.jsonl").read_text(encoding="utf-8").splitlines()]
            curves.append(curve)
        data["curve"]=[]
        for block in zip(*curves,strict=True):
            data["curve"].append(dict(update=block[0]["update"],time=median(b["from_train"] for b in block),
                   deploy=median(b["from_launch"] for b in block),
                   train=mean(b["train"]["win_rate"] for b in block),
                   control=mean(b["control"]["win_rate"] for b in block)))
    data["replication"]=read(RUNS/"confirm_six_times.json")["summary"]
    return data


def details(data):
    path=RUNS/(FOCUS+"_150")
    s=read(path/"summary.json")
    policy=g.greedy_policy(np.load(path/"agent.npz",allow_pickle=False))
    episodes={}
    for i in range(500):
        ep=replay.Playback(policy,s['args']['seed']^0x5794dc23,i,trace=True,
                           rest_hp=s["args"]["rest_hp"],cast_hp=s["args"]["cast_hp"])
        counts=ep.play()
        key="win" if counts["wins"] else "loss"
        if key not in episodes:
            episodes[key]={"index":i,"events":ep.events}
        if len(episodes)==2:
            break
    return dict(data,board=g.BOARD,squads=g.SQUADS,episodes=episodes)


if __name__=="__main__":
    data=pack()
    OUT.mkdir(exist_ok=True)
    (OUT/"six.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    page=(ROOT/"six.html.in").read_text(encoding="utf-8")
    page=page.replace("/*DATA*/",json.dumps(details(data),separators=(",",":")))
    (OUT/"six.html").write_text(page,encoding="utf-8")
