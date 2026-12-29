"""Offline accounting of one PPO batch, outside the throughput clock."""
import json
from pathlib import Path
import numpy as np


def policy_metrics(run):
    """Measure change after the final epoch of the last batch on the host.

    This reads compact (positive advantages, negative advantages, count)
    sufficient statistics, not an array of cached rollout rewards.
    """
    game=run.arena
    s=game.STATES
    gpu=run.gpu
    par=run.par
    raw_stats=gpu.download(run.stats,(s,9,1,3),np.float32)
    buf=raw_stats.astype(np.float64).sum(axis=2)
    buf[:,:,2]=raw_stats[:,:,:,2].view(np.uint32).sum(axis=2)
    raw=gpu.download(run.raw,(s,16),np.float32).astype(np.float64)
    greedy=gpu.download(run.greedy,s)
    old=gpu.download(run.last_old,(s,9),np.float32).astype(np.float64)
    moments=gpu.download(run.moments,2,np.float32)
    n,sq=int(moments.view(np.uint32)[0]),float(moments[1])
    pos,neg,freq=buf.transpose(2,0,1)
    logits=raw[:,:9].copy()
    head=getattr(game,"COMBAT_HEAD",10)
    width=getattr(game,"COMBAT_OUTPUTS",4)
    logits[game.NAV:,:width]=raw[game.NAV:,head:head+width]
    allowed=game.action_mask()
    logits=np.where(allowed,logits,-np.inf)
    p=np.exp(logits-np.max(logits,axis=1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    visits=freq.sum(1,keepdims=True)
    actual=visits.sum()
    if actual!=n or np.any(freq[~allowed]):
        raise RuntimeError('PPO batch counters or mask are inconsistent')
    imp=p/np.maximum(old,1.e-20)
    old_ent=-np.sum(visits*old*np.log(np.maximum(old,1.e-20)))/actual
    weighted_kl=np.sum(visits*old*np.log(np.maximum(old,1.e-20)/np.maximum(p,1.e-20)))/actual
    lo,hi=1-par.clip,1+par.clip
    clipped=np.sum(freq*((imp<lo)|(imp>hi)))/actual
    advantage_rms=np.sqrt(sq/n)
    improvement=np.sum(pos*(np.minimum(imp,hi)-1)+neg*(np.maximum(imp,lo)-1))/actual/advantage_rms
    current=gpu.download(run.weights,run.initial.shape,np.float32)
    return dict(last_rollout_steps=int(actual), moment_steps=int(n), observations_visited=int(np.count_nonzero(visits)),
                nonzero_sampled_pairs=int(np.count_nonzero(freq)), action_mask_violations=int(freq[~allowed].sum()),
                old_entropy_nats=float(old_ent), final_epoch_kl=float(weighted_kl), ratio_outside_clip=float(clipped),
                advantage_rms=float(advantage_rms), clipped_objective_delta=float(improvement),
                weight_delta_norm=float(np.linalg.norm(current-run.initial)),
                invalid_greedy=int(np.count_nonzero(~allowed[np.arange(s),greedy])))


def compare(paths):
    data=[]
    for d in paths:
        path=Path(d)
        summary=json.loads((path/"summary.json").read_text(encoding="utf-8"))
        train=summary["training"]
        rows=[json.loads(l)for l in (path/"curve.jsonl").read_text().splitlines()]
        end=rows[-max(1,len(rows)//4):]
        steady=sum(q["train"]["steps"] for q in end)/sum(q["train"]["seconds"] for q in end)
        data.append([summary["args"]["seed"],train["steps"]/1e9,train["seconds"],train["steps_per_second"]/1e9,
                     train["map_steps_per_second"]/1e9,steady/1e9,100*summary["final"]["win_rate"],
                     100*summary["stochastic"]["win_rate"],summary["final"]["fights_won"],summary["final"]["manual_rests"]])
    print("seed  stepsG   time  totalG/s mapG/s  tailG/s  greedy% sampled% defeats  rest")
    for row in data:
        print("  ".join(f"{v:.3f}" for v in row))
    print("median",np.round(np.median(data,axis=0),4))
    print("mean",np.round(np.mean(data,axis=0),4))


if __name__=="__main__":
    import sys
    compare(sys.argv[1:])
