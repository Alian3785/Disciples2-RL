"""Verify a CUDA win on the host implementation of play<true> and export the S143 player."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from wild_solve import Host, WIDTH, LIMIT, m, genome
import wild_site


def capture(run):
    sample = json.loads(run.read_text(encoding="utf-8"))
    trained = "weights" in sample
    h = Host(recording=True,ppo=trained)
    seed, index = sample["seed"], sample["index"]
    x = genome(sample["x"])
    assert x.shape==(WIDTH,)
    counters = np.empty(len(h.names),np.int32)
    tokens = np.zeros(LIMIT*2,np.uint32)
    words = np.zeros((32768,m.TRACE_WORDS),np.uint64)
    op = h.lib.capture
    types = [C.c_void_p,C.c_uint,C.c_uint,C.c_void_p,C.c_void_p,C.c_void_p]
    extra=[]
    if trained:
        from wild_ppo import validate_actor, source
        with np.load(run.parent/sample["weights"],allow_pickle=False) as ckpt:
            actor=ckpt["actor"]
            validate_actor(actor)
            assert str(ckpt["signature"])==hashlib.sha256(source(ppo=True).encode()).hexdigest()
            np.testing.assert_array_equal(x,ckpt["x"])
        odds=np.zeros((LIMIT,2,9),np.float32)
        keys=np.full((LIMIT,2),-1,np.int32)
        types.extend((C.c_void_p,C.c_int,C.c_void_p,C.c_void_p))
        extra=[actor.ctypes.data,int(sample["mode"]=="greedy"),odds.ctypes.data,keys.ctypes.data]
    op.argtypes = types
    op.restype = C.c_int
    n = op(x.ctypes.data,index,seed,counters.ctypes.data,tokens.ctypes.data,words.ctypes.data,*extra)
    if n>=len(words):
        raise RuntimeError("The campaign event buffer filled up")
    stats = dict(zip(h.names, map(int,counters)))
    assert stats==sample["stats"], {k:v for k,v in stats.items() if sample["stats"][k]!=v}
    assert stats["wild_start"] and stats["wins"] and not stats["invalid"] and not stats["illegal_service"]
    rows = words[:n]
    chosen = rows[rows[:,0]&255==24]
    steps = stats["map"]+stats["battle"]
    moves = tokens[:steps]
    states = chosen[:,5]&0xffffffff
    actions = chosen[:,5]>>32
    assert len(chosen)==steps
    np.testing.assert_array_equal(moves&((1<<20)-1),states*9+actions)
    masks = m.action_mask()
    assert np.all(masks[states,actions])
    one = np.eye(9,dtype=np.float32)
    probs = odds[:steps,0] if trained else one[actions]
    np.testing.assert_allclose(probs.sum(1),1.,atol=1.e-6)
    assert np.all(probs[~masks[states].astype(bool)]==0)
    assert np.all(probs[np.arange(steps),actions]>0)
    factors = {}
    per_step = {}
    for i, leaf in enumerate(chosen[:,6]):
        if not leaf:
            continue
        t,j = divmod(int(leaf),9)
        assert masks[t,j]
        prob=odds[i,1] if trained and keys[i,1]>=0 else one[j]
        assert abs(float(prob.sum())-1)<1.e-6 and prob[j]>0 and not prob[~masks[t].astype(bool)].any()
        factors[t] = per_step[i] = prob
    sha = hashlib.sha256(moves.tobytes()+rows.tobytes()).hexdigest()
    print("verified",steps,"decisions,",n,"events,",len(per_step),"conditional choices,",sha)
    return dict(seed=seed,index=index,stats=stats,sha=sha,rows=rows,moves=moves,probs=probs,
                factors=factors,per_step=per_step,mode=sample.get("mode","evolved"),guided=True)


def points(files, stop=None):
    curve = []
    for path in files:
        at = curve[-1][0] if curve else 0
        for line in path.read_text(encoding="utf-8").splitlines():
            p = json.loads(line)
            if p.get("phase","control")!="control":
                continue
            v = p["validation"]
            step=p.get("generation",p.get("update"))
            if path==files[-1] and stop is not None and step>stop:
                break
            curve.append([at+p.get("seconds",p.get("elapsed")),v["day"],v["field_wins"],v["garrison_wins"],
                          v.get("defeated"),v.get("city_percent"),v["hero_levels"],
                          100*v["capital_losses"],100*v["wins"]])
    return curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample",type=Path)
    parser.add_argument("--history",type=Path,nargs="+",required=True)
    parser.add_argument("--generation",type=int)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    record = capture(args.sample)
    curve = points(args.history,args.generation)
    payload = wild_site.build(record,args.sample.parent,curve=curve)
    wild_site.assemble(payload,args.output)


if __name__=="__main__":
    main()
