"""Focused S143 transfer/legality/selection/replay checks on the local CUDA device."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import numpy as np

from wild_ppo import Learner, genome, stats, test_seed, validate_actor
from wild_solve import Device, Host, LIMIT
from wild_solution import capture
from wild_evolve import fitness


def check(file):
    x=genome(json.loads(file.read_text(encoding="utf-8"))["x"])
    n=256
    seed=78021453
    h=Device(n)
    expected=h.play(x,n,seed)[0]
    h.gpu.close()
    np.testing.assert_array_equal(Host().play(x,n,seed),expected)
    assert not expected[:,h.names.index("invalid")].any()
    assert not expected[:,h.names.index("illegal_service")].any()
    sol=np.flatnonzero(expected[:,3])
    loss=np.flatnonzero(~expected[:,3].astype(bool))
    assert sol.size>0 and loss.size>0
    mixed=expected[[sol[0],loss[0],loss[0],loss[0]]]
    better=expected[[sol[0],loss[0],sol[0],loss[0]]]
    assert np.argmax(fitness(np.stack((mixed,better)),h.names))==1
    print("evolution selection and legality verified")
    learner=Learner(x,n)
    before,actor=learner.snapshot()
    assert np.all(actor[:,9]==0)
    y=learner.check(n,seed,mode="greedy")
    np.testing.assert_array_equal(y,expected)
    print("exact transfer",y.shape,stats(y,h.names)["wins"])
    data=learner.simulate(n,seed,mode="train")
    np.testing.assert_array_equal(data,learner.check(n,seed))
    print("initial sampled",stats(data,h.names)["wins"])
    # Gamma=lambda=1 and no dense component give a simple reference:
    # V0=0, so every GAE target is exactly the same terminal outcome.
    data=learner.simulate(n,seed,mode="train")
    adv=learner.gpu.download(learner.adv,(n//32,LIMIT,32),np.float32).transpose(0,2,1).reshape(n,-1)
    valid=np.arange(LIMIT)[None,:]<(data[:,0]+data[:,1])[:,None]
    np.testing.assert_allclose(adv[valid],np.broadcast_to(data[:,3,None]-.5,adv.shape)[valid],atol=2.e-6)
    args=SimpleNamespace(epochs=4,minibatches=2,clip=.2,value_lr=.02,entropy=.001,nav_rate=.04)
    metrics=learner.update(data,args,.10)
    after,actor=learner.snapshot()
    validate_actor(actor)
    assert np.any(after[:,9]!=before[:,9]) and np.any(after[:,:9]!=before[:,:9])
    assert 0<metrics["clipped"]<1 and 0<metrics["joints"]<1 and 0<metrics["off_prior"]<1
    print("GAE, actor, critic and conditional clipping verified",metrics)
    with tempfile.TemporaryDirectory(dir=file.parent) as temp:
        dest=Path(temp)
        learner.save(dest/"policy.npz")
        learner.load(dest/"policy.npz")
        sample=test_seed(learner,dest,"sampled",n,seed+43)
        assert sample["won"]
        capture(dest/"sampled-win.json")
    learner.gpu.close()
    print("verified S143 transfer and winning PPO replay")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("elite",type=Path)
    check(cli.parse_args().elite)
