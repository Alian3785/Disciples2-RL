"""Event-based breakdown on real PPO updates. Use run.sh to measure overall throughput."""
import ctypes as C
import statistics
import time
import train


def profile(par):
    if (par.updates+par.interval)*par.batch>=2**32:
        raise ValueError("Profiler requires one extra interval of unused episode IDs")
    r=train.Run(par)
    r.start()
    # Do a genuine training run before measuring a typical acquired policy.
    r.chunk(0,par.updates,par.entropy,par.lr)
    train.describe("policy",r.control())
    gpu=r.gpu
    events=[]
    sections=[]
    def record(label):
        e=C.c_void_p()
        gpu.call("cuEventCreate",C.byref(e),0)
        gpu.call("cuEventRecord",e,None)
        events.append(e)
        if label:
            sections.append(label)

    def dt(a,b):
        ms=C.c_float()
        gpu.call("cuEventElapsedTime",C.byref(ms),a,b)
        return ms.value*1000

    gpu.clear(r.counts,r.counter_bytes)
    gpu.sync()
    start=time.perf_counter()
    record(None)
    for it in range(par.interval):
        r.index.value=(it+par.updates)*par.batch
        gpu.clear(r.stats,r.stat_bytes)
        gpu.clear(r.moments,r.moment_bytes)
        gpu.clear(r.active,r.banks*4)
        record("clear buffers")
        r.roll()
        record("episodes + GAE")
        r.select()
        record("active observations")
        for epoch in range(par.epochs):
            if r.joint_policy:
                r.cast_ratios()
                r.cast_loss()
                record("joint spell probabilities")
            r.loss()
            record("MLP + PPO + backprop")
            r.step.value+=1
            r.adam()
            record("Adam")
        r.infer()
        record("policy for rollout")
    gpu.sync()
    wall=time.perf_counter()-start
    print("Elapsed host ms",wall*1000,"GPU ms",dt(events[0],events[-1])/1000)
    aggregates={}
    for i,stage in enumerate(sections):
        aggregates.setdefault(stage,[]).append(dt(events[i],events[i+1]))
    for k,times in aggregates.items():
        print(f"{k:24} {statistics.median(times):9.2f} us/call {sum(times)/par.interval:9.2f} us/iteration")
    for e in events:
        gpu.call("cuEventDestroy_v2",e)
    counts=gpu.download(r.counts,len(r.counters),train.np.uint64)
    train.describe("with events",train.metrics(counts,par.batch*par.interval,wall,r.arena))
    r.close()


if __name__=="__main__":
    profile(train.parse())
