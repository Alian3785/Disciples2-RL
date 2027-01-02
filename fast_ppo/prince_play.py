"""Run a frozen S106 policy on fresh streams or verify a recorded win."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from prince_cuda import Engine, HERE, WIDTH
from prince_train import evaluate, metrics
from prince_report import build_replay

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    default_model = HERE.parent / "results" / "prince-20270102-fixed" / "ppo15" / "elite.npz"
    cli.add_argument("--model", type=Path, default=default_model, help="Local elite.npz from prince_train.py")
    cli.add_argument("--episodes", type=int, default=1024)
    cli.add_argument("--seed", type=int, default=591732881)
    cli.add_argument("--index", type=int, default=0)
    cli.add_argument("--report", type=Path, help="New directory for a replay of the first win")
    cli.add_argument("--verify", action="store_true", help="Reproduce the exact saved replay")
    args = cli.parse_args()
    if not (0 <= args.seed < 2**32 and 0 <= args.index < 2**32 and
            0 < args.episodes <= 2**32-args.index):
        cli.error("Invalid episode range or seed")
    if not args.model.is_file():
        cli.error(f"No saved strategy at {args.model}. Supply --model PATH/elite.npz from prince_train.py.")
    if args.verify and not all((args.model.parent/name).is_file()
                               for name in ("summary.json", "outcomes.npz")):
        cli.error("--verify needs summary.json and outcomes.npz alongside elite.npz")
    with np.load(args.model, allow_pickle=False) as model:
        genome = model["genome"]
        signature = str(model["signature"])
    if genome.dtype != np.int32 or genome.shape != (WIDTH,):
        raise ValueError("Invalid policy")
    e = Engine()
    try:
        if signature != e.signature:
            raise ValueError("Simulator or policy source differs from training")
        if args.verify:
            info=json.loads((args.model.parent/"summary.json").read_text(encoding="utf-8"))
            replay=info["replay"]
            if replay is None:
                cli.error("The recorded holdout has no winning episode to replay")
            if hashlib.sha256(genome.tobytes()).hexdigest()!=info["genome_sha256"]:
                raise ValueError("The chosen strategy does not match the recorded run")
            with np.load(args.model.parent/"outcomes.npz",allow_pickle=False) as results:
                y=results["y"]
                if (int(results["seed"])!=replay["seed"] or
                        not np.array_equal(results["indices"],np.arange(info["holdout_size"])) or
                        len(y)!=info["holdout_size"] or int(y[:,0].sum())!=info["holdout"]["wins"] or
                        not np.array_equal(y[:,0],y[:,1]==7) or y[:,[24,25,43]].any()):
                    raise ValueError("Holdout did not pass verification")
            z,tape=e.simulate(genome,replay["seed"],offset=replay["index"],record=True)
            if (not z[0] or not np.array_equal(np.delete(z,42),np.delete(y[replay["index"]],42)) or
                    hashlib.sha256(tape.tobytes()).hexdigest()!=replay["sha256"]):
                raise ValueError("Winning replay did not reproduce")
            print("Verified",replay)
            return
        y = evaluate(e,genome,args.seed,args.episodes,args.index)
        result = metrics(y)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        if args.report and result["wins"]:
            idx=args.index+int(np.flatnonzero(y[:,0])[0])
            z,tape=e.simulate(genome,args.seed,offset=idx,record=True)
            args.report.mkdir(exist_ok=False,parents=True)
            print(build_replay(args.report,genome,args.seed,idx,z,tape,e.board))
    finally:
        e.close()

if __name__=="__main__":
    main()
