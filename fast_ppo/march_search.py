"""Single-process search and checkpoint fine-tuning for the 80-battle campaign.

All stages use the same environment and policy networks. The controller can
change the proposal distribution and selection score, never the game state.
Run in the foreground on one local GPU. A paired horizon extension may
continue an unfinished short-budget population inside its original clock.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import perf_counter as clock

if __name__ == "__main__":
    # The proposal solver works with 32x32 matrices. Avoid a CPU thread pool per solve.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

import march as frontier
import train
from cuda_driver import Cuda, I, U, compile_module
from march_variation import proposal_generator
from march_proposals import menu_bank, menu_weights

STAGES = ("selection", "projected", "search", "adaptive", "refine")
# Fractions of the single budget. The last two stages wait for actual wins.
STARTS = (0, 294, 413, 668, 1115)
OFFSETS = (701, 719, 751, 811, 945)


def download(g):
    return g.gpu.download(g.weights, (frontier.BANKS, 1536), np.float32)


def load(g, w):
    g.gpu.upload(np.ascontiguousarray(w), g.weights)
    g.predict()


def compact(m):
    ret = {
        k: m[k]
        for k in (
            "episodes",
            "steps",
            "fights_won",
            "win_rate",
            "loss_rate",
            "timeout_rate",
            "beat_master",
            "beat_elite",
            "hires",
            "upgrades",
            "nights",
            "retreats",
            "artifact",
            "invulnerability_used",
            "beat_mizrael",
            "reached_mizrael",
            "cleared_others",
            "mizrael_damage",
            "mizrael_entry",
            "mizrael_armor",
            "mizrael_incubi",
            "mizrael_protected_pair","starting_load","ruins","mercenary","combat_potions","combat_revives","combat_users","rankups","houses","level",
        )
    }
    for key in (
        "hire_0","hire_1","hire_2","hire_3","hire_4","hire_5","potion_life",
        "equipped","combat_hp","end_incubi","end_knights","use_iron_skin","buy_iron_skin","buy_strength",
        "use_swiftness","use_vigor","loss_start","loss_middle","loss_heavy","loss_outer","loss_boss","loss_city",
        "guard0","guard1","city0","city1","ruin0","ruin1","deaths","upgrades","full_formation",
        "mizrael_fights",
        "mizrael_retreats",
        "mizrael_half",
        "mizrael_last",
        "loss_mizrael",
        "end_two_incubi",
        "buy_invulnerability",
        "use_accuracy",
        "use_invulnerability",
        "loss_master",
        "loss_elite",
        "mizrael_first_damage",
        "mizrael_first_armor",
        "mizrael_first_armored_incubi",
        "mizrael_first_accuracy_incubi",
    ):
        ret[key] = m["totals"][key] / m["episodes"]
    return ret


def merit(m, profile="baseline"):
    t = m["totals"]
    n = m["episodes"]
    if frontier.OBJECTIVE == "mizrael":
        # Before the first success, prefer viable parties over suicidal
        # first contact. Preparation saturates long before a full sweep.
        if profile != "baseline":
            # Use a smooth score up to the admission threshold. A mean well
            # below the gate must not saturate the survival signal.
            prepared = (m["fights_won"] + 0.6 * m["upgrades"]
                        + 0.65 * m["level"] + 1.15 * m["starting_load"]
                        + 1.4 * t["end_incubi"] / n + 1.1 * m["artifact"]
                        + 0.6 * t["buy_invulnerability"] / n)
            reach = (8 * t["mizrael_episodes"] + 3 * t["mizrael_first_incubi"]
                     + 6 * t["mizrael_first_protected_pair"]) / n
            return (360*m["win_rate"] + prepared + reach
                    + 36 * t["mizrael_peak_damage"] / (n*900.0)
                    - .11 * t["deaths"] / n - .006 * m["nights"])
        progress = (min(18.0, m["fights_won"]) + 1.1*m["starting_load"]
                    + 0.55*min(24.0, m["upgrades"]) + 1.1*m["level"]
                    + 1.8*t["end_incubi"]/n + 0.8*m["artifact"]
                    + 0.5*min(3.0, t["buy_invulnerability"]/n))
        impact = t["mizrael_peak_damage"] / (n*900.0)
        ready = (4*t["mizrael_first_protected_pair"] + 1.5*t["mizrael_first_incubi"])/n
        return (360*m["win_rate"] + 32*impact + 4*m["reached_mizrael"] + ready
                + progress - .12*t["deaths"]/n - .006*m["nights"])
    # Rank complete runs by overall clearance, then progress on the remaining encounters.
    return (
        m["fights_won"]
        + 2 * m["beat_master"]
        + 4 * m["beat_elite"]
        + 0.4 * t["bosses"] / n
        - 0.03 * t["deaths"] / n
        + 0.38 * m["starting_load"] + 0.2 * m["hires"] + .3 * m["ruins"]
        - 0.01 * m["retreats"]
        - 0.002 * m["nights"]
        + 0.04 * m["upgrades"]
        + 3 * m["cleared_others"]
        + 1.5 * m["reached_mizrael"]
        + 5 * t["mizrael_peak_damage"] / n / 900
        + 5 * m["beat_mizrael"]
        + 75 * m["win_rate"]
    )


def opts(args):
    return train.parse(
        (
            "--arena march --stop-at 1 --control 1024 --holdout 65536 --batch 1024 --epochs 4 --vf .03 --gamma .9995 "
            + args
        ).split()
    )


def begin(g, prior):
    g.start()
    if prior:
        w = download(g)
        for menu, bias in prior.items():
            bank = menu_bank(menu)
            w1 = w[bank, :1024].reshape(32, 32)
            w2 = w[bank, 1024:].reshape(32, 16)
            w1[:, 0] = 0
            # The first eight inputs identify the decision family.
            tag = frontier.features()[frontier.PHASES[bank], :8]
            w1[tag.argmax(), 0] = 2.0 / tag.max()
            w2[0, :9] = np.array(bias) / np.tanh(2.0)
        load(g, w)
        g.gpu.sync()


def feature_bias(g, j):
    """Finite initial logits on visible features. All parameters are trainable."""
    w=download(g)
    used={}
    def effect(menu,feature,weights):
        bank=menu_bank(menu)
        row=used.get(bank,1)
        used[bank]=row+1
        x=w[bank,:1024].reshape(32,32)
        y=w[bank,1024:].reshape(32,16)
        x[:,row]=0
        x[feature,row]=1.25
        y[row,:9]=0
        for action,value in weights.items():
            y[row,action]=value
    # Prefer buying a party at a settlement over heading out alone.
    effect(3,21,{7:5,5:1})
    effect(3,22,{7:4})
    effect(3,25,{6:5})
    effect(3,19,{4:6,5:3})
    effect(3,18,{1:2,2:2,3:1})
    effect(5,22,{1:1.75 if j!=2 else 1.0})
    effect(5,21,{0:2,1:.25,4:2.5 if j==2 else .5})
    effect(9,22,{3:2.5})
    effect(9,19,{2:1.5})
    effect(9,20,{2:1.5})
    effect(0,19,{8:2.8})
    effect(0,16,{0:2.5})
    effect(0,18,{8:1.75})
    for target in range(6):
        effect(12,15+target,{target:1.35})
        effect(4,15+target,{target:1.3})
    effect(13,5,{0:1,3:.5,4:1.6})
    effect(14,6,{0:4})
    for hand in (1,2):
        effect(14,24+hand,{hand:3.5})
        effect(14,26+hand,{hand:.6})
    effect(14,20,{0:-1.5})
    effect(15,7,{1:-.5,2:1.5,3:1.5})
    load(g,w)
    g.gpu.sync()


def widths(stage, level):
    if level < 0.15:
        return (160, 28, 6) if stage == 0 else (192, 26, 6) if stage == 1 else (192, 24, 6)
    if level < 0.65:
        return 192, 24, 5
    if level < 0.89:
        return (448 if stage == 4 else 384), 22, 5
    return 640, 21, 5


def objective(pair, stage, weight=0.5, profile="baseline"):
    m0, m1 = pair
    diff = abs(m0["win_rate"] - m1["win_rate"])

    if frontier.OBJECTIVE == "mizrael":
        # Later stages favour actual wins over preparation. Final comparison
        # always uses victory probabilities alone.
        def guardian(m):
            shaping = merit(m, profile) - 360*m["win_rate"]
            return 500*m["win_rate"] + (0.04 if stage == 4 else 0.35 if stage == 3 else 1.)*shaping
        return (1-weight)*guardian(m0) + weight*guardian(m1) - 75*diff

    def progress(m):
        q = merit(m)
        if stage == 2:
            q += (
                10 * m["reached_mizrael"]
                + 25 * m["reached_mizrael"] * m["mizrael_damage"] / 900
                + 12 * m["beat_mizrael"]
            )
        elif stage >= 3:
            q += (
                3 * m["reached_mizrael"]
                + 10 * m["cleared_others"]
                + 3 * m["beat_mizrael"]
                + 80 * m["win_rate"]
            )
        return q

    return (1 - weight) * progress(m0) + weight * progress(m1) - (16 if stage < 3 else 28) * diff


def quality(pair):
    return min(q["win_rate"] for q in pair)


def run(out, seed, duration, *, diverse=False, from_short=None, from_agent=None, mission="clear", days=360, limit=9600, min_wins=0, profile="baseline", observations="standard", faction="legions",
        hero="auto", lord="warrior", terrain="mixed", events=None):
    if profile != "baseline" and mission != "mizrael":
        raise ValueError("This search profile requires --objective mizrael")
    warm=profile in ("portfolio","scaled","fast")
    quick=profile=="fast"
    scaled=profile in ("scaled","fast")
    routed = observations in frontier.ROUTED
    if routed and not (profile=="fast" and mission=="mizrael"):
        raise ValueError("Learned navigation uses --profile fast --objective mizrael")
    if routed:
        import march_routes
    if warm and observations=="standard":
        raise ValueError("The opening portfolio requires economy or campaign observations")
    frontier.configure_mission(mission, days, limit, min_wins, observations, faction,
                               hero=hero, lord=lord, terrain=terrain, events=events)
    if mission != "clear" and from_short is not None:
        raise ValueError("The historic short run required a full clearance")
    if from_short is not None and from_agent is not None:
        raise ValueError("Choose only one checkpoint source")
    parent_weights = None
    if from_agent is not None:
        import hashlib
        final = json.loads((from_agent/"final.json").read_text(encoding="utf-8"))
        source = from_agent / "agent.npz"
        if routed:
            prior_meta=json.loads((from_agent/"clock.json").read_text(encoding="utf-8"))
            frontier.restore_navigation(prior_meta)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        sig = frontier.signature(train.cuda_source(frontier))
        # The previous 360-day policy has the same heads and input layout
        # except for the six formerly unused compass inputs. Reject all
        # other mismatches, including old short-horizon checkpoints.
        legacy = (sig == "6a55a26a1f32a739770fe6c5c309f61af3822a65db24bed783c74208784bfbaf"
                  and final["arena_signature"] == "23c1921e7cb9911a7dcb8b02768d2f43790b4d4e80605342acc4d038f3006aaa"
                  and digest == "191e8e6e4a36ea193025c72a1c863a416b556ceb64307e47066cce2bf347fa96")
        if final["arena_signature"]!=sig and not legacy:
            raise ValueError("Incompatible checkpoint. Check map, observations and actions.")
        if seed==final["seed"] or ((seed^0xE9A4F73D)|(1<<31))==final["holdout_seed"]:
            raise ValueError("Continuation requires a new seed and holdout")
        with np.load(source,allow_pickle=False) as ck:
            w1,w2=ck["w1"],ck["w2"]
        if w1.shape!=(frontier.BANKS,32,32) or w2.shape!=(frontier.BANKS,32,16):
            raise ValueError("Wrong network shape")
        parent_weights=np.hstack(
            (w1.reshape(frontier.BANKS,1024),w2.reshape(frontier.BANKS,512)))
        if parent_weights.dtype!=np.float32 or not np.isfinite(parent_weights).all():
            raise ValueError("Invalid checkpoint")
        if legacy:
            parent_weights[0,:1024].reshape(32,32)[[22,23,28,29,30,31]]=0
        print("Parent",source,digest,"new movement inputs",legacy,flush=True)
    if diverse:
        from march_diversity import Archive, finish_score, training_score

        archive = Archive(guardian=mission=="mizrael")
    starts = (0, 123, 197, 271, 600) if diverse else STARTS
    # Cold NVRTC builds must never consume the PPO stage or the time
    # allocated for comparing two training settings.
    preparation_start = clock()
    extra = "\n" + Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
    machine = Cuda()
    try:
        setup = opts("")
        src = train.cuda_source(frontier)
        for suffix in ("", extra):
            compile_module(src + suffix, machine.sm,
                           [f"-DREST_HP={setup.rest_hp}", f"-DCAST_HP={setup.cast_hp}"])
    finally:
        machine.close()
    if routed and from_agent is None:
        route_lib=march_routes.prepare()
    preparation = clock() - preparation_start
    print("GPU preparation", round(preparation,3), "s before training", flush=True)
    start = clock()
    gen_base = cycle_base = 0
    previous = None
    carry = []
    if from_short is not None:
        import shutil
        previous=json.loads((from_short/"clock.json").read_text())
        if not diverse or (seed,duration)!=(previous["seed"],previous["duration"]):
            raise ValueError("Keep the original seed, training clock and search mode")
        # A bitwise check includes the map, roster, all features and masks.
        original_limits=(frontier.MAX_DAYS,frontier.LIMIT)
        if original_limits!=(360,9600):
            raise ValueError("The continuation expects a 360-day horizon")
        try:
            frontier.MAX_DAYS,frontier.LIMIT=245,6200
            sig=frontier.signature(train.cuda_source(frontier))
        finally:
            frontier.MAX_DAYS,frontier.LIMIT=original_limits
        if sig!=previous["signature"] or (from_short/"final.json").exists():
            raise ValueError("Not a compatible unfinished search")
        start=previous["start"]
        if abs(clock()-start-datetime.now(timezone.utc).timestamp()+
               datetime.fromisoformat(previous["start_utc"]).timestamp())>10:
            raise ValueError("Training must continue on the same machine and clock")
        if not 0<clock()-start<duration-45:
            raise ValueError("Insufficient time within the original budget")
        carry=[json.loads(line) for line in (from_short/"curve.jsonl").read_text().splitlines() if line.endswith("}")]
        gen_base=max(q.get("generation",0) for q in carry)
        cycle_base=max(q.get("cycle",0) for q in carry)
    out.mkdir(parents=True, exist_ok=False)
    print(faction, "on GPU", out, "seed", seed, "budget", duration, "s", "objective", mission, "days/decisions/min wins", days, limit, min_wins, flush=True)
    seed_rng = np.random.default_rng(seed)
    meta = dict(
        start=start,
        start_utc=datetime.now(timezone.utc).isoformat(),
        duration=duration,
        seed=seed,
        signature=frontier.signature(train.cuda_source(frontier)),
        objective=mission,
        faction=faction,
        hero=frontier.board.UNITS[frontier.board.ACADEMY.hero].key,
        lord=lord, start_party=frontier.board.start_metadata(),
        terrain=terrain, landscape=frontier.board.terrain_metadata(), scenario_events=frontier.scenario_config(),
        merchant=frontier.gear_rules.sale_metadata(frontier.GEAR,frontier.board),
        territory=frontier.board.territory_metadata(),
        warrior_regen_pct=frontier.WARRIOR_REGEN,
        initialization="fresh" if from_agent is None and from_short is None else "resume",
        days=frontier.MAX_DAYS,limit=frontier.LIMIT,min_wins=frontier.MIN_WINS, profile=profile, observations=observations,
        target=0.90,
        stages=dict(zip(STAGES, starts)),
        diverse=diverse,
        reference_seconds=1800,preparation_seconds=preparation,
    )
    reserved = 6.00

    def nextseed():
        return int(seed_rng.integers(1 << 31))

    def save_json(name, v):
        temp = out / (name + ".tmp")
        temp.write_text(json.dumps(v, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(out / name)

    def record(v):
        with (out / "curve.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(v, ensure_ascii=False), file=f)

    def save(name, w):
        assert np.isfinite(w).all()
        np.savez(
            out / (name + ".npz"),
            w1=w[:, :1024].reshape(frontier.BANKS, 32, 32),
            w2=w[:, 1024:].reshape(frontier.BANKS, 32, 16),
        )

    def weights(name):
        with np.load(out / (name + ".npz")) as z:
            return np.concatenate([z[k].reshape(frontier.BANKS, -1) for k in ("w1", "w2")], axis=1)

    def elapsed():
        return clock() - start

    def left():
        return duration - elapsed()

    def initial():
        save_json("clock.json", meta)
        if routed:
            allowance=min(132.,duration*.40)
            route,route_base=march_routes.train_routes(route_lib,nextseed(),start+allowance,record,start)
            meta.update(route,signature=frontier.signature(train.cuda_source(frontier)))
            save_json("clock.json",meta)
        init_start=elapsed()
        params = [
            (
                "--updates 640 --entropy .037 --final-entropy .001 --gae .994 --lr .013 --final-lr .002 --vf .036",
                {},
            ),
            (
                "--updates 528 --entropy .025 --final-entropy .0003 --gae .990 --lr .015 --final-lr .002",
                {
                    0: [3, 0, 0, 0, 0, 0, 0, 0, 1.5],
                    1: [2, 1.5, 1, 0.5, 0, 0.2, 2, -1, -0.25],
                    2: [-1, 0, 0, 0, 0, 0, 0, 0, -1],
                    3: [3, 0, 0, 0, 4, 2, 0, 3, -2],
                    5: [0, 1, 0, 0, 0, 0, 0, 0, 0],
                    9: [0, 2, 2, 1, -1, -1, -1, -1, 0],
                    11: [1, 0, 0, 0, 0, 0, 0, 0, 0],
                    12: [0, 0, 0, 0, 0, 0, -2, -2, -6],
                },
            ),
            (
                "--updates 544 --entropy .025 --final-entropy .0003 --gae .990 --lr .015 --final-lr .002",
                {
                    0: [2, 0, 0, 0, 0, 0, 0, 0, 0],
                    1: [1, 0.8, 0.5, 0.3, 0.2, 0, 1.2, -1, 0],
                    2: [-1, 0, 0, 0, 0, 0, 0, 0, -1],
                    3: [2, 0, 0, 0, 2, 1, 0, 1, -1],
                    9: [0, 1, 1, 1, 0, 0, 0, 0, 0],
                    11: [1, 0, 0, 0, 0, 0, 0, 0, 0],
                    12: [0, 0, 0, 0, 0, 0, -1, -1, -3],
                },
            ),
            (
                "--updates 600 --entropy .029 --final-entropy .0005 --gae .992 --lr .013 --final-lr .002",
                {
                    0: [3, 0, 0, 0, 0, 0, 0, 0, 1.5],
                    1: [2, 1.5, 1, 0.5, 0, 0.2, 2, -1, -0.25],
                    2: [-1, 0, 0, 0, 0, 0, 0, 0, -1],
                    3: [3, 0, 0, 0, 4, 2, 0, 3, -2],
                    5: [0, 1, 0, 0, 0, 0, 0, 0, 0],
                    9: [0, 2, 2, 1, -1, -1, -1, 0, 0],
                    11: [1, 0, 0, 0, 0, 0, 0, 0, 0],
                    12: [0, 0, 0, 0, 0, 0, -2, -2, -6],
                },
            ),
            ("--updates 576 --entropy .021 --final-entropy .0003 --gae .986 --lr .012 --final-lr .002", {}),
        ]
        if warm:
            import march_priors
            # The opening comparison and all PPO updates share the clock.
            params=[("--updates 240 --entropy .006 --final-entropy .0003 --gae .997 --lr .003 --final-lr .0003",{})
                    for _ in range(4)]
            if scaled:
                rates=(.000018,.000009) if quick else (.000025,.000009,.00005,.000012)
                schedule="--updates 80 --control 512" if quick else "--updates 112"
                params=[(f"{schedule} --entropy .00008 --final-entropy .00001 --gae .9995 --gamma .9999 "
                         f"--lr {lr} --final-lr .000002 --vf .002", {}) for lr in rates]
        for j, (cfg, prior) in enumerate(params):
            if j and elapsed()-init_start > min(222, duration * 0.23):
                break
            actor_start=elapsed()
            p = opts(cfg + " --seed " + str(nextseed()))
            g = train.Run(p,arena=frontier)
            try:
                begin(g, prior)
                if warm:
                    generator=np.random.default_rng(nextseed())
                    random_base=download(g)
                    choices=[]
                    draws=(nextseed(),nextseed())
                    for h in range(10 if routed else 32 if quick else 16):
                        trial_start=elapsed()
                        params0=(march_priors.focused(generator) if scaled and h%5
                                 else march_priors.draw(generator))
                        if quick:
                            # Stratify the initial actor weights across opening
                            # budgets to avoid missing sparsely drawn amounts.
                            params0["reserve"]=5+(h*7+j)%11
                            scale=(1.5,2.4)[j]
                        else:
                            scale=((1.25,1.9,1.5,2.4) if scaled else (.65,.43,.85,.55))[j]
                        if routed:
                            params0=meta["route_plan"]
                            if h>=3:
                                dummy=np.zeros(len(meta["patrol_preferences"]),np.float32)
                                params0,_=march_routes.variation(params0,dummy,generator)
                            # Carry the actual winner, including the small
                            # weights that decide ties between fallback hires.
                            scale=(2.,3.8,6.)[(h+j)%3]
                            w0=march_routes.propose(route_base if h<3 else random_base,params0,scale)
                        else:
                            if faction!="legions":
                                params0=march_priors.native(params0,faction,generator,h)
                            w0=march_priors.propose(random_base,params0,scale=scale)
                        load(g,w0)
                        pair=[g.control(a,k) for a,k in zip((1,0),draws)]
                        score=objective(pair,0,profile=profile)
                        choices.append((score,w0,params0,scale))
                        record(dict(phase="opening",actor=j,candidate=h,elapsed=elapsed(),score=score,
                                    seconds=elapsed()-trial_start,
                                    params=params0,scale=scale,greedy=compact(pair[0]),sampled=compact(pair[1]),
                                    steps=sum(v["steps"] for v in pair)))
                    _,w0,params0,scale=max(choices,key=lambda v:v[0])
                    load(g,w0)
                    prior=dict(scale=scale,params=params0)
                    save(f"initial_{j}_prior",w0)
                elif prior:
                    feature_bias(g,j)
                name = f"initial_{j}"
                save_json(
                    name + ".json",
                    {"args": vars(p), "init": prior, "gpu": g.gpu.name, "build": g.gpu.build_id},
                )
                best = -float("inf")
                for i in range(0, p.updates, 16):
                    f = min(1.0, i / (p.updates * 0.85))
                    n = min(16, p.updates - i)
                    m = g.chunk(
                        i, n, p.entropy * (1 - f) + p.final_entropy * f, p.lr * (1 - f) + p.final_lr * f
                    )
                    pair = [g.control(a, nextseed()) for a in (1, 0)]
                    rank = 0.40 * merit(pair[0], profile) + 0.60 * merit(pair[1], profile)
                    if rank > best:
                        best = rank
                        save(name + "_best", download(g))
                    record(
                        dict(
                            phase="ppo",
                            actor=j,
                            update=i + n,
                            elapsed=clock() - start,
                            steps=m["steps"],
                            seconds=m["seconds"],
                            train=compact(m),
                            greedy=compact(pair[0]),
                            sampled=compact(pair[1]),
                            score=rank,
                        )
                    )
                    if (i + n) % 128 == 0 or i + n == p.updates:
                        print(
                            "PPO",
                            j,
                            i + n,
                            "t",
                            round(clock() - start, 2),
                            "M/s",
                            round(m["steps_per_second"] / 1e6, 1),
                            "greedy/sampled",
                            *[round(q["win_rate"] * 100, 2) for q in pair],
                            "fights",
                            *[round(q["fights_won"], 2) for q in pair],
                            flush=True,
                        )
                    if elapsed()-init_start > min(233, duration * 0.24) or (elapsed()-actor_start>49 and i>=63):
                        break
                save(name, download(g))
            finally:
                g.close()
        print("Initial population ready", clock() - start, flush=True)

    if from_agent is not None:
        if routed:
            meta["patrol_preferences"]=prior_meta["patrol_preferences"]
            if observations=="planning":
                meta["goal_contexts"]=prior_meta["goal_contexts"]
        meta.update(continued_from=from_agent.name,parent_sha256=digest,previous_signature=final["arena_signature"],
                    new_compass_inputs=legacy,days=frontier.MAX_DAYS,limit=frontier.LIMIT,optimizer_reset=True)
        save_json("clock.json",meta)
        save("initial_parent",parent_weights)
    elif previous is None:
        initial()
    else:
        meta.update(start_utc=previous["start_utc"],continued_from=from_short.name,
                    previous_signature=previous["signature"],extension_seconds=elapsed(),
                    days=frontier.MAX_DAYS,limit=frontier.LIMIT)
        for file in from_short.glob('initial_*.json'):
            shutil.copyfile(file,out/file.name)
        for file in from_short.glob('limits_*.json'):
            shutil.copyfile(file,out/file.name)
        for file in from_short.glob('screen_*.jsonl'):
            shutil.copyfile(file,out/file.name)
        with (out/"curve.jsonl").open("w",encoding="utf-8") as f:
            for q in carry:
                print(json.dumps(q,ensure_ascii=False),file=f)
        record(dict(phase="horizon",elapsed=elapsed(),days=frontier.MAX_DAYS,decisions=frontier.LIMIT))
        save_json("clock.json",meta)
        # Keep a pool from this same experiment. Ratings do not transfer.
        inputs=["current","leading","minute_24","minute_21","minute_27","limits_checkA","clear_first"]
        for label in inputs:
            file=from_short/(label+".npz")
            if not file.exists():continue
            try:
                with np.load(file) as z:
                    value=np.concatenate([z[k].reshape(frontier.BANKS,-1) for k in ("w1","w2")],axis=1)
            except Exception:
                if label!="current":raise
                continue
            save("initial_"+label,value)
        print("Extended limits",elapsed(), "s from",gen_base,"generations",flush=True)
    p = opts(
        "--seed 567876 --batch 1536 --updates 400 --epochs 3 --vf .003 --gae .99 --control 192 --holdout 65536"
    )
    stage = 3 if previous is not None or from_agent is not None else 0
    rng = np.random.default_rng(seed + OFFSETS[stage])

    def key():
        return int(rng.integers(1 << 31))

    def rank_pair(pair, weight=0.5):
        if mission == "mizrael":
            return objective(pair, stage, weight, profile)
        if previous is not None or from_agent is not None:
            # Prioritize actual complete campaigns. Earlier shaping could
            # prefer attacking a capital even with many armies left alive.
            a,b=pair
            def focus(x):
                return (280*x["win_rate"]+12*x["cleared_others"]+7*x["beat_mizrael"]
                        +.56*x["fights_won"]-.03*x["totals"]["deaths"]/x["episodes"])
            return (1-weight)*focus(a)+weight*focus(b)-50*abs(a["win_rate"]-b["win_rate"])
        base = objective(pair, stage, weight)
        if not diverse:
            return base
        return base + (1 - weight) * training_score(pair[0], stage) + weight * training_score(pair[1], stage)

    samples = {}
    sites=len(frontier.board.CAMPS)
    summed=6+len(frontier.SQUADS)

    def simulate(mode, n, seed):
        if n > 2048:
            # Keep individual GPU dispatches short on Windows, even for
            # 65,536 long episodes. The RNG uses absolute episode indices.
            batch=2048
            assert not n % batch
            if batch not in samples:
                samples[batch]=g.gpu.prepare("sample",batch//p.threads,p.threads,g.dist,g.greedy,g.counts,g.index,g.seed,g.eval_mode)
            g.gpu.clear(g.counts,g.counter_bytes)
            g.seed.value=seed
            g.eval_mode.value=mode
            for first in range(0,n,batch):
                g.index.value=first
                samples[batch]()
            return train.metrics(g.gpu.download(g.counts,len(g.counters),np.uint64),n,arena=frontier)
        if n not in samples:
            samples[n] = g.gpu.prepare(
                "sample", n // p.threads, p.threads, g.dist, g.greedy, g.counts, g.index, g.seed, g.eval_mode
            )
        p.control = n
        g.sample = samples[n]
        return g.control(mode, seed)

    def eval_pair(w, n, seeds=None):
        load(g, w)
        return [simulate(mode, n, key() if seeds is None else seeds[mode]) for mode in (1, 0)]

    legal = frontier.action_mask()
    banks = np.searchsorted(frontier.PHASES, np.arange(frontier.STATES), side="right") - 1

    def diagnose(w):
        if stage < 2:
            return None
        bweights = np.array(
            [0.22, 2.1, 1.9, 1.7, 1.5, 0.4, 1.6, 1.5, 0.25, 0.6, 0.25, 2.0, 0.65, 0.45, 1.0, 1.35]
            if stage == 3
            else [0.45, 0.95, 1.0, 1.5, 1.0, 0.2, 1.6, 0.65, 0.25, 0.4, 0.1, 0.2, 6.8, 0.5, 1.2, 0.9]
        )
        bweights = menu_weights(bweights, civic=bweights[9], town=bweights[9])
        ts = clock()
        load(g, w)
        g.gpu.clear(freqptr, 6 * frontier.STATES * 4)
        g.gpu.clear(missptr, 5 * sites * 4)
        g.gpu.clear(sumptr, summed * 4)
        for a in (1, 0):
            evp.value = a
            keyp.value = key()
            observe()
        f = g.gpu.download(freqptr, (6, frontier.STATES), np.uint32).astype("d")
        miss = g.gpu.download(missptr, (5, sites), np.uint32).astype(int)
        totals = g.gpu.download(sumptr, summed, np.uint32).astype(int)
        assert totals[5] == f[:5].sum() and totals[:5].sum() == 2 * p.batch
        counts = f[:5].sum(axis=0)
        # Explore choices seen disproportionately often in failures or just before a stall.
        wrong = f[1:5].sum(axis=0)
        base = totals[0] / (2 * p.batch)
        importance = (np.maximum(wrong - (1 - base) * counts, 0) + 0.7 * f[5] + 0.02 * counts) ** 0.5
        importance[legal.sum(1) < 2] = 0
        active = np.flatnonzero(importance)
        ids = banks[active]
        mass = np.bincount(ids, weights=importance[active], minlength=frontier.BANKS)
        weights = importance[active] / mass[ids] * bweights[ids]
        cdf = np.cumsum(weights / weights.sum())
        record(
            dict(
                phase="sampling",
                elapsed=elapsed(),
                steps=int(totals[5]),
                episodes=p.batch * 2,
                seconds=clock() - ts,
                outcomes=totals[:5].tolist(),
                defeats=totals[6:].tolist(),
                missing=miss.tolist(),
                top_states=active[np.argsort(importance[active])[-15:]].tolist(),
            )
        )
        return active, cdf, counts

    def fine(w, level, cycle, secs):
        # A small PPO continuation starts with clean Adam moments on fresh trajectories.
        p.seed = key()
        g.start()
        load(g, w)
        high = level > 0.80
        if stage == 4 or (diverse and level > 0.30):
            lr = float(rng.choice([0.0000008, 0.000002, 0.000004, 0.00001]))
            entropy, length, stride = 0.00008, 96, 8
        elif stage == 3:
            lr = float(rng.choice([0.00009, 0.00025, 0.0005, 0.001])) if level > 0.32 else 0.0012
            entropy, length, stride = (0.0003 if high else 0.001), (160 if high else 192), 16
        else:
            lr = 0.00021 if high else (0.0012 if level > 0.06 else 0.0045)
            entropy = 0.0003 if high else (0.001 if level > 0.06 else 0.008)
            length, stride = (144 if high else 304), 16
        champion = None
        rank = -np.inf
        until = min(start + meta["duration"] - 2, clock() + secs)
        for i in range(0, length, stride):
            if clock() > until - 0.65:
                break
            ratio = 1 - 0.90 * i / length
            m = g.chunk(i, stride, entropy * ratio, lr * ratio)
            pair = [simulate(a, 2048, key()) for a in (1, 0)]
            a = rank_pair(pair)
            record(
                dict(
                    phase="ppo",
                    cycle=cycle,
                    update=i + stride,
                    seed=p.seed,
                    lr=lr * ratio,
                    entropy=entropy * ratio,
                    elapsed=elapsed(),
                    steps=m["steps"],
                    seconds=m["seconds"],
                    train=compact(m),
                    greedy=compact(pair[0]),
                    sampled=compact(pair[1]),
                    score=a,
                )
            )
            if a > rank:
                rank = a
                champion = download(g)
            if (stage == 4 or diverse) and quality(pair) < level - 0.07:
                break
        return champion

    def review(w, n=4096):
        first = eval_pair(w, n)
        return dict(
            greedy=compact(first[0]),
            sampled=compact(first[1]),
            score=rank_pair(first),
            minimum=quality(first),
        )

    def report(w, number):
        trial = review(w, 8192)
        if trial["minimum"] >= 0.90 or (trial["minimum"] >= 0.80 and not (out / "first80.npz").exists()):
            trial["confirmation"] = review(w, 8192)
            for label, cutoff in (("first80", 0.80), ("first90", 0.90)):
                if (
                    min(trial["minimum"], trial["confirmation"]["minimum"]) >= cutoff
                    and not (out / (label + ".npz")).exists()
                ):
                    save(label, w)
                    print(label, round(elapsed(), 2), "s, two windows per mode", flush=True)
        save("best", w)
        a = dict(elapsed=elapsed(), phase="control", optimizer=STAGES[stage], generation=number, **trial)
        if diverse:
            a["archive"] = archive.update(elapsed(), trial["minimum"], save)
        record(a)
        save_json("current.json", a)
        save("current",w)
        print(
            "control",
            round(elapsed(), 2),
            number,
            "win / fights / other / Mizrael / dmg",
            *[round(a[k]["win_rate"] * 100, 3) for k in ("greedy", "sampled")],
            *[
                round(a["greedy"][k], 3)
                for k in ("fights_won", "cleared_others", "reached_mizrael", "beat_mizrael", "mizrael_damage")
            ],
            flush=True,
        )
        return trial

    def train_population():
        nonlocal stage, rng
        gen,cycle=gen_base,cycle_base
        initial_pool = [weights(q.stem) for q in sorted(out.glob("initial_*.npz"))]
        if not initial_pool:
            raise RuntimeError("The initial PPO population is empty")
        if quick and from_agent is None:
            # Try a lower policy temperature immediately, before the first
            # population check. Only actor columns change, not the critic.
            for parent in initial_pool.copy():
                cold=parent.copy()
                logits=cold[:,1024:].reshape(frontier.BANKS,32,16)[:,:,:9]
                logits*=min(2.5,25./max(.01,float(logits.std())))
                initial_pool.append(cold)
        pool = initial_pool.copy()
        champion = max(pool, key=lambda w: rank_pair(eval_pair(w, 1024)))
        quality_now = report(champion, gen)
        record_score = quality_now["score"]
        best_w = champion
        save("leading", champion)
        save("selection_start", champion)
        support = diagnose(champion) if stage>=2 else None
        propose = proposal_generator(stage, rng)
        checkpoint_at = 180*(1+int(elapsed()//180)) if previous is not None else 180
        level = quality_now["minimum"]
        nxt = elapsed() + 7
        tune = elapsed() + (0 if from_agent is not None else 46)
        while left() > reserved:
            # In diversity mode, a stalled search enters adaptive exploration
            # even if it has no victories. Refinement still requires success.
            advance = stage < 4 and elapsed() >= starts[stage + 1] * duration / 1800
            if diverse:
                advance = (advance and (stage < 3 or level >= 0.40)) or (
                    stage == 2 and level > 0.08 or stage == 3 and level > 0.70
                )
            else:
                advance = advance and (
                    stage < 2 or stage == 2 and level >= 0.10 or stage == 3 and level >= 0.75
                )
            if advance:
                stage += 1
                rng = np.random.default_rng(seed + OFFSETS[stage])
                propose = proposal_generator(stage, rng)
                pool = initial_pool + [champion, best_w]
                if diverse:
                    pool.extend(e[1] for e in archive.cells.values())
                champion = max(pool, key=lambda w: rank_pair(eval_pair(w, 4096 if stage == 4 else 1024)))
                quality_now = report(champion, gen)
                level = quality_now["minimum"]
                best_w = champion
                save(STAGES[stage] + "_start", champion)
                record_score = quality_now["score"]
                support = diagnose(champion)
                nxt = elapsed() + 7
                tune = elapsed() + 46
                print("Stage", STAGES[stage], round(elapsed(), 2), flush=True)
            gen += 1
            n, pop, keep = widths(stage, level)
            if left() < 3.0:
                pop = 8
            candidates = pool.copy()
            if scaled:
                # Vary probabilities without changing argmax, including when
                # only one action-selection mode can complete the mission.
                child=champion.copy()
                actor=child[:,1024:].reshape(frontier.BANKS,32,16)[:,:,:9]
                gain=float(rng.choice([.83,1.25,1.65,2.25]))
                actor*=min(gain,25./max(.01,float(actor.std())))
                candidates.append(child)
            # Optional challengers are only numerical network weights. They
            # must originate from this run, match its signature and compete
            # under the same seeds and costs as every other candidate.
            if gen%3==0:
                for challenge in sorted(out.glob("challenge_*.npz"))[:3]:
                    with np.load(challenge,allow_pickle=False) as ck:
                        w=ck["weights"]
                        if str(ck["signature"])!=meta["signature"] or int(ck["seed"])!=seed:
                            raise ValueError("Challenger from a different run")
                        if w.shape!=champion.shape or w.dtype!=np.float32 or not np.isfinite(w).all():
                            raise ValueError("Invalid challenger weights")
                    candidates.append(w)
                    record(dict(phase="intervention",elapsed=elapsed(),file=challenge.name,generation=gen))
                    challenge.rename(challenge.with_name("seen_"+challenge.name))
            if not any(w is champion for w in candidates):
                candidates.append(champion)
            if level < 0.2 and gen % 6 == 0:
                candidates.append(initial_pool[rng.integers(len(initial_pool))])
            if gen % 7 == 0 and best_w is not champion:
                candidates.append(best_w)
            if stage >= 2 and gen % 5 == 0:
                for k in range(2):
                    alt = champion.copy()
                    orig = initial_pool[rng.integers(len(initial_pool))]
                    bi = menu_bank(rng.choice([0, 1, 2, 3, 4, 6, 7, 9, 11, 12, 16, 17]))
                    alt[bi] = orig[bi]
                    candidates.append(alt)
            propose_child = partial(
                propose, level=level, health=quality_now["greedy"], support=support
            )
            while len(candidates) < pop:
                if diverse:
                    child = archive.propose(
                        rng,
                        pool,
                        champion,
                        level,
                        elapsed(),
                        propose_child,
                    )
                    candidates.append(child)
                else:
                    candidates.append(propose_child(pool))
            tick = clock()
            rated = []
            # Common random numbers for comparisons only, resampled every generation.
            draws = (key(), key()) if stage == 4 or diverse else None
            steps = 0
            for w in candidates:
                if left() < 2.1:
                    break
                pair = eval_pair(w, n, draws)
                steps += sum(x["steps"] for x in pair)
                rated.append((rank_pair(pair, 0.28 if level < 0.18 else 0.48), w, pair))
            if not rated:
                break
            secs = clock() - tick
            rated.sort(key=lambda t: t[0], reverse=True)
            if diverse:
                archive.observe(rated)
            pool = [r[1] for r in rated[:keep]]
            find = max(
                rated,
                key=lambda it: (
                    it[2][0]["beat_mizrael"],
                    it[2][0]["mizrael_damage"] * it[2][0]["reached_mizrael"],
                    it[2][0]["reached_mizrael"],
                    it[0],
                ),
            )
            if stage >= 2 and not any(w is find[1] for w in pool):
                pool[-1] = find[1]
            if mission=="clear" and stage == 4 and gen % 3 == 0 and len(pool) > 1:
                alternative = max(
                    rated, key=lambda it: it[0] + 55 * (it[2][0]["beat_elite"] + it[2][1]["beat_elite"])
                )
                if not any(w is alternative[1] for w in pool):
                    pool[-2] = alternative[1]
            score, leader, pair = rated[0]
            record(
                dict(
                    phase="selection",
                    optimizer=STAGES[stage],
                    generation=gen,
                    best_combat=compact(find[2][0]),
                    steps=steps,
                    seconds=secs,
                    candidates=len(rated),
                    size=n,
                    elapsed=elapsed(),
                    score=score,
                    greedy=compact(pair[0]),
                    sampled=compact(pair[1]),
                )
            )
            if elapsed() > nxt and left() > 2.1:
                contenders = [champion] + [k for k in pool[:3] if k is not champion]
                # Compare the leaders on fresh samples to avoid selection by one lucky small batch.
                comparison_seeds = (key(),key()) if from_agent is not None or mission=="mizrael" else None
                ranked = [(rank_pair(eval_pair(k, 8192 if level > 0.75 else 2048, comparison_seeds)), k) for k in contenders]
                champion = max(ranked, key=lambda x: x[0])[1]
                quality_now = report(champion, gen)
                if left() > 3.5:
                    support = diagnose(champion)
                level = quality_now["minimum"]
                if quality_now["score"] > record_score:
                    best_w = champion
                    record_score = quality_now["score"]
                    save("leading", best_w)
                if elapsed() >= checkpoint_at:
                    save(f"minute_{checkpoint_at // 60:02d}", champion)
                    checkpoint_at += 180
                nxt = elapsed() + 7
            if elapsed() > tune and left() > 10:
                cycle += 1
                base = champion if cycle % 3 else pool[0]
                other = fine(base, level, cycle, min(10, left() - 5))
                if other is not None:
                    pool.append(other)
                    save("latest_tune", other)
                tune = elapsed() + (32 if level < 0.8 else 30)
        # Choose the weights before seeing the independent final samples.
        if left() > 1.2:
            winners = [champion, best_w] + pool[:2]
            if from_agent is not None:
                winners.append(parent_weights)
            for label in ("first90", "first80"):
                if (out / (label + ".npz")).exists():
                    winners.append(weights(label))
                    break
            if diverse:
                draws=(key(),key()) if from_agent is not None or mission=="mizrael" else None
                finalists = [(finish_score(eval_pair(w, 16384, draws)), w) for w in winners]
                top = max(finalists, key=lambda t: t[0])
                # If full victories never occurred, use progress as a tiebreaker.
                champion = top[1] if top[0]>0 else best_w
            else:
                champion = max(winners, key=lambda w: rank_pair(eval_pair(w, 16384)))
        save("agent", champion)
        load(g, champion)
        end_train = elapsed()
        holdout_seed = (seed ^ 0xE9A4F73D) | (1 << 31)
        val = [simulate(mode, p.holdout, holdout_seed) for mode in (1, 0)]
        end = elapsed()
        result = dict(
            start_utc=meta["start_utc"],
            finished_utc=datetime.now(timezone.utc).isoformat(),
            arena_signature=meta["signature"],
            objective=mission, faction=faction, hero=meta["hero"], warrior_regen_pct=frontier.WARRIOR_REGEN,
            days=frontier.MAX_DAYS, limit=frontier.LIMIT, min_wins=frontier.MIN_WINS, profile=profile, observations=observations,
            initialization=meta["initialization"], scenario_events=meta["scenario_events"],
            seed=seed,
            device=g.gpu.name,
            stage=STAGES[stage],
            budget=meta["duration"],
            before_final_check=end_train,
            elapsed=end,
            generations=gen,
            tuning_cycles=cycle,
            holdout_seed=holdout_seed,
            greedy=val[0],
            sampled=val[1],
        )
        save_json("final.json", result)
        if mission=="mizrael":
            # Preserve exact CUDA tie breaking for paired CPU measurements.
            np.save(out/"actions.npy",g.gpu.download(g.greedy,frontier.STATES,np.int32),allow_pickle=False)
        print("FINAL", round(end, 3), [q["win_rate"] for q in val], flush=True)

    g = train.Run(p, arena=frontier,extra_cuda=extra)
    try:
        g.start()
        freqptr = g.gpu.alloc(6 * frontier.STATES * 4)
        missptr = g.gpu.alloc(5 * sites * 4)
        sumptr = g.gpu.alloc(summed * 4)
        keyp = U(1)
        evp = I(1)
        observe = g.gpu.prepare(
            "distribution_counts",
            p.batch // 32,
            32,
            g.dist,
            g.greedy,
            g.path,
            freqptr,
            missptr,
            sumptr,
            keyp,
            evp,
        )

        train_population()
    finally:
        g.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=202612270)
    parser.add_argument("--seconds", type=int, default=3600, help="Total time shared by all search stages.")
    parser.add_argument("--objective", choices=frontier.OBJECTIVES, default="clear",
                        help="Win by clearing all squads or defeating Mizrael.")
    parser.add_argument("--faction", choices=frontier.FACTIONS, default="legions")
    parser.add_argument("--hero", default="auto", help="Solo hero. Auto follows the selected lord.")
    parser.add_argument("--lord", choices=tuple(frontier.magic_rules.LORDS), default="warrior")
    parser.add_argument("--terrain", choices=("flat", "mixed"), default="mixed")
    parser.add_argument("--days", type=int, default=360, help="Episode day limit")
    parser.add_argument("--decisions", type=int, default=9600, help="Combined strategic and tactical action cap")
    parser.add_argument("--min-wins", type=int, default=0, help="Previous victories needed to open the Imperial gate")
    parser.add_argument("--observations", choices=frontier.VIEWS, default="standard")
    parser.add_argument("--profile", choices=("baseline","preparation","portfolio","scaled","fast"), default="baseline",
                        help="Population and checkpoint ranking before consistent victories")
    parser.add_argument("--output", type=Path, help="New directory for this run, created on start.")
    parser.add_argument("--from-short",type=Path,help="Continue a stopped 245-day job without resetting the wall budget")
    parser.add_argument("--from-agent",type=Path,help="Start a new time budget from the final agent of this completed run")
    parser.add_argument(
        "--diverse", action="store_true", help="Archive army profiles and broaden search on a plateau."
    )
    frontier.event_rules.option(parser)
    args = parser.parse_args()
    if args.seconds <= 0 or not 0 <= args.seed < 2**31:
        parser.error("Use a positive time budget and seed in [0, 2**31).")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or Path(__file__).resolve().parent / "runs" / f"march80_{stamp}"
    if output.exists():
        parser.error(f"Choose a new directory. {output} already exists.")
    os.environ["NUMBERGRID_COMET_VIEW_SCOPE"] = os.environ.get("COMET_PROJECT_NAME", "march80-"+args.objective)
    run(output.resolve(), args.seed, args.seconds, diverse=args.diverse,from_short=args.from_short,
        from_agent=args.from_agent,mission=args.objective,days=args.days,limit=args.decisions,min_wins=args.min_wins,profile=args.profile,
        observations=args.observations,faction=args.faction,hero=args.hero,lord=args.lord,terrain=args.terrain,
        events=frontier.event_rules.read(args.events))


if __name__ == "__main__":
    main()
