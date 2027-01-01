"""Independent, CPU-only checks of exported Legions runs and the Duke lineage."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from saga_index import read, summarize
from saga_rules import MAP_DIR, NAMES, DUKE_REWARDS, OPENING_REWARDS, TOWN_PROFILES, TOWN_DUKE_REWARDS
import saga_carry as carry


def require(test, message):
    if not test:
        raise ValueError(message)


def verify_decisions(archive, replay):
    rows = archive["rows"]
    require(rows.dtype == np.uint64 and rows.shape == (replay["rows"], 88), "Bad trace dimensions")
    require(hashlib.sha256(rows.tobytes()).hexdigest() == replay["sha256"], "Trace hash mismatch")
    days = (rows[:, 0] >> 8) & 4095
    require(days[0] == 1 and days[-1] == replay["day"] and (days[1:] >= days[:-1]).all(),
            "Invalid chronology")
    end = list(map(int, rows[-1]))
    for key, actual in (("reason", end[5] & 0xffffffff), ("won", end[86] & 1),
                        ("day", end[5] >> 32), ("skills", end[8] >> 32),
                        ("level", (end[50] >> 40) & 255), ("steps", end[0] >> 34),
                        ("victories", end[56] >> 32), ("duke", end[80] & 0xffffffff),
                        ("beth", end[80] >> 32), ("ai_battles", end[81] & 0xffffffff),
                        ("casts", end[82] & 0xffffffff), ("key", end[84] & 0xffffffff),
                        ("pass", end[84] >> 32), ("towns", end[57] & 0xffffffff)):
        require(actual == replay[key], f"Terminal state disagrees with {key}")
    kind = rows[:, 0] & 255
    require(kind[-1] == 17 and np.count_nonzero(kind == 17) == 1, "Missing or premature end")
    acts = rows[kind == 24]
    require(np.array_equal(acts[:, 0] >> 34, np.arange(1, replay["steps"] + 1)),
            "Non-contiguous action indices")
    visited, legal = archive["visited"], archive["legal"].astype(int)
    require(np.array_equal(np.unique(visited), visited) and len(visited) == len(legal),
            "Malformed policy table")
    require(((legal > 0) & (legal <= 511)).all(), "Invalid mask")
    decisions = acts[:, 5]
    primary = decisions & 0xffffffff
    switches = acts[(primary >= 2048) & (primary < 4096)]
    parties = len(replay["scenario"]["controlled"])
    require(len(switches) == replay["switches"] and 1 <= parties <= 6, "Wrong party count")
    # Rebuild the legal commander menu from the live world, independently
    # of the neural mask. Dead, absent and resting parties keep their IDs.
    commands = rows[kind == 56]
    require(((commands[:, 5] & 0xffffffff) < parties).all(), "Inactive commander")
    for j in range(6):
        state = switches[:, 50 + j]
        available = ((state & 65535) > 0) & (((state >> 16) & 65535) > 0)
        available &= (((state >> 32) & 255) == 1) & (((switches[:, 56] >> j) & 1) == 0)
        require(np.array_equal(available, (switches[:, 5] >> j) & 1),
                f"Commander {j} availability disagrees with switch menu")
        selected = commands[(commands[:, 5] & 0xffffffff) == j]
        piece = selected[:, 50 + j]
        require((((piece >> 32) & 255) == 1).all() and ((piece & 65535) > 0).all()
                and np.array_equal((piece >> 16) & 65535, selected[:, 5] >> 32)
                and (((selected[:, 7] >> 24) & 255) == j).all(), "Wrong selected party or movement")
    nested = acts[acts[:, 6] != 0, 6]
    states = np.r_[primary, nested // 9]
    choices = np.r_[decisions >> 32, nested % 9].astype(int)
    idx = np.searchsorted(visited, states)
    require((idx < len(visited)).all() and np.array_equal(visited[idx], states), "Missing policy row")
    require(((choices >= 0) & (choices < 9)).all() and ((legal[idx] >> choices) & 1).all(),
            "Choice outside legal set")
    dynamic = acts[:, 73] == 1
    require(dynamic.sum() == replay.get("context_decisions", 0), "Missing context distribution")

    def distribution(probs, mask):
        enabled = ((mask[:, None] >> np.arange(9)) & 1).astype(bool)
        require(probs.shape == enabled.shape and np.isfinite(probs).all()
                and (probs >= -1e-5).all() and np.allclose(probs.sum(1), 1., atol=1e-5)
                and (np.abs(probs[~enabled]) < 1e-5).all(), "Invalid policy probabilities")

    distribution(archive["probabilities"], legal)
    if dynamic.any():
        contextual = acts[dynamic, 64:73].astype(np.uint32).view(np.float32)
        distribution(contextual, legal[idx[:len(acts)][dynamic]])
    return rows


def verify_growth(b, a):
    """Reconstruct earned XP and new ranks from the terminal states."""
    first=b.CARRY
    thresholds={u.level:u.threshold for u in b.UNITS if u.number==70}
    gained=a["xp"].astype(np.int64)-first.get("xp",0)
    require((a["level"]>=first["level"]).all() and (a["level"]<=b.MAX_HERO).all(),
            "Duke level outside the campaign limits")
    for level in range(first["level"],b.MAX_HERO):
        gained+=(a["level"]>level)*thresholds[level]
    require(np.array_equal(gained,a["duke_xp_gained"]) and
            np.array_equal(a["level"]-first["level"],a["duke_level_gains"]) and
            ((a["duke_training_xp"]>=0)&(a["duke_training_xp"]<=gained)).all(),
            "Duke XP or promotion bonus disagrees with actual progression")
    ranks=carry.skills.bit("leadership")|(7<<24)
    mask=first["skill_mask"]
    expected=np.fromiter(((int(x)&ranks&~mask).bit_count() for x in a["skills"]),int)
    require(np.array_equal(a["duke_leadership_gains"],expected),
            "Leadership bonus was paid for an inherited or absent rank")


def verify_outcomes(p, info, board=None):
    r = info["replay"]
    with np.load(p / "outcomes.npz", allow_pickle=False) as archive:
        fields = list(archive["fields"])
        for checkpoint, modes in info["holdout"].items():
            for mode, metrics in modes.items():
                samples = archive[f"{checkpoint}_{mode}"]
                a = dict(zip(fields, samples.T, strict=True))
                require(len(samples) == metrics["episodes"] == info["params"]["holdout"]
                        and int(a["won"].sum()) == metrics["wins"], "Test counts disagree")
                require((a["won"] == (a["reason"] == 7)).all()
                        and ((a["reason"] > 0) & (a["reason"] <= 7)).all()
                        and not a["illegal"].any() and not a["overflow"].any(), "Bad episode")
                require((a["steps"] <= info["limit"]).all() and (a["day"] <= info["days"]).all(),
                        "Oversized episode")
                require(np.isclose(metrics["win_rate"], a["won"].mean()), "Bad victory rate")
                if "duke_rewards" in info:
                    expected=(DUKE_REWARDS if "duke_victory_xp" in info["checks"]
                              else dict(xp=1/32,level=24,leadership=8))
                    if info["params"].get("profile") in TOWN_PROFILES:
                        require(info["mission"]==5 and "duke_victory_xp" in info["checks"],
                                "Incompatible S104 reward program")
                        expected=TOWN_DUKE_REWARDS
                    require(info["duke_rewards"]==expected,
                            "Wrong Duke reward settings")
                    if board is None:
                        from saga_replay import config_from_run
                        board=config_from_run(p,info)
                    verify_growth(board,a)
                if "winning_dukes" in metrics:
                    levels=metrics["winning_dukes"]
                    require(sum(v["count"] for v in levels.values())==metrics["wins"], "Missing winning Duke")
                    for level,stats in levels.items():
                        xp=a["xp"][(a["won"]==1)&(a["level"]==int(level))]
                        require(len(xp)==stats["count"] and stats["max_xp"]==xp.max() and
                                np.isclose(stats["mean_xp"],xp.mean()), "Invalid experience among winners")
                if metrics["wins"]:
                    require(np.isclose(metrics["win_day"], a["day"][a["won"] == 1].mean()),
                            "Wrong victory day")
                else:
                    require(metrics["win_day"] is None, "A failed mission has a win day")
                for column in set(fields) & set(metrics):
                    require(np.isclose(a[column].mean(), metrics[column]), f"Bad mean for {column}")
                if "direct_duke" in fields:
                    require(((a["direct_duke"]<=a["duke"]) & (a["duke"]<=a["victories"])).all(),
                            "Direct battles and total field victories disagree")
                for column in ("day", "towns", "marks", "victories", "boss_peak", "direct_duke"):
                    if "max_" + column in metrics:
                        require(a[column].max() == metrics["max_" + column], f"Bad maximum for {column}")
                if "min_remaining" in metrics:
                    require(a["remaining"].min() == metrics["min_remaining"], "Wrong closest approach")
                if info["mission"] == 4:
                    require((a["won"] <= a["pass"]).all() and (a["pass"] <= a["key"]).all(),
                            "Victory or pass without a key")
                if info["mission"] == 5:
                    require(np.array_equal(a["towns"]==3,a["won"]) and
                            ((a["towns"]>=0)&(a["towns"]<=3)).all(),
                            "S104 victory without simultaneous ownership")
                    for j,key in enumerate(("at_least_one","at_least_two"),1):
                        if key in metrics:
                            require(metrics[key]==np.count_nonzero(a["towns"]>=j),
                                    f"Bad count for {key}")
                if "boss_engaged" in metrics:
                    require(np.isclose(metrics["boss_engaged"], (a["boss_fights"] > 0).mean()),
                            "Bad boss encounter frequency")
                if checkpoint == r["checkpoint"] and mode == r["mode"] and r["kind"] in ("holdout", "attempt"):
                    for column in fields:
                        if column != "rows":
                            require(a[column][r["index"]] == r[column], f"Different episode at {column}")


def verify_continuation(p, info, start):
    """Verify the learner and RNG boundaries without running an extra rollout."""
    origin=info["continuation"]
    parent=Path(origin["parent"])
    previous=read(parent / "final.json")
    transfer=info.get("town_transfer")
    keys=("mission","source","algorithm","limit","days")
    if not transfer:
        keys+=("params","signature")
    require(p.resolve()!=parent.resolve() and read(parent / "start.json")==start
            and info.get("planters","both")==previous.get("planters","both")
            and all(info[k]==previous[k] for k in keys),
            "Continuation source differs from the current mission")
    source=parent / "progress.npz"
    require(hashlib.sha256(source.read_bytes()).hexdigest()==origin["progress_sha256"],
            "Previous learner snapshot changed")
    prev=previous.get("continuation",{})
    offset=prev.get("rng_start",0)+previous["updates"]+sum(
        e["reserved_updates"] for e in previous.get("incomplete",[]))
    require(offset==origin["rng_start"] and
            origin["prior_steps"]==prev.get("prior_steps",0)+previous["training_steps"] and
            origin["prior_seconds"]==prev.get("prior_seconds",0)+previous["seconds"],
            "Inconsistent counters before continuation")
    with np.load(source,allow_pickle=False) as before, np.load(p / "progress.npz",allow_pickle=False) as after:
        if transfer:
            from saga_ppo import params,town_transfer,town_weights
            par=params(5,info["params"]["batch"],info["params"]["control"],info["params"]["holdout"],info["params"]["profile"])
            spec=town_transfer(parent,par)
            require(info["mission"]==5 and info["params"]==vars(par) and spec and
                    transfer==dict(**spec,weights_sha256=hashlib.sha256(
                        town_weights(before["weights"],spec).tobytes()).hexdigest()),
                    "Incorrect transition to the S104 city profile")
        require(int(before["adam_step"])==origin["adam_step"] and
                int(after["adam_step"])==origin["adam_step"]+info["updates"]*info["params"]["epochs"]
                and not np.array_equal(before["weights"],after["weights"]),
                "Optimizer or model did not advance from the previous checkpoint")
        first=json.loads(str(before["record"]))["controls"]
        end=json.loads(str(after["record"]))["controls"]
    controls=episodes=wins=steps=0
    with (p / "curve.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row=json.loads(line)
            controls+=int("validation" in row)
            if info["params"].get("profile") in TOWN_PROFILES:
                t=row["train"]
                targets=t["targets"]
                episodes+=t["episodes"]
                steps+=t["steps"]
                one,two,three=targets["peak"]
                if info["params"]["profile"]=="town-finish":
                    far,mid,near,seen,adjacent=targets["finish"]
                    require(two>=far>=mid>=near>=0 and two>=seen>=adjacent>=0,
                            "Invalid third gate progress")
                wins+=three
                require(t["episodes"]>=one>=two>=three and sum(targets["pair"])==two and
                        0<=targets["chosen"]<=targets["offered"] and
                        sum(targets["peak"])==round(t["episodes"]*t["city_peak"]) and
                        max(targets["unique"])<=one<=sum(targets["unique"]) and
                        sum(targets["unique"])>=one+two+three and
                        (episodes,steps,wins)==(row["episodes"],row["total_steps"],row["wins"]),
                        "Training city counts disagree")
            require(abs(row["lr"]-origin["lr"])<1e-12 and
                    abs(row["entropy"]-origin["entropy"])<1e-12,
                    "Learning rate or entropy changed within the continuation")
    require(first==origin["controls"] and end==first+controls*info["params"]["control"],
            "Inconsistent control episode stream")
    if info["params"].get("profile") in TOWN_PROFILES:
        require(info["duke_rewards"]==TOWN_DUKE_REWARDS and
                (episodes,steps,wins)==(info["episodes"],info["training_steps"],info["training_wins"]),
                "Incomplete town log")


def verify_withdrawals(b, rows, replay):
    """Every successful garrison withdrawal needs a matching local Duke order."""
    events = rows[:, 0] & 255
    grants = np.flatnonzero(events == 89)
    require(len(grants) == replay["transfers"], "Unexpected garrison transfer count")
    for j in grants:
        before, after = [list(map(int, row)) for row in rows[j-1:j+1]]
        state, action = before[5] & 0xffffffff, before[5] >> 32
        g, k = after[5] & 0xffffffff, after[5] >> 32
        src, dst = after[6] & 255, after[6] >> 8
        f = g-b.FIELDS
        require(events[j-1] == 24 and 5632 <= state < 6144 and action == src+1 and
                src < 6 and dst < 6 and state & (1 << src), "Missing garrison choice")
        require(0 <= f < len(b.FORTS) and ((after[47] >> (4*f)) & 15) == 1 and
                (after[7] & 65535) == b.CONTROL[0]+1 and ((after[7] >> 24) & 255) == 0 and
                ((after[0] >> 20) & 16383) == b.cell(b.FORTS[f]["gate"]) and
                ((after[59] >> 16) & 255) == 1, "Remote or hostile garrison transfer")
        require((f >= b.CAPITALS or src != b.CHIEFS[g]) and b.UNITS[k].number != 3003,
                "Attempt to move a capital guardian")
        shift = 16*(dst % 3)
        word = 1 if dst < 3 else 16
        require(not (before[word] >> shift) & 65535 and (after[word] >> shift) & 65535 == k and
                (after[word+1] >> shift) & 65535, "Invalid destination of a living fighter")
        require(before[8] == after[8] and before[50] == after[50] and
                (after[87] & 65535) <= (after[87] >> 16), "Unexpected cost or excess leadership")
        for lane in range(6):
            require(not (after[60] >> (10*lane)) & 1023 or (after[62] >> (4*lane)) & 15 != src,
                    "Transferred fighter remained in the original slot")


def verify_schedule(p, info):
    """Validate the phase of each on-policy batch against its start time."""
    plan=info["duke_schedule"]
    threshold=plan["after_seconds"]
    require(info["mission"]==3 and 0<threshold<info["train_seconds"]
            and plan["opening"]==OPENING_REWARDS and info["duke_rewards"]==DUKE_REWARDS,
            "Unexpected Duke reward schedule")
    require(info["opening_checks"]==info["checks"] and "duke_victory_xp" in info["checks"],
            "Both reward rates must be verified on device")
    previous=0.
    before=None
    with (p/"curve.jsonl").open(encoding="utf-8") as curve:
        for line in curve:
            row=json.loads(line)
            require(row["duke_boost"]==(previous>=threshold), "Reward rate changed in the wrong batch")
            if not row["duke_boost"]:
                before=row
            previous=row["seconds"]-row.get("unrecovered_seconds",0)
    if "duke_switch" not in info:
        require(before and before["updates"]==info["updates"],"Missing reward switch")
        return
    switch=info["duke_switch"]
    require(before and before["updates"]==switch["updates"] and before["total_steps"]==switch["steps"]
            and before["episodes"]==switch["episodes"] and before["wins"]==switch["wins"]
            and np.isclose(switch["seconds"],before["seconds"]-before.get("unrecovered_seconds",0))
            and switch["seconds"]>=threshold and switch["checks"]==info["checks"],
            "Reward switch record does not match the final opening batch")
    adam=info.get("continuation",{}).get("adam_step",0)+switch["updates"]*info["params"]["epochs"]
    require(switch["adam"]==adam,"Adam step mismatch at reward switch")


def verify_run(p, *, inherited=None, record=None):
    """Check a standalone campaign stage against its recorded or supplied start."""
    info = read(p / "final.json")
    i = info["mission"]
    require(2 <= i <= 7 and info["map"] == NAMES[i - 1] and read(p / "status.json")["phase"] == "complete",
            f"Wrong mission or unfinished run in {p}")
    start = carry.read(p / "start.json", i)
    require(start["mission"] == info["duke_from"] and
            info["skipped"] == list(range(start["mission"] + 1, i)), f"Invalid Duke source in {p}")
    if inherited is not None:
        require(start == carry.read(inherited, i), f"Incorrect inherited Duke in {p}")
    require(bool(info["replay"]["won"]) == info["advanced"], f"Wrong result in {p}")
    # A standalone DBF export and the old multi-map importer could hash
    # different sets of DBFs. Compare the archived bytes first, then all
    # gameplay fields independently of the DBF provenance annotation.
    original = p / "source" / "scenario.json"
    current = MAP_DIR / (NAMES[i-1] + ".json")
    if not original.exists():
        original = current
    require(hashlib.sha256(original.read_bytes()).hexdigest() == info["source"]
            == info["replay"]["scenario"]["source"], f"Wrong source in {p}")
    a, b = read(original), read(current)
    a.pop("source_sha256", None)
    b.pop("source_sha256", None)
    require(a == b, f"Map rules have changed since {p}")
    require(info["algorithm"] == "PPO" and info["uniform_start"] == ("continuation" not in info) and not info["pretraining"]
            and not info["heuristic_policy"] and info["checks"] and not any(info["checks"].values()),
            f"Run {i} is not a verified PPO run")
    if "continuation" in info:
        verify_continuation(p, info, start)
    if "duke_schedule" in info:
        verify_schedule(p,info)
    seconds = info["seconds"] - info.get("unrecovered_seconds", 0)
    require(seconds > 0 and np.isclose(info["training_steps"] / seconds, info["speed"]),
            f"Speed mismatch in {p}")
    r = info["replay"]
    with np.load(p / "replay.npz", allow_pickle=False) as archive:
        require(json.loads(str(archive["metadata"])) == r, "Replay metadata changed")
        rows = verify_decisions(archive, r)
    from saga_replay import config_from_run, inheritance, opening_choices, verify_start
    board = config_from_run(p,info)
    if i==5:
        owners=(rows[:,47,None]>>(np.asarray(board.CITY_GOALS,dtype=np.uint64)*4))&15
        simultaneous=(owners==1).sum(axis=1)
        require(int(simultaneous.max())==r["towns"] and bool(simultaneous[-1]==3)==r["won"],
                "Recorded fort owners disagree with S104 outcome")
        if board.TOWN_FINISH:
            from saga_replay import m
            code=rows[:,5]&0xffffffff
            frontier=((rows[:,0]&255)==24)&(code>=m.LANDMARK+4096)&(code<m.FIELD)
            paired=np.maximum.accumulate(simultaneous)>=2
            require(np.array_equal(code[frontier]>=m.LANDMARK+6144,paired[frontier]) and
                    (rows[frontier,73]==1).all(),
                    "Frontier policy used at the wrong phase")
            with np.load(p/"replay.npz",allow_pickle=False) as archive:
                require(np.array_equal(archive["legal"],m.inputs()[1][archive["visited"]]),
                        "Changed action masks in the replay")
    verify_outcomes(p, info, board)
    verify_start(board, rows)
    if "opening_skill_choices" in info["checks"]:
        actual = opening_choices(board, rows)
        require([v["level"] for v in actual]==[v["level"] for v in info["uniform_opening"]],
                "Initial and trained policy were offered different promotion levels")
    if start.get("schema") == 3:
        verify_withdrawals(board, rows, r)
    duke, xp = carry.duke_progress(board.UNITS, rows[-1])
    require(duke.level == r["level"] and xp == r.get("xp",xp) and
            (record is None or xp == record["replay"]["end_xp"]),
            f"End of {p} disagrees with Duke progress")
    if r["won"]:
        actual = inheritance(board, rows, r)
        require(carry.matches(actual, carry.read(p / "duke.json", i + 1)), f"Inventory mismatch in {p}")
    else:
        require(not (p / "duke.json").exists() and read(p / "unchanged.json") == start,
                f"Unexpected handoff in {p}")
    print(f"{i:02d} verified {len(rows):,} frames, {r['steps']:,} choices, "
          f"{'victory' if r['won'] else 'attempt'}, Duke from {start['mission']}, XP {start.get('xp', 0)} → {xp}")


def verify_first(folder, duke, seal):
    from seal_handoff import select, verify_totals
    info = read(folder / "final.json")
    sha = hashlib.sha256((folder / "agent.npz").read_bytes()).hexdigest()
    require(info["profile"] == "pure_ppo" and info["initialization"] == "fresh" and
            info["weights_sha256"] == sha == duke["episode"]["sha256"], "Unexpected S100 checkpoint")
    with np.load(folder / "outcomes.npz", allow_pickle=False) as data:
        require(str(data["sha"]) == sha and int(data["seed"]) == info["holdout_seed"] ==
                duke["episode"]["seed"], "Wrong S100 holdout")
        for mode in ("sampled", "greedy"):
            verify_totals(data["counters"].tolist(), data[mode], info[mode])
    mode, index, detail, goods, stats = select(folder)
    with np.load(seal, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        actions = archive["rows"][:, 0]
        actions = actions[(actions & 255) == 24] >> 33
        require(np.array_equal(actions, np.arange(1, len(archive["moves"])+1)), "Lost first-mission action")
    require((mode, index) == (meta["mode"], meta["index"]) and meta["stats"] == stats and
            detail[:2].tolist() == [duke["level"], duke["xp"]] and goods == duke["eligible"],
            "Selected Duke differs from the S100 holdout")


def verify(course, *, seal=None, previous=None):
    """Check all finished missions even while the next run is underway."""
    chain = summarize(course, None)
    first = course / f"01-{NAMES[0]}"
    fresh = (first / "final.json").is_file()
    if fresh and seal is None:
        seal = first / "replay.npz"
    if seal:
        duke = read(first / "duke.json")
        # S100's legacy trace records a SHA of the checkpoint. S101-S106
        # record a SHA of the raw trace rows instead.
        require(carry.matches(carry.from_seal(seal),duke), "Wrong Duke from first episode")
        if fresh:
            verify_first(first, duke, seal)
        if previous:
            weights = hashlib.sha256((previous / "agent.npz").read_bytes()).hexdigest()
            require(weights == duke["episode"]["sha256"] == read(previous / "summary.json")["weights_sha256"],
                    "Wrong checkpoint for first mission")
        print("01 verified original Duke and first victory")
    for record in chain[1:]:
        i = record["mission"]
        p = course / f"{i:02d}-{NAMES[i-1]}"
        verify_run(p, record=record)
    return len(chain)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("course", type=Path)
    cli.add_argument("--seal", type=Path, help="Original S100 trace .npz")
    cli.add_argument("--previous", type=Path, help="S100 run containing agent.npz")
    cli.add_argument("--carry", type=Path, help="Expected source snapshot for a standalone mission")
    args = cli.parse_args()
    if (args.course / "final.json").is_file():
        if args.seal or args.previous:
            cli.error("--seal and --previous validate a full series")
        verify_run(args.course, inherited=args.carry)
    elif args.carry:
        cli.error("--carry needs the mission folder containing final.json")
    else:
        verify(args.course, seal=args.seal, previous=args.previous)
