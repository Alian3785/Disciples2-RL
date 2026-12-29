"""Condense the measured GPU job, CPU screening and independent holdout."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import march as m
import train
from replay80 import RUN, ROOT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rates(rows):
    steps=sum(r['steps'] for r in rows)
    seconds=sum(r['seconds'] for r in rows)
    return dict(steps=steps, seconds=seconds, rate=round(steps/max(seconds, 1.e-6)))


def holdout(row):
    t = row['totals']
    n = row['episodes']
    visits = t['mizrael_episodes']
    simple = {k:v for k,v in row.items() if k != 'totals'}
    fields = ('hire_0','hire_1','hire_2','hire_3','hire_4','hire_5','temple_heal','temple_revive',
              'city_revives','city_heals','combat_50','combat_100','combat_200','combat_life',
              'potion_life','equipped','ruin0','ruin1','use_swiftness','use_vigor','use_iron_skin',
              'buy_strength','buy_iron_skin','buy_invulnerability','end_incubi','end_knights',
              'deaths','full_formation','mizrael_last','loss_mizrael','ruin_income')
    return dict(**simple, wins=t["wins"], wipe_count=t["lost"],
                guardian_party_hp=t["guardian_party_hp"]/max(1,visits),
                guardian_party_levels=t["guardian_party_levels"]/max(1,visits),
                guardian_skips=t["guardian_skips"]/max(1,visits),
                guardian_dot=t["guardian_dot"]/max(1,visits),
                timeout_count=n-t["wins"]-t["lost"], decision_count=t["decision_limit"],
                win_given_visit=t["mizrael_wins"]/max(1,visits),
                mizrael_kills=t['mizrael_wins'],visits=visits,means={k:t[k]/n for k in fields})


def recount_holdout(folder,result):
    """Recover the opponent histogram from the exact GPU holdout seed, in aggregate."""
    import numpy as np
    from march_screen import REF, actor, binary, read as load_weights, samples
    raw=read(folder/'final.json')
    gpu=raw['greedy']
    lib=binary()
    w=load_weights(folder,'agent')
    rng=raw['holdout_seed']
    n=gpu['episodes']
    recorded=folder/'actions.npy'
    policy=np.load(recorded,allow_pickle=False) if recorded.exists() else actor(w)
    if policy.shape!=(m.STATES,) or policy.dtype!=np.int32 or not policy.flags.c_contiguous:
        raise ValueError("Invalid recorded action table")
    counts=samples(lib,policy,n,rng)
    totals=counts[:,:len(REF)].sum(axis=0,dtype=np.int64)
    different=[k for k,t in zip(REF,totals) if int(t)!=gpu['totals'][k]]
    if different:
        raise ValueError(f'Cannot identify this as the same GPU holdout, counters differ: {different}')
    by_group=np.bincount(counts[:,REF.index("last_loss")], minlength=len(m.SQUADS)+1)[1:]
    if int(by_group.sum())!=gpu['totals']['lost']:
        raise ValueError("Defeat accounting mismatch")
    stats=dict(episodes=n,matching_counters=len(REF),defeats=by_group.tolist())
    won=counts[:,3]==1
    if np.any(won):
        stats["win_day_median"]=float(np.median(counts[won,5]+1))
        stats["win_actions_median"]=float(np.median(counts[won,:2].sum(1)))
        stats['win_incubi']=np.bincount(counts[won,REF.index('end_incubi')],minlength=6).tolist()
        if result["mission"]["objective"] == "mizrael":
            # Every one of these episodes ends with the guardian battle.
            prior=counts[won,REF.index("defeated")]-1
            if (np.any(counts[:,REF.index("mizrael_wins")]!=counts[:,3])
                or np.any(prior<counts[won,REF.index("mizrael_first_wins")])
                or np.any(counts[:,REF.index("mizrael_first_wins")] < m.MIN_WINS*counts[:,REF.index("mizrael_episodes")])):
                raise ValueError("Invalid Mizrael victory accounting")
            stats["other_wins_before_victory"]={
                "min":int(prior.min()), "median":float(np.median(prior)),
                "mean":float(prior.mean()), "max":int(prior.max()),
                "without_full_clear":int((prior<len(m.SQUADS)-1).sum())}
            stats["won_with_one_encounter"]=int((counts[won,REF.index("mizrael_fights")]==1).sum())
            stats["first_contact_in_wins"]={name:float(counts[won,REF.index("mizrael_first_"+name)].mean())
                for name in ("wins","level","units","incubi","armor","armored_incubi","protected_pair")}
            stats["win_other_battles_histogram"]=np.bincount(prior,minlength=len(m.SQUADS)).tolist()
    result["holdout"]["greedy_breakdown"]=stats


def summarize(folder):
    clock=m.configure_run(folder)
    final=read(folder/'final.json')
    signature=m.signature(train.cuda_source(m))
    if (m.OBJECTIVE != final.get("objective","clear")
        or m.board.FACTION!=final.get("faction","legions")
        or signature!=clock["signature"] or signature!=final["arena_signature"]
        or clock["seed"]!=final["seed"] or final["budget"]!=clock["duration"]):
        raise ValueError("This job does not match the current environment")
    curve=[json.loads(line) for line in (folder/'curve.jsonl').read_text(encoding="utf-8").splitlines()]
    controls=[r for r in curve if r['phase']=='control']
    # Disjoint intervals for monitoring. Diagnostics combine both modes.
    windows=[]
    for start in range(0,int(clock["duration"]),180):
        end=min(start+180,clock["duration"])
        window=[q for q in controls if start<=q['elapsed']<end]
        if not window: continue
        chunk={"start":start,"end":end,"controls":len(window)}
        for mode in ("greedy","sampled"):
            rows=[q[mode] for q in window]
            n=sum(q["episodes"] for q in rows)
            stats={k:sum(q[k]*q["episodes"] for q in rows)/n for k in
                   ("win_rate","loss_rate","timeout_rate","fights_won","reached_mizrael","beat_mizrael")}
            stats["episodes"]=n
            stats["win_given_visit"]=stats["beat_mizrael"]/max(1e-10,stats["reached_mizrael"])
            chunk[mode]=stats
        diag=[q for q in curve if q['phase']=='sampling' and start<=q['elapsed']<end]
        if diag:
            chunk["diagnostics"]={"episodes":sum(q["episodes"] for q in diag),
                "defeats":[sum(q["defeats"][g] for q in diag) for g in range(len(m.SQUADS))]}
        windows.append(chunk)
    stages={}
    activities={}
    screens={q.stem.rsplit('_',1)[1]:json.loads(q.read_text().splitlines()[0])['style']
             for q in folder.glob('screen_*.jsonl') if q.stat().st_size}
    for row in curve:
        if row.get('optimizer'):
            stages.setdefault(row['optimizer'],row['elapsed'])
        if row['phase']=='intervention':
            name=row['file'].split('_')[1]
            origin=row['file']
            if name=='entropy':
                # Sharpening can be the first submission of a refined policy.
                import numpy as np
                checkpoint=folder/('seen_'+row['file'])
                if checkpoint.is_file():
                    with np.load(checkpoint,allow_pickle=False) as data:
                        origin=str(data['parent']).removeprefix('seen_')
            if origin.startswith('challenge_screen_'):
                style=screens.get(str(int(origin.split('_')[2])),0)
                if 10<=style<=13: name='refinements'
                elif style==14: name='mix'
                elif style>=15: name='guardian_search'
            section=activities.setdefault(name,dict(when=row['elapsed'],size=0))
            section['size']+=1
    measures={k:rates([r for r in curve if r['phase']==k]) for k in ('ppo','selection','sampling')}
    openings=[r for r in curve if r['phase']=='opening']
    if openings:
        if all('seconds' in r for r in openings):
            measures['opening']=rates(openings)
        else:
            measures['opening']=dict(steps=sum(r['steps'] for r in openings),seconds=None,rate=None)
    steps=sum(r['steps'] for r in measures.values())
    wall=final['before_final_check']
    measures.update(steps=steps,elapsed=wall,actions_per_wall_second=round(steps/wall))
    if clock.get("parent_sha256") and controls:
        measures["first_control_seconds"]=controls[0]["elapsed"]
        measures["actions_per_second_after_first_control"]=round(steps/max(.001,wall-controls[0]["elapsed"]))
    proposals=[]
    for logfile in sorted(folder.glob('screen_*.jsonl')):
        rows=[json.loads(line) for line in logfile.read_text(encoding="utf-8").splitlines()]
        if rows:
            # Periodically reported lower bound, separate from GPU activity.
            proposals.append({k:rows[-1][k] for k in ('seed','episodes','steps','generation','style','relative_s')})
    first={}
    for mode in ("greedy","sampled"):
        hit=next((x for x in controls if x[mode]["win_rate"]>0),None)
        first["first_win_"+mode]=None if hit is None else dict(
            elapsed=hit["elapsed"],generation=hit["generation"],rate=hit[mode]["win_rate"])
    comparison=[read(q) for q in sorted(folder.glob('limits_*.json'))]
    if "extension_seconds" in clock:
        stages["extended"]=clock["extension_seconds"]
    for label,cutoff in (('first_win',1.e-10),('first80',.8),('first90',.90)):
        hit=next((x for x in controls if x['minimum']>=cutoff and
                  (label=='first_win' or x.get("confirmation",{}).get("minimum",0)>=cutoff)),None)
        first[label]=None if not hit else {'elapsed':hit['elapsed'],'generation':hit['generation'],
            'greedy':hit['greedy']['win_rate'],'sampled':hit['sampled']['win_rate']}
    return dict(run=folder.name, signature=signature, seed=final['seed'], device=final['device'],
        start=final['start_utc'],finish=final['finished_utc'],budget=final['budget'],seconds=final['elapsed'],
        weights_sha256=hashlib.sha256((folder/'agent.npz').read_bytes()).hexdigest(),
        initialization=clock.get("initialization"),
        route_training={k:clock[k] for k in ("route_seconds","route_episodes","route_steps",
                        "route_candidates","route_generations","route_selection_rate") if k in clock},
        profile=clock.get("profile","baseline"),observations=m.OBSERVATIONS,
        mission=dict(objective=m.OBJECTIVE,faction=m.board.FACTION,hero=m.board.UNITS[m.board.ACADEMY.hero].key,
                     warrior_regen_pct=m.WARRIOR_REGEN,offers=[m.board.UNITS[k].key for k in m.board.OFFERS],
                     battles=len(m.SQUADS),days=m.MAX_DAYS,min_wins=m.MIN_WINS,decisions=m.LIMIT,
                     species=len(m.board.KINDS),buildings=len(m.board.BUILDINGS)),
        initial_seeds=[read(q)['args']['seed'] for q in sorted(folder.glob('initial_*.json'))],
        controls=len(controls),generations=final['generations'],tuning_cycles=final['tuning_cycles'],
        stage_changes=stages,proposals=activities,cpu_sampling_lower_bounds=proposals,
        comparison=comparison,final_limits=read(folder/'horizon_final.json') if (folder/'horizon_final.json').exists() else None,
        previous_signature=clock.get("previous_signature"),parent=clock.get("continued_from"),
        parent_sha256=clock.get("parent_sha256"),new_compass_inputs=clock.get("new_compass_inputs"),
        movement_states=m.GOAL,observation_codes=m.STATES,windows=windows,
        metrics=measures,holdout=dict(seed=final['holdout_seed'],greedy=holdout(final['greedy']),
                                     sampled=holdout(final['sampled'])),**first)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=ROOT/'runs'/RUN)
    parser.add_argument("--recount-holdout",action="store_true",help="Reconstruct aggregate defeat counts for the existing deterministic holdout")
    args=parser.parse_args()
    path=args.folder
    result=summarize(path)
    if args.recount_holdout:
        recount_holdout(path,result)
    out=ROOT/'results'/(path.name+'.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print(out,result['metrics'])
    for name in ('greedy','sampled'):
        stats=result['holdout'][name]
        print(name,stats['wins'],stats['episodes'],stats['win_rate'],stats['fights_won'])
