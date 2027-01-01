"""Persist the commander of a winning episode. Never warm-start the PPO model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import march_equipment as gear
import march_skills as skills
from march_map import POTIONS, POTION_BY_KEY
from saga_rules import QUEST_ITEMS

ITEM_LIMIT = 5


def price(item):
    """Full catalogue price. A merchant's resale discount never applies here."""
    k=item["key"]
    table=POTION_BY_KEY if k in POTIONS else gear.ITEMS
    if k not in table or k in QUEST_ITEMS:
        raise ValueError(f"Invalid carry item {k}")
    return int(table[k]["price"])


def ranked(inventory):
    eligible=[]
    for item in inventory:
        key=item["key"]
        if key in QUEST_ITEMS:
            continue
        if key not in POTIONS and key not in gear.ITEMS:
            raise ValueError(f"Unknown carry item {key}")
        if key in gear.db.MAGIC_BY_KEY:
            charges=item.get("charges")
            if type(charges) is not int or not 0<=charges<=gear.db.MAGIC_BY_KEY[key]["uses"]:
                raise ValueError(f"Invalid remaining charges for {key}")
            if not charges:
                continue
        elif "charges" in item:
            raise ValueError(f"Unexpected charges for {key}")
        eligible.append(dict(item))
    # Keep physical duplicates. Ties prefer remaining charges, then a stable key.
    return sorted(eligible,key=lambda v:(-price(v),-v.get("charges",0),v["key"]))


def potable(inv, more, upper=0):
    """Expand potion stacks to individual physical objects."""
    return [dict(key=k) for j,k in enumerate(POTIONS)
            for _ in range((((inv if j < 12 else more) >> (4*(j%12))) & 15)
                           + (((upper >> (4*j)) & 15) * 16 if j < 4 else 0))]


def duke_progress(units, row):
    """Find the Duke by unit type. Formation swaps can move him to either rank."""
    data=list(map(int,row))
    slots=[]
    for j in range(6):
        shift=16*(j%3)
        k=(data[1 if j<3 else 16]>>shift)&65535
        if k and units[k].number==70:
            slots.append((units[k],(data[3 if j<3 else 4]>>shift)&65535))
    if len(slots)!=1:
        raise ValueError("Expected one Duke in this formation")
    duke,xp=slots[0]
    if not 0<=xp<duke.threshold:
        raise ValueError("Duke XP outside current level")
    return duke,xp


def make(mission, level, mask, inventory, episode, *, xp):
    if not episode.get("won"):
        raise ValueError("Only a victory may replace the last Duke")
    if type(xp) is not int or not 0<=xp<65536:
        raise ValueError("Invalid Duke XP")
    eligible=ranked(inventory)
    selected=eligible[:ITEM_LIMIT]
    return dict(schema=3,mission=mission,level=level,xp=xp,skills=skills.keys(mask),skill_mask=mask,
                items=selected,item_prices=list(map(price,selected)),eligible=eligible,episode=episode)


def from_seal(path):
    """Read the actual S100 final frame, not the pre-battle or best-level snapshot."""
    import seal_map as b
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(str(archive["metadata"]))
        rows=archive["rows"]
        x=list(map(int,rows[-1]))
        # A combat-use event names the physical copy, including the final
        # charge that removed the item from the leader's hand.
        used=Counter(int(v)&0xffffffff for v in rows[(rows[:,0]&255)==45,5])
    if x[0]&255 != 17 or meta["stats"]["wins"] != 1 or x[5]&0xffffffff != 1:
        raise ValueError("A completed S100 victory is required")
    duke,xp=duke_progress(b.UNITS,x)
    mask=x[33]&0xffffffff
    acquired,unsold=x[20]>>40,x[24]>>48
    goods=potable(x[8],x[24])
    prices=gear.sale_prices()
    layout=gear.Equipment.from_sources(b.SOURCES,0)
    for j,row in enumerate(layout.sources):
        if not (acquired>>j)&1:
            continue
        for token in layout.tokens[layout.offsets[j]:layout.offsets[j+1]]:
            if token<0:
                tool=-token-1
                item=layout.tools[tool]
                remaining=item["uses"]-used.pop(tool,0)
                if remaining<0:
                    raise ValueError("More uses than available S100 charges")
                if remaining:
                    goods.append(dict(key=item["key"],charges=remaining))
            else:
                k=layout.keys[token-1]
                if k not in prices or (unsold>>j)&1:
                    goods.append(dict(key=k))
    if used:
        raise ValueError("A used S100 item is missing from the inventory history")
    return make(1,duke.level,mask,goods,dict(won=True,day=meta["stats"]["nights"]+1,
                index=meta["index"],seed=meta["seed"],mode=meta["mode"],sha256=meta["sha"]),xp=xp)


def matches(actual,saved):
    """Compare older winning tapes using the inventory rule of their own run."""
    if saved.get("schema") in (1,2):
        complete=sorted(actual["eligible"],key=lambda i:(i["key"],i.get("charges",0)))
        seed=saved["lottery_seed"]
        actual={**actual,"schema":saved["schema"],"eligible":complete,"lottery_seed":seed,
                "items":random.Random(seed).sample(complete,min(3,len(complete)))}
        actual.pop("item_prices",None)
    if saved.get("schema")==1:
        actual.pop("xp")
    return actual==saved


def from_run(folder):
    """Re-export one recorded victory with XP without editing the original run."""
    from saga_replay import config_from_run, inheritance
    folder=Path(folder)
    summary=json.loads((folder/"final.json").read_bytes())
    if not summary["advanced"] or not summary["replay"]["won"]:
        raise ValueError("A failed mission cannot supply a new Duke")
    i=summary["mission"]
    b=config_from_run(folder,summary)
    with np.load(folder/"replay.npz",allow_pickle=False) as tape:
        rows=tape["rows"]
        event=json.loads(str(tape["metadata"]))
    if event!=summary["replay"] or hashlib.sha256(rows.tobytes()).hexdigest()!=event["sha256"]:
        raise ValueError("The episode is not the selected winning tape")
    result=inheritance(b,rows,event)
    if not matches(result,read(folder/"duke.json",i+1)):
        raise ValueError("The selected episode no longer matches the original Duke")
    return result


def read(path,mission):
    if path is None:
        return dict(mission=0,level=1,skill_mask=skills.bit("artifact_knowledge"),items=[])
    obj=json.loads(Path(path).read_text(encoding="utf-8")) if not isinstance(path,dict) else path
    if obj.get("schema") not in (1,2,3) or not obj["episode"]["won"] or not 1<=obj["mission"]<mission:
        raise ValueError("The Duke must come from an earlier victory")
    if obj["schema"]>=2:
        if type(obj.get("xp")) is not int or not 0<=obj["xp"]<65536:
            raise ValueError("Missing or invalid inherited XP")
    elif "xp" in obj:
        raise ValueError("Unexpected XP in a legacy handoff")
    if not 1<=obj["level"]<=1+2*obj["mission"] or not obj["skill_mask"]&1:
        raise ValueError("Invalid inherited level or abilities")
    valid=set(POTIONS)|gear.ITEMS.keys()
    if any(v["key"] not in valid or v["key"] in QUEST_ITEMS for v in obj["items"]):
        raise ValueError("Invalid inherited item")
    if obj["schema"]==3:
        ordered=ranked(obj["eligible"])
        actual=ordered[:ITEM_LIMIT]
        if ordered!=obj["eligible"] or obj.get("item_prices")!=list(map(price,actual)):
            raise ValueError("Inconsistent inherited inventory order or prices")
    else:
        actual=random.Random(obj["lottery_seed"]).sample(obj["eligible"],min(len(obj["eligible"]),3))
    if actual!=obj["items"] or skills.keys(obj["skill_mask"])!=obj["skills"]:
        raise ValueError("Inconsistent inherited inventory or skills")
    return obj


def write(path,info):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(info,ensure_ascii=False,indent=2)+"\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    source=cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--seal",type=Path,help="S100 winning .npz")
    source.add_argument("--run",type=Path,help="Completed S101–S106 folder with a winning tape")
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    if args.run and args.output.resolve()==(args.run/"duke.json").resolve():
        cli.error("Write the new snapshot separately to preserve the original run")
    carry=from_seal(args.seal) if args.seal else from_run(args.run)
    write(args.output,carry)
    print(read(args.output,carry["mission"]+1))
