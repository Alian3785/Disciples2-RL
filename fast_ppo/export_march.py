"""Build the interactive, offline-capable 80-encounter site from the recorded holdout."""
from __future__ import annotations

import base64
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

import numpy as np

import argparse
import march as arena
import march_map as board
import march_skills as skills
from replay80 import cached, ROOT, RUN

SITE = ROOT / "march-site" / "dist"
RESULTS = ROOT / "results"
FOLDER = ROOT / "runs" / RUN
REFERENCE = None


def unpack(v, bits, count=6):
    return [(v >> (bits * i)) & ((1 << bits) - 1) for i in range(count)]


def signed(v):
    return v - (1 << 32) if v >= (1 << 31) else v


def victory_event(kind, result):
    """Hero win (16), world spell or summon (42), scenario spell kill (53)."""
    return (kind in (16,53) and result == 1) or (kind == 42 and result in (0, 1))


def decode(raw):
    """Preserve exactly one index per network call, including submenu/skip actions."""
    events, choices, states = [], [], {}
    territory = board.land.Timeline(board.land_layout())
    stage, defeated = 0, set()
    goods = arena.gear_rules.merchandise(arena.GEAR)
    prices = arena.gear_rules.sale_prices()
    timeline = []
    land_row, mana = None, [0]*5
    base = board.land.base_income(board.FACTION)
    masks = arena.action_mask()
    x = arena.features()
    words = raw["moves"].view(np.int32).tolist()
    mp, wins, summoned = board.ACADEMY.movement, 0, False
    equipped = [0]*5
    hand_bits = 8 if arena.GEAR and arena.GEAR.tools else 4
    charges = [p["uses"] for p in arena.GEAR.tools] if arena.GEAR else []
    health_bonus, conditional = 0, None
    highfather = 1 << (board.POTIONS.index("highfather")-4)
    battle_bonus = None
    forced = False
    progression = board.ACADEMY.skills
    known, ranks, picks = progression.initial, 0, []
    promotion_days = {}

    def cap(k, effects):
        base=board.UNITS[k].hp
        if known & skills.bit("toughness") and board.UNITS[k].base == board.ACADEMY.hero:
            base=min(9999,(base*120+50)//100)
        return min(9999,max(base+1,round(base*1.15))) if k and effects & highfather else base

    def movement(codes, hp):
        hero = next(j for j,k in enumerate(codes) if board.UNITS[k].base == board.ACADEMY.hero)
        level = board.UNITS[codes[hero]].level
        base = board.ACADEMY.movement if hp[hero] else 20
        rank = min(9, level-1)
        if hp[hero]:
            bonus = 20*bool(known & skills.bit("pathfinding")) + 25*bool(known & skills.bit("advanced_pathfinding"))
            rank += ((base+rank)*bonus+50)//100
        boots = 0
        if arena.GEAR and hp[hero]:
            boots = base*arena.GEAR.rows[equipped[4]].get("movement_percent", 0)//100
        return base + rank + boots, rank, boots

    rows = raw["rows"].tolist()
    for offset, row in enumerate(rows):
        meta = row[0]
        kind, day, pos, step = meta & 255, (meta >> 8) & 4095, (meta >> 20) & 4095, meta >> 32
        a, b = [signed(v) for v in unpack(row[5], 32, 2)]
        if kind == 24:
            reward = words[step-1] >> 20
            choices.append([a, b, reward, len(events)])
            if row[6]:
                t,j = divmod(row[6],9)
                odds = raw["factors"].get(str(t),raw["factors"].get(t))
                states[t] = [bisect_right(arena.PHASES,t)-1, x[t].tolist(),
                             {int(k):odds[k] for k in np.flatnonzero(masks[t])}]
                conditional = [t,j]
            if a not in states:
                bank = bisect_right(arena.PHASES, a)-1
                values = [round(float(z), 6) for z in x[a]]
                probs = {int(j): float(f"{raw['probs'][step-1,j]:.8g}") for j in np.flatnonzero(masks[a])}
                states[a] = [bank, values, probs]
            # A menu selection that directly changes the world has its own event.
            # Only add a frame if the decision would otherwise be invisible.
            if offset+1<len(rows) and rows[offset+1][0] & 255 != 24 and not (a < arena.GOAL and b == 8):
                continue
            if a < arena.GOAL and b == 8:
                # The simulator uses 35 for a warrior taking wolf form.
                kind, mp = 36, 0
            status, combat, other = events[-1][8:16], events[-1][16], events[-1][17:21]
        else:
            if kind==36:
                # The viewer reserves 36 for its synthetic rest frame.
                kind=43
            codes = unpack(row[1],16,3) + unpack(row[16],16,3)
            hp = unpack(row[2],16,3) + unpack(row[17],16,3)
            xp = unpack(row[3], 16, 3) + unpack(row[4], 16, 3)
            gold = row[8] >> 48
            bags = (row[10] >> 16) & ((1<<len(board.CHESTS))-1)
            inv = unpack(row[8],4,12)+unpack(row[24],4,12)
            effects = unpack(row[25],20,3)+unpack(row[26],20,3)
            stock = unpack(row[9],4,2)+unpack(row[9]>>8,1,22)
            other = [unpack(row[9]>>48,hand_bits,2), (row[10]>>32)&((1<<22)-1), (row[10]>>54)&1, (row[10]>>55)&1]
            status = [gold, bags, inv, stock, codes, hp, xp, effects]
            if row[19] != land_row or kind in (6,7,8,37,38,43,44,45,46,47,48,49,51,52,53,55,56) or (kind==29 and b>4):
                # Export actual changes, including a capture before the first
                # night. The viewer need never re-simulate a growth step.
                land_row = row[19]
                new_stage = (land_row >> 49) & 7
                if new_stage != stage:
                    if new_stage not in board.stages() or stage & ~new_stage:
                        raise ValueError(f"Invalid geography transition {stage} -> {new_stage}")
                    stage = new_stage
                    territory.change_layout(board.land_layout(stage))
                changes = territory.frame(land_row,kind==7)
                income = [v + board.land.MINE_INCOME*((changes["mines"] >> i) & 1)
                          for i,v in enumerate(base)]
                if kind in (7,37,38,51):
                    mana = unpack(row[20], 16, 4) + [row[21]]
                timeline.append(dict(frame=len(events), **changes, income=income,
                                     mana=mana, valuable_sources=row[24]>>48))
                if arena.EVENTS:
                    timeline[-1]["stage"] = stage
                    if kind == 51:
                        if not 0 <= a < len(arena.EVENTS.events) or row[6] != stage:
                            raise ValueError("Invalid scenario marker")
                        mp = b
                        timeline[-1].update(event=arena.EVENTS.events[a]["id"], hidden=row[22]&0xffffffff,
                                            objective=row[22]>>32, fired=row[23]&0xffffffff, enabled=row[23]>>32)
                    if kind == 52:
                        timeline[-1].update(stack=a, position=b, owner=row[6]&255, order=(row[6]>>8)&255,
                                            hostile=bool(row[6]>>16))
                    if kind == 53:
                        timeline[-1].update(spell_target=a, stack_hp=unpack(row[6],10))
                if kind==49:
                    sold = Counter()
                    pending = timeline[-2]["valuable_sources"]
                    for source,items in enumerate(goods):
                        if pending & (1<<source):
                            sold.update(items)
                    gross = sum(prices[key]*count for key,count in sold.items())
                    before = events[-1][8]
                    if (divmod(pos,board.WIDTH) not in board.COUNTER or row[24]>>48
                            or not pending or a!=sum(sold.values()) or b!=gold-before
                            or gold!=min(before+gross,board.land.MAX_RESOURCE)):
                        raise ValueError(f"Inconsistent sale at frame {len(events)}")
                    timeline[-1].update(sold=a,sold_items=dict(sold),sale_gold=b,sale_overflow=gross-b)
                if kind==8 and board.UNITS[b].base==board.ACADEMY.hero:
                    promotion_days[board.UNITS[b].level] = day
                if kind==55:
                    offers = row[6] & 0xffffffff
                    group, index = divmod(b,6)
                    root, selected = choices[-1][:2]
                    if (not 0 <= b < len(skills.SKILLS) or a != len(picks)+2
                            or promotion_days.get(a,day)>=day
                            or offers != progression.offers(a,known,ranks) or not offers & (1<<b)
                            or not arena.SKILLS.root <= root < arena.SKILLS.leaves[0]
                            or selected != group+1 or conditional is None or conditional[1] != index
                            or not arena.SKILLS.leaves[group] <= conditional[0] < arena.SKILLS.leaves[group]+1024
                            or sum(1<<int(i) for i in np.flatnonzero(masks[conditional[0]])) != (offers>>(group*6))&63):
                        raise ValueError(f"Incorrect hero skill choice at frame {len(events)}")
                    skill = skills.SKILLS[b]
                    known |= 1<<b
                    ranks += int(skill.key=="leadership")
                    picks.append(skill.key)
                    mp = row[6]>>32
                    timeline[-1].update(skill=skill.key, level=a, offered=skills.keys(offers),
                                        known=skills.keys(known), leadership=ranks, conditional=conditional,
                                        sight=progression.sight+3*bool(known & skills.bit("keen_sight")))
                    conditional=None
                if kind==56:
                    if not known & skills.bit("incorruptible") or not arena.EVENTS.events[a].get("thief"):
                        raise ValueError("Unexpected thief protection")
                    timeline[-1].update(thief_blocked=arena.EVENTS.events[a]["id"])
                if kind in (8,55) and arena.GEAR:
                    equipped=unpack(row[20],8,5)
                    timeline[-1].update(equipment=equipped,owned_sources=row[20]>>40)
                if kind==7:
                    health_bonus=0
                if kind==29 and b>4:
                    timeline[-1].update(hand=a,tool=b-5,key=arena.GEAR.tools[b-5]["key"],charges=charges[b-5])
                if kind==44:
                    equipped=unpack(row[20],8,5)
                    # A post-battle loot snapshot already includes all rank and boot gains.
                    mp = b
                    battle_bonus = None
                    timeline[-1].update(source=a,equipment=equipped,owned_sources=row[20]>>40)
                if kind==45:
                    charges[a]-=1
                    if charges[a]<0:
                        raise ValueError("Battle item charge underflow")
                    timeline[-1].update(tool=a,key=arena.GEAR.tools[a]["key"],targets=b,charges=charges[a])
                if kind==46:
                    timeline[-1].update(artifact=a,target=b)
                if kind==38:
                    if conditional is None:
                        raise ValueError("Spell missing its conditional draw")
                    timeline[-1].update(spell=a, target=b, amount=row[22], conditional=conditional)
                    conditional=None
                    if arena.MAGIC.kinds[a]=="health":
                        health_bonus+=arena.MAGIC.casts[a]["amount"]
            if kind == 7:
                mp = a
            if kind == 15:
                mp = b
                # Actual directional score (0/1/2), including terrain, flight and boots.
                other.append(row[6])
            if kind == 38 and arena.MAGIC.kinds[a]=="moves":
                mp += row[22]
            if kind in (39,40):
                summoned = kind == 39
            if kind == 54:
                mp, forced = b, True
            if kind == 9 and not summoned:
                maximum, rank, boots = movement(codes, hp)
                battle_bonus = rank, boots
                if not forced:
                    mp = max(0, mp-(maximum+1)//2)
                forced = False
            if kind == 16 and battle_bonus is not None:
                maximum, rank, boots = movement(codes, hp)
                # Reviving a fast leader restores the cap, not the difference in base moves.
                mp = min(maximum, mp + max(0, rank-battle_bonus[0]) + max(0, boots-battle_bonus[1]))
                battle_bonus = None
            if kind==3 and a in (4,6) and board.UNITS[codes[b]].base==board.ACADEMY.hero and arena.GEAR:
                maximum, _, boots = movement(codes, hp)
                mp = min(maximum, mp+boots)
            if victory_event(kind, b):
                defeated.add(a)
                wins = len(defeated)
            combat = None
            if row[11] or row[27]:
                foes = unpack(row[11],16,3) + unpack(row[27],16,3)
                slots = unpack(row[12], 4)
                enemy_hp = unpack(row[6],16,3) + unpack(row[28],16,3)
                flags = unpack(row[12] >> 32, 8, 4)
                forms = unpack(row[13],16,3) + unpack(row[20],16,3)
                ally_flags = unpack(row[14], 8, 8)
                combat = [foes, slots, enemy_hp, *flags, forms, *ally_flags,
                          *unpack(row[20]>>48,8,2),unpack(row[21],8),unpack(row[22],8),unpack(row[23],8),
                          *unpack(row[27]>>48,8,2),*unpack(row[28]>>48,8,2)]
            if kind == 8 and events and events[-1][16]:
                # The last combat log precedes the XP loop. The party's form
                # changes one slot at a time while the defeated foes stay put.
                combat = events[-1][16].copy()
                combat[7] = codes.copy()
        forms = combat[7] if combat else status[4]
        bonus = health_bonus if combat and not summoned else 0
        if any(value > cap(form,flags if form==native else 0)+bonus
               for form,native,value,flags in zip(forms,status[4],status[5],status[7],strict=True)):
            raise ValueError(f"Health and portrait disagree at frame {len(events)}")
        events.append([kind, a, b, day, pos, mp, step, wins, *status, combat, *other])
    if len(choices) != len(words) or any(events[choice[3]][6] != j+1 for j,choice in enumerate(choices)):
        raise ValueError("A decision is missing from the timeline")
    if conditional is not None:
        raise ValueError("A conditional choice has no result")
    known = progression.initial
    for k, event in enumerate(events):
        if event[0]==55:
            known |= 1<<event[2]
        codes, hp = event[12:14]
        forms = event[16][7] if event[16] else codes
        if event[0] == 8:
            slot, new = event[1:3]
            if (forms[slot] != new or codes[slot] != new or hp[slot] != cap(new,event[15][slot])
                    or event[14][slot] != 0 or events[k-1][12][slot] == new):
                raise ValueError(f"Incorrect promotion at frame {k}")
    return events, choices, states, timeline


def recorded_rewards(events, choices, stats):
    """Sum the signed rewards in the path, before rollout-only terminal bonuses."""
    # PPO profiles have different shaping rules. Split the recorded amounts by
    # the phase at decision time, before that action can start or end a fight.
    totals, counts = Counter(), Counter()
    phase, previous = "map", 0
    for _, _, amount, frame in choices:
        for event in events[previous:frame]:
            if event[0] == 9:
                phase = "battle"
            elif event[0] in (16, 40):
                phase = "map"
        previous = frame
        counts[phase] += 1
        totals[phase] += amount
    if counts["map"] != stats["map"] or counts["battle"] != stats["battle"]:
        raise ValueError("Map and battle decisions disagree with the replay counters")
    return dict(totals)


def account(events, choices):
    """Reconstruct and check each component of the standard reward."""
    counters = Counter()
    summoned = False
    promotions = 0
    active_foe = -1
    peak = 0
    guardian = arena.OBJECTIVE in arena.BOSS_OBJECTIVES
    for j, (s, a, amount, t) in enumerate(choices):
        delta = Counter()
        if active_foe >= 0:
            item_menu = (arena.USE <= s < arena.SPECIAL or
                         (arena.GEAR and arena.GEAR.tools and arena.GEAR.use <= s < arena.GEAR.target))
            delta["battle"] = -1 if item_menu else -2
        else:
            delta["map"] = 0 if s>=arena.SKILLS.root else -1
        end = choices[j+1][3] if j+1 < len(choices) else len(events)
        for k in range(t, end):
            e, old = events[k], events[k-1]
            kind, actor, result = e[:3]
            if kind == 1:
                served = {1: (8, 9, 10), 2: range(12,21), 3: range(12,21), 4: (), 5: (22,23), 6: (25,26,27,28,31), 7: (25,26,27,28,31)}
                if board.FACTION == "legions":
                    applies = any(unit in served[actor] for unit in old[12])
                else:
                    applies = any(board.ACADEMY.line[board.UNITS[k].base] == actor and
                                  board.TRANSITIONS.get(k) for k in old[12])
                if applies:
                    delta["building"] += 48
            elif kind == 4:
                delta["hire"] += 768
            elif kind == 6:
                delta["chest"] += 96*(actor & ~4).bit_count()
                delta["claw"] += 512*bool(actor & 4)
            elif kind == 7:
                delta["night"] -= 4
            elif kind == 8:
                promotions += 1
                if not guardian or (active_foe != board.MIZRAEL and promotions <= 24):
                    delta["level"] += 56
            elif kind == 9:
                active_foe = actor
                if result >= 2:
                    delta["injury"] -= 128 if result == 3 else 64
            elif kind == 39:
                summoned = True
            elif kind == 40:
                summoned = False
                active_foe = -1
            elif kind in (12,22,32) and not summoned:
                # The last combat flag byte marks temporary allies, including item summons.
                conjured = old[16][-1]
                delta["death"] -= 96*sum(h > 0 and not v and not (conjured & (1<<i))
                                         for i,(h,v) in enumerate(zip(old[13], e[13], strict=True)))
            elif kind == 15:
                delta["distance"] -= 5*e[21]
            elif kind == 16:
                active_foe = -1
                if guardian and actor == board.MIZRAEL and result <= 0:
                    hp = board.UNITS[board.ID[board.GUARDIAN_KEY]].hp
                    damage = hp - old[16][2][0]
                    delta["damage"] += 256*max(0, damage-peak)//hp
                    peak = max(peak,damage)
                if result == 1:
                    if guardian:
                        if actor == board.MIZRAEL:
                            delta["guardian"] += 1536
                        elif e[7] <= 24:
                            delta["victory"] += 96 if e[7] <= 16 else 32
                    else:
                        delta["victory"] += 256
                        if e[7] == len(board.ENEMIES):
                            delta["clear"] += 1024
                elif result == 0:
                    delta["retreat"] -= 128
                else:
                    delta["wipe"] -= 256 if result == -1 else 0
            elif kind == 10 and actor == 75:
                delta["cap"] -= 256
        if sum(delta.values()) != amount:
            raise ValueError(f"Reward mismatch at decision {j+1}, state {s}, frame {t}: {delta} != {amount}")
        extra = {k:v for k,v in delta.items() if v and k not in ("battle","map")}
        if extra:
            choices[j].append(extra)
        counters.update(delta)
    return dict(counters)


def guardian_summary(events, won, expected_rounds):
    # A summoned party closes with 40, then 42 credits its victory on the map.
    # Only the main party contributes to the guardian round counter.
    starts, hero_rounds = [], 0
    opened = None
    start = last = won  # Direct spell kill without a tactical encounter.
    for i,e in enumerate(events):
        if e[1] != board.MIZRAEL:
            continue
        if e[0] == 9:
            if opened is not None:
                raise ValueError("Unclosed guardian battle")
            starts.append(i)
            opened = i
        elif e[0] in (16, 40):
            if opened is None:
                raise ValueError("Missing guardian battle start")
            if e[0] == 16:
                hero_rounds += sum(row[0] == 10 for row in events[opened:i])
            if e[2] == 1:
                if i != won and not (e[0] == 40 and i+1 == won and events[won][:3] == [42,board.MIZRAEL,1]):
                    raise ValueError("Guardian battle and map victory disagree")
                start, last = opened, i
            opened = None
    if opened is not None or (start == won and events[won][:3] != [42,board.MIZRAEL,0]):
        raise ValueError("Incomplete guardian battle")
    if hero_rounds != expected_rounds:
        raise ValueError("Guardian rounds disagree with the replay counters")

    # A previous fight or spell may already have wounded the guardian.
    entry_hp = events[start][16][2][0] if start != won else 0
    remaining, escaped = entry_hp, 0
    damage, periodic, items = [0]*6, 0, 0
    skipped, attacks, rounds = [], [], []
    for i in range(start+1, last):
        e = events[i]
        # An artifact proc (46) can snapshot the hit before its attack log (11).
        if e[0] in (11, 28, 45):
            hp = e[16][2][0]
            dealt = remaining - hp
            remaining = hp
            if e[0] == 11:
                damage[e[1]] += dealt
            elif e[0] == 28:
                periodic += dealt
            else:
                items += dealt
        if e[0] == 50 and e[1] == 0:
            # A field boss can flee. Its remaining HP is not damage.
            escaped, remaining = remaining, e[16][2][0]
        if e[0] == 25:
            skipped.append(i)
        if e[0] == 12:
            attacks.append(i)
        if e[0] == 10:
            rounds.append(i)
    if remaining:
        raise ValueError("The guardian still has HP after victory")
    return dict(attempts=starts, damage=damage, periodic=periodic, items=items, entry_hp=entry_hp,
                escaped_hp=escaped, skipped=skipped, attacks=attacks, rounds=rounds,
                start=start, end=last, victory=won)


def episode_summary(events, stats):
    victories = [i for i,e in enumerate(events) if victory_event(e[0], e[2])]
    order = [events[i][1] for i in victories]
    reserves = set(arena.EVENTS.metadata()["reserves"]) if arena.EVENTS else set()
    if (len(set(order)) != stats["defeated"] or len(order)-len(set(order)) != stats.get("event_rekills",0)
            or any(g not in reserves and n>1 for g,n in Counter(order).items())
            or not set(order).issubset(range(len(board.ENEMIES)))):
        raise ValueError("Missing or repeated victory")
    if stats.get("event_wins"):
        if not arena.EVENTS or events[-1][:2] != [17,1] or events[-2][0] != 51:
            raise ValueError("Missing terminal scenario event")
    elif arena.OBJECTIVE in arena.BOSS_OBJECTIVES:
        if (not order or order[-1] != board.MIZRAEL or stats["mizrael_wins"] != 1
                or victories[-1] != len(events)-2 or events[-1][:2] != [17,1]):
            raise ValueError("The route must end immediately on the guardian victory")
    elif not arena.EVENTS and len(order) != len(board.ENEMIES):
        raise ValueError("Missing or repeated victory")

    counts = Counter(e[0] for e in events)
    learned = Counter(e[2] for e in events if e[0] == 55)
    if (counts[55] != stats["skill_picks"] or counts[56] != stats["skill_thief_blocks"] or
            any(learned[i] != stats["learned_"+s.key] for i,s in enumerate(skills.SKILLS))):
        raise ValueError("Hero choices and trace disagree")
    if arena.EVENTS:
        triggered = Counter(e[1] for e in events if e[0] == 51)
        if (sum(triggered.values()) != stats["event_count"] or counts[54] != stats["event_forced"]
                or any(triggered[i] != stats[f"event_trigger_{i}"] for i in arena.EVENTS.ids.values())
                or sum(e[0]==53 and e[2]==1 for e in events) != stats["event_spell_kills"]):
            raise ValueError("Scenario and trace disagree")
    summons = [e[1] for e in events if e[0] == 42 and e[2] == 1]
    if summons != [e[1] for e in events if e[0] == 40 and e[2] == 1]:
        raise ValueError("Summoned victories disagree with the map")
    if (counts[9] != stats["battle_count"] or counts[8] != stats["upgrades"]
        or ("spell_kills" in stats and counts[42]-len(summons) != stats["spell_kills"])
        or ("summon_wins" in stats and len(summons) != stats["summon_wins"])
        or counts[18] != stats["purchases"] or counts[4] != stats["hires"]
        or counts[30] != sum(stats["combat_"+k] for k in ("50","100","200","life"))
        or counts[29]!=stats["equipped"]+stats.get("gear_reserved",0) or counts[31]!=stats["ruin0"]+stats["ruin1"]
        or counts[47]!=stats["temple_built"] or counts[48]!=stats["town0_upgrades"]+stats["town1_upgrades"]
        or counts[33]!=stats["ai_copies"] or counts[50]!=stats["fear_escapes"]
        or counts[49]!=stats["sale_events"]
        or sum(e[1] for e in events if e[0]==49)!=stats["sale_count"]
        or sum(e[2] for e in events if e[0]==49)!=stats["sale_gold"]
        or counts[7] != stats["nights"] or sum(events[-1][13]) != stats["hp"]
        or events[-1][8] != stats["final_gold"]
        or stats["final_gold"] + stats["spent"] + stats["gold_overflow"] !=
            400 + board.land.base_income(board.FACTION)[0]*stats["nights"] + stats["mine_gold"] + stats["ruin_income"] + stats.get("gear_sale",0) + stats.get("event_gold",0)
        or events[-1][7] != stats["defeated"] or events[-1][6] != stats["map"] + stats["battle"]):
        raise ValueError("Replay does not match the saved counters")
    # Each bottle can appear in at most one occupied hand. Reservations stay
    # inside the inventory until the combat event actually consumes them.
    for t,e in enumerate(events):
        if any(e[17].count(k+1)>v for k,v in enumerate(e[10][:4])):
            raise ValueError(f"Oversubscribed inventory at {t}")
        if e[0]==30:
            hand,item=e[1]&1,e[1]>>8
            if (events[t-1][17][hand]!=item or e[17][hand] or
                events[t-1][10][item-1]!=e[10][item-1]+1):
                raise ValueError(f"Bad combat potion at {t}")
    if board.MIZRAEL not in order:
        return None
    return guardian_summary(events, victories[order.index(board.MIZRAEL)], stats["mizrael_rounds"])


def reference_controls(folder, duration):
    """Same map, earlier objective. Retain the common boss metric, not its clear rate."""
    if folder is None:
        return None
    samples = []
    with (folder / "curve.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            point = json.loads(line)
            if point.get("phase") != "control" or point["elapsed"] > duration:
                continue
            row = [round(point["elapsed"], 3)]
            for mode in ("greedy", "sampled"):
                row.extend(round(point[mode][k], 7) for k in ("beat_mizrael", "reached_mizrael", "mizrael_entry", "mizrael_damage"))
            samples.append(row)
    if not samples:
        raise ValueError(f"No reference measurements under {folder}")
    return dict(name=folder.name, samples=samples)


def training(report):
    curve_fields = (
        "win_rate", "beat_mizrael", "reached_mizrael", "cleared_others", "fights_won",
        "loss_rate", "upgrades", "combat_potions", "deaths", "hires", "nights",
    )

    def rates(row):
        return [round(row[k] if k in row else row["totals"][k]/row["episodes"], 7) for k in curve_fields]

    curve, contact = [], []
    for line in (FOLDER/"curve.jsonl").read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        if p["phase"] != "control":
            continue
        control_size = p["greedy"]["episodes"]
        curve.append([round(p["elapsed"], 3), *rates(p["greedy"]), *rates(p["sampled"])])
        contact.append([round(p[v][k], 4) for v in ("greedy", "sampled")
                        for k in ("mizrael_entry", "mizrael_damage")])
    if not curve or ("controls" in report and len(curve) != report["controls"]):
        raise ValueError("Missing controls")
    if report.get("profile") == "pure_ppo":
        from report80 import holdout
        # A standalone PPO run already stores its holdout in final.json.
        final = {mode: holdout(report[mode]) for mode in ("greedy", "sampled")}
        stages = {k:report[k] for k in ("first80", "first90") if k in report}
        mission = {k:report[k] for k in ("objective","target","faction","min_wins","days","limit","observations")}
        return dict(curve=curve, final=final, stages=stages, metrics=report["training"], device=report["device"],
                    objective=report["objective"], duration=report["budget"], mission=mission, contact=contact,
                    controlEpisodes=control_size, reference=reference_controls(REFERENCE, report["budget"]),
                    initialization=report["initialization"], count=report["updates"], seed=report["seed"],
                    trials=1, interventions=[], limits=[], windows=[], diagnostics=final, profile="pure_ppo")
    fields = ("episodes","wins","win_rate","beat_mizrael","reached_mizrael","cleared_others",
              "win_given_visit","mizrael_protected_pair","wipe_count","timeout_count","upgrades","nights")
    final = {k:{field:report["holdout"][k][field] for field in fields} for k in ("greedy","sampled")}
    stages = report["stage_changes"].copy()
    for k in ("first_win","first80","first90"):
        if report[k]: stages[k] = report[k]["elapsed"]
    return dict(curve=curve, final=final, stages=stages, metrics=report["metrics"], device=report["device"],
                objective=report["mission"].get("objective","clear"), duration=report["budget"],
                mission=report["mission"], contact=contact, controlEpisodes=control_size,
                reference=reference_controls(REFERENCE, report["budget"]),
                initialization=report.get("initialization"),firstGreedy=report.get("first_win_greedy"),
                firstSampled=report.get("first_win_sampled"), windows=report.get("windows",[]),
                count=report["generations"], seed=report["seed"], trials=len(report["initial_seeds"]),
                interventions=report["proposals"], diagnostics=report["holdout"], factorial=report.get("final_limits"),
                limits=[{k:v for k,v in c.items() if k!='sha256'} for c in report.get("comparison",[])])


def collect(index,mode="greedy", *, output=None, extra=None):
    raw = cached(FOLDER,mode,index)
    if not raw["stats"]["wins"]:
        raise ValueError("Select an episode that completed the mission")
    events, choices, states, timeline = decode(raw)
    boss = episode_summary(events, raw["stats"])
    report = json.loads((FOLDER/"final.json").read_bytes())
    if report.get("profile") != "pure_ppo":
        report = json.loads((RESULTS/(RUN+".json")).read_bytes())
    shaped = arena.OBSERVATIONS in arena.PPO_VIEWS or bool(arena.EVENTS)
    breakdown = recorded_rewards(events, choices, raw["stats"]) if shaped else account(events, choices)
    used=set(range(1,35))|set(board.NUM[n] for n in board.KINDS)|set(board.OFFERS)
    used.add(board.ID[board.GUARDIAN_KEY])
    for event in events:
        used.update(event[12])
        if event[16]:
            used.update(event[16][0])
            used.update(event[16][7])
    used.update(k for k in range(min(320,len(board.UNITS))))
    def view(k):
        u=board.UNITS[k]
        meta=board._data.get(u.key,{})
        return dict(**{f:v for f,v in u._asdict().items() if f not in ('key','number')},
                    faction=meta.get("faction",""),element=meta.get("attack_type",""),
                    immune=meta.get('immunities',[]), twice=bool(meta.get('double_attack')),
                    spell=meta.get('attack_class',0),reach=meta.get('attack_reach',0),
                    fire=meta.get('attack_type')=='fire',
                    next=[v for _,v in board.TRANSITIONS.get(k,())],rank=bool(board.NEXT_RANK[k]))
    buildings=[{k:b[k] for k in ("name","unit","branch","gold","requires","blocks")} for b in board.BUILDINGS]
    data = dict(events=events, actions=choices, states=states, phases=arena.PHASES,
                equipment=arena.GEAR.metadata(board) if arena.GEAR else None,
                territory=dict(**board.territory_metadata(), timeline=timeline),
                scenario=arena.EVENTS.metadata() if arena.EVENTS else None,
                merchant=arena.gear_rules.sale_metadata(arena.GEAR,board),
                terrain=dict(**board.terrain_metadata(),cells=board.travel_terrain().tolist()),
                leader=board.start_metadata(),lord=board.ACADEMY.lord,
                potion_catalog=[board.POTION_BY_KEY[k] for k in board.POTIONS],
                stats=raw["stats"], rewards=breakdown, boss=boss, total=sum(breakdown.values()),
                reward_scope="immediate_by_phase" if shaped else "standard_by_component",
                seed=raw["seed"], episode=raw["index"]+1, mode=raw["mode"], hash=raw["sha"][:12],
                training=training(report), places=board.PLACES, groups=board.ENEMIES,
                goals=board.GOALS, loot=board.LOOT, blocks=sorted(board.BLOCKED),
                shops=[board.MERCHANT, board.TRAINER, board.MERC], shopsAccess=[board.COUNTER,board.LESSONS,board.HIRES],
                ruins=board.RUINS, relics=board.RELICS, wares=[board.POTIONS.index(k) for k in board.WARES],
                cityBonus=[5+5*c.level for c in board.CITIES],cityGate=[c.gate for c in board.CITIES],
                days=arena.MAX_DAYS, limit=arena.LIMIT, kinds=len(board.KINDS), stateCount=arena.STATES,
                strength=[round(board.danger(q)) for q in board.SQUADS],buildings=buildings,
                cities=[k.name for k in board.CITIES], items=board.CHESTS, home=board.HOME,
                hire=board.OFFERS, hireCost=board.PRICES, price=board.COSTS, moves=board.MOVES,
                units={i:view(i) for i in sorted(used)})
    if extra:
        data.update(extra)
    if output is None:
        # Older single-faction clients have no wolf-form event.
        for event in events:
            if event[0] == 36:
                event[0] = 35
    record = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",",":")).replace("</", "<\\/")
    destination = output or SITE/"data.js"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("window.FRONTIER="+record+";\n", encoding="utf-8")
    print(f"{len(events)} frames, {len(choices)} decisions, {len(states)} distinct observations, {len(record)} chars")
    if boss:
        print("Shared damage:", boss["damage"], " lost turns:",len(boss["skipped"]), "reward:",breakdown)
    print("Frames:",Counter(row[0] for row in events))


def portable():
    html = (SITE/"index.html").read_text(encoding="utf-8")
    css = (SITE/"style.css").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="style.css">', '<style>'+css+'</style>')
    for js in ("data","app"):
        script = (SITE/(js+".js")).read_text(encoding="utf-8")
        html = html.replace(f'<script src="{js}.js"></script>',"<script>"+script+"</script>")
    for f in SITE.iterdir():
        if f.suffix not in (".webp",".png"):
            continue
        if f.name not in html:
            raise ValueError(f"Unused asset: {f.name}")
        uri = "data:image/"+f.suffix[1:]+";base64,"+base64.b64encode(f.read_bytes()).decode()
        html = html.replace(f.name,uri)
    if '<script src="' in html or '<link rel="stylesheet"' in html:
        raise RuntimeError("The offline file still depends on external files")
    name="mizrael-replay.html" if arena.OBJECTIVE=="mizrael" else "march80-replay.html"
    (RESULTS/name).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index",type=int,help="zero-based holdout index")
    cli.add_argument("--mode",choices=("greedy","sampled"),default="greedy")
    cli.add_argument("--run",type=Path,default=FOLDER,help="Local campaign directory")
    cli.add_argument("--reference",type=Path,help="Previous clear-map run for matching boss metrics")
    args=cli.parse_args()
    FOLDER=args.run.resolve()
    RUN=FOLDER.name
    REFERENCE=args.reference
    arena.configure_run(FOLDER)
    if arena.OBJECTIVE=="mizrael":
        SITE=ROOT/"mizrael-site"/"dist"
    collect(args.index,args.mode)
    if (SITE/"app.js").is_file():
        portable()
