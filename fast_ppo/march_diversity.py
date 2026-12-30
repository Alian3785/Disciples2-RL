"""Optional diversity archive and correlated mutations for Frontier.

The archive holds weights from the current run only. The priors below edit
trainable hidden units in a subset of offspring. Nothing is evaluated by this
module at play time, and neither the legal masks nor the simulator are changed.
"""

import numpy as np
from march_proposals import menu_bank


def training_score(m, stage):
    """Reward promising preparations during search, retire them after discovery."""
    a, n = m["totals"], m["episodes"]
    progress = min(1.0, m["fights_won"] / 66.0)
    reach = m["reached_mizrael"]
    readiness = (
        4.0 * a["end_two_incubi"] / n * progress
        + 0.8 * a["buy_invulnerability"] / n * progress
        + 0.9 * a["buy_accuracy"] / n
        + 2.0 * reach * min(m["mizrael_incubi"], 2.0)
        + 1.5 * a["mizrael_first_armor"] / n
        + 4.0 * a["mizrael_first_armored_incubi"] / n
        + 2.0 * a["mizrael_first_accuracy_incubi"] / n
        + 6.0 * a["mizrael_first_protected_pair"] / n
    )
    return (0.0 if stage == 4 else 0.45 if stage == 3 else 1.0) * readiness


def finish_score(pair):
    # The final comparison has no reward for a particular army or inventory.
    x, y = (m["win_rate"] for m in pair)
    return 0.65 * min(x, y) + 0.35 * max(x, y)


class Archive:
    """Preserve different army and preparation profiles even when one dominates."""

    def __init__(self, guardian=False):
        self.guardian = guardian
        self.cells = {}
        self.last_gain = None
        self.high = 0.0
        self.stalls = 0
        self.explore_until = -1

    def observe(self, rated):
        for _, w, pair in rated:
            m = pair[0]
            a, n = m["totals"], m["episodes"]
            if m["fights_won"] < 9 and not (self.guardian and m["win_rate"]):
                continue
            two = a["end_two_incubi"] / n >= 0.4
            kind = 2 if two else int(a["end_incubi"] / n >= 0.45)
            supply = (
                2 if a["mizrael_first_armored_incubi"] / n > 0.4 else int(a["buy_invulnerability"] / n > 0.8)
            )
            # Keep competing starts with a large unit and with an elemental
            # damage source even before reaching the capital.
            key = kind, supply, int(a["big_hires"]/n>.4), int(a["hire_1"]/n>=1.5)
            value = sum(
                (min(18.0,q["fights_won"]) if self.guardian else q["fights_won"]) * 0.4
                + 8 * q["reached_mizrael"]
                + (0 if self.guardian else 6 * q["cleared_others"])
                + 24 * q["beat_mizrael"]
                + 100 * q["win_rate"]
                + 9 * q["mizrael_damage"] * q["reached_mizrael"] / 900
                for q in pair
            )
            if key not in self.cells or value > self.cells[key][0]:
                self.cells[key] = value, w

    def update(self, now, level, save):
        if self.last_gain is None or level > self.high + 0.012:
            self.high, self.last_gain = level, now
        if now - self.last_gain >= (35 if level < 0.1 else 65):
            self.stalls += 1
            self.explore_until = now + (25 if level < 0.4 else 13)
            self.last_gain = now
        for cell, (_, w) in self.cells.items():
            save("archive_"+"_".join(map(str,cell)), w)
        return dict(cells=len(self.cells), stalls=self.stalls, exploring=now < self.explore_until)

    def propose(self, rng, pool, champion, level, now, ordinary):
        broaden = now < self.explore_until
        if level > 0.10 and rng.random() < (0.16 if level < 0.85 else 0.055):
            parent = champion if rng.random() < 0.6 else pool[rng.integers(len(pool))]
            return temperature_proposal(parent, rng)
        if level > 0.6 and not broaden and rng.random() < 0.90:
            return ordinary(pool)
        if self.cells and rng.random() < (0.5 if broaden else 0.22):
            bank = list(self.cells.values())
            donor = bank[rng.integers(len(bank))][1]
            w = champion.copy()
            group = rng.choice(6)
            blocks = [(9, 5), (3, 4, 6, 7), (0, 1, 2, 11), (12,13,14), (2, 7, 15), (1, 3)]
            selected = [menu_bank(menu) for menu in blocks[group]]
            w[selected] = donor[selected]
            if rng.random() < 0.5:
                return ordinary([w])
        elif rng.random() < (0.32 if level < 0.1 else 0.55):
            return ordinary(pool)
        else:
            w = (champion if rng.random() < 0.36 else pool[rng.integers(len(pool))]).copy()
        return correlated(w, rng, level)


def temperature_proposal(parent, rng):
    """Evolve how peaked the decision probabilities are, keeping action masks intact.

    Scale just the actor output columns. The value function is unchanged.
    Comparisons always use the same sampling code and the game still makes a
    separate draw at each stochastic decision, including repeated states.
    """
    w = parent.copy()
    logits = w[:, 1024:].reshape(len(w), 32, 16)[:, :, :9]
    groups = [(1, 2, 11, 15), (0, 1, 2, 11), (12,), (3, 4, 6, 7), (5,9), (13,14), (16,17), None]
    chosen = groups[rng.integers(len(groups))]
    scale = float(rng.choice([0.75, 1.4, 2.0, 3.0, 4.0, 6.0]))
    for bank in (range(len(w)) if chosen is None else map(menu_bank, chosen)):
        logits[bank] *= min(scale, 24.0 / max(0.01, float(logits[bank].std())))
    return w


def correlated(w, rng, level):
    # A finite preference on a visible feature is a search direction, not a
    # constraint on the action. In particular these proposals can lose selection.
    used = {}

    def tilt(menu, feature, amounts):
        bank = menu_bank(menu)
        u = w[bank, :1024].reshape(32, 32)
        v = w[bank, 1024:].reshape(32, 16)[:, :9]
        available = used.setdefault(bank, list(np.argsort(np.linalg.norm(v, axis=1))))
        i = available.pop(0)
        u[:, i] = 0
        u[feature, i] = 1.7
        v[i, :] = 0
        gain = rng.uniform(0.8, 1.3) * min(6.0, max(1.0, np.std(v) / 1.8))
        for act, amount in amounts.items():
            v[i, act] = amount * gain

    strength = rng.uniform(5.0, 14.0)
    factors = rng.random(6) < np.array([0.34, 0.4, 0.52, 0.45, 0.32, 0.3]) * (1.0 if level < 0.2 else 0.6)
    if not factors.any():
        factors[rng.integers(6)] = True
    if factors[0]:
        # Explore a caster specialization and hiring together.
        tilt(9, 0, {1: strength, 2: strength * 0.96, 3: strength * 0.28, 0: strength * 0.1})
        tilt(9, 22, {3: strength * 1.6})
        tilt(5, 5, {1: strength})
    if factors[1]:
        # Compare shopping, hiring, and deferring purchases.
        tilt(3, 22, {7: strength * 1.5})
        tilt(7, 7, {1: strength, 2: strength * 0.8})
        if rng.random() < 0.6:
            tilt(3, 21, {7: strength})
        if rng.random() < 0.6:
            tilt(2, 2, {0: rng.uniform(1, 8), 5: rng.uniform(1, 8), 6: rng.uniform(0.5, 6)})
    if factors[2]:
        # Move the distribution over when to use a tonic, with independent
        # preferences away from and near the enemy capital.
        tilt(3, 3, {6: -strength})
        tilt(3, 25, {6: strength * rng.uniform(2.2, 3.8)})
    if factors[3]:
        # Explore pairings of armor and accuracy in the rear rank. The network
        # still chooses each target from the actual mask, including injured slots.
        slots = rng.choice([3, 4, 5], 2, replace=False) if rng.random() < 0.32 else [3, 4]
        for feature in (26, 29):
            bias = {int(k): strength * 1.7 for k in slots}
            if feature == 29:
                bias.update({0: strength * 0.6, 1: strength * 0.75, 2: strength * 0.6})
            tilt(4, feature, bias)
        if rng.random() < 0.45:
            tilt(4, 27, {int(rng.choice([0, 1, 2])): strength})
    if factors[4]:
        # Explore the last destinations using the two visible clearance flags.
        tilt(11, int(rng.choice([14, 15, 15])), {1: strength * 1.9})
        if rng.random() < 0.67:
            tilt(1, int(rng.choice([19, 20, 20])), {7: rng.uniform(2, 11)})
    if factors[5]:
        # Joint mutations in landmark choices and the army's vacancies.
        tilt(2, int(rng.choice([2, 20, 20])), {j: rng.normal(0, 4) for j in range(8)})
        if rng.random() < 0.5:
            tilt(1, 17, {7: rng.uniform(-2, 9), 8: rng.uniform(-3, 6)})
    return w
