"""Weight proposals for the five Frontier search stages.

All alternatives are evaluated by real rollouts. Observations referenced in a
proposal define directions in parameter space, never a list of actions at play.
Banks are ordered as in frontier.PHASES. Only actor columns 0..8 are perturbed.
"""

import numpy as np

import march as frontier
from march_proposals import menu_weights


def proposal_generator(stage, rng):
    banks = np.searchsorted(frontier.PHASES, np.arange(frontier.STATES), side="right") - 1

    early = menu_weights([5, 20, 20, 15, 5, 3, 3, 3, 1, 8, 1, 7, 18, 3, 5, 6], civic=8, town=4)
    late = menu_weights([4, 10, 9, 16, 14, 2, 6, 6, 1, 5, 1, 12, 8, 3, 5, 6], civic=5, town=3)

    def mutate(pool, level):
        w = pool[rng.integers(len(pool))].copy()
        if rng.random() < 0.48:
            w2 = pool[rng.integers(len(pool))]
            b = rng.random(frontier.BANKS) < rng.uniform(0.1, 0.6)
            w[b] = w2[b]
        freq = early if level < 0.01 else late
        choices = rng.choice(frontier.BANKS, rng.geometric(0.71), replace=True, p=freq / freq.sum())
        for bank in choices:
            lo, hi = (-1.6, -0.2) if level < 0.18 else ((-2.2, -0.25) if level < 0.85 else (-2.5, -0.35))
            scale = 10 ** rng.uniform(lo, hi)
            u = w[bank, :1024].reshape(32, 32)
            v = w[bank, 1024:].reshape(32, 16)[:, :9]
            if rng.random() < 0.19:
                # Explore a single decision feature without disrupting unrelated phases.
                j = int(rng.integers(32))
                k = int(rng.integers(9))
                v[:, k] += scale * rng.normal(size=32)
                u[j, :] += scale * rng.normal(size=32)
            elif rng.random() < 0.6:
                u += scale * rng.normal(size=u.shape)
            if rng.random() < 0.7:
                v += scale * rng.normal(size=v.shape)
            if rng.random() < 0.45:
                v *= rng.uniform(0.56, 1.42) if stage == 4 else rng.uniform(0.55, 1.8)
        return w

    # Project one logit at a sampled observation. Perturbations only change
    # trainable MLP weights. No map transitions or legal moves are overridden.
    features = frontier.features()
    legal = frontier.action_mask()

    # Restrict shop and field proposals to real choices, skipping padding and
    # singleton menus bypassed by the simulator.
    def decisions(start, stop):
        return start + np.flatnonzero(legal[start:stop].sum(axis=1) > 1)
    shop_rows = decisions(frontier.SHOP, frontier.CIVIC)
    tonic_rows = decisions(frontier.TONIC, frontier.SHOP)

    def pivot(w, row, gate=None):
        bank = banks[row]
        choices = np.flatnonzero(legal[row])
        if len(choices) < 2:
            return
        u = w[bank, :1024].reshape(32, 32)
        v = w[bank, 1024:].reshape(32, 16)[:, :9]
        x = features[row]
        h = np.tanh(x @ u)
        logits = h @ v
        top = choices[np.argmax(logits[choices])]
        target = int(rng.choice(choices[choices != top]))
        margin = rng.uniform(1, 9)
        if gate is not None and rng.random() < 0.70:
            # A local exploration direction conditioned on a visible phase feature.
            j = int(rng.choice(np.argsort(np.linalg.norm(v, axis=1))[:7]))
            u[:, j] = 0.0
            v[j, :] = 0.0
            u[gate, j] = 2.0
            h = np.tanh(x @ u)
            logits = h @ v
            v[j, target] = (logits[top] - logits[target] + margin) / max(0.01, h[j])
        else:
            delta = (logits[top] - logits[target] + margin) * h / max(0.01, h @ h)
            v[:, target] += delta

    def propose(pool, level, health):
        if rng.random() < 0.42:
            return mutate(pool, level)
        w = pool[rng.integers(len(pool))].copy()
        mode = rng.random()
        if health["reached_mizrael"] < 0.30 and rng.random() < 0.76:
            # Correlated exploration in goal selection and its nested destination menu.
            quest = int(rng.choice([384, 384, 384, 416, 400]))
            pivot(w, frontier.GOAL + quest + 512 * int(rng.integers(8, 16)))
            if rng.random() < 0.64:
                pivot(w, frontier.CAPITAL + int(rng.integers(192, 256)), 15)
            return w
        if mode < 0.17:
            q = int(rng.choice([384, 400, 408, 416, 511, 447]))
            pivot(w, frontier.GOAL + q + 512 * int(rng.integers(16)))
            if rng.random() < 0.55:
                pivot(w, frontier.CAPITAL + int(rng.integers(256)))
        elif mode < 0.27:
            pivot(
                w,
                frontier.LANDMARK
                + int(rng.choice([511, 287, 263, 447, 415, 271]))
                + 512 * int(rng.integers(16)),
            )
        elif mode < 0.58:
            for i in range(1 + int(rng.random() < 0.30)):
                place = int(rng.choice([0, 1, 2, 4, 5, 5, 5]))
                mask = 32 + 128 * int(rng.integers(2)) + int(rng.integers(16))
                if place in (1, 2):
                    mask |= 64
                pivot(w, frontier.FIELD + mask + 256 * (place * 6 + int(rng.integers(3))), 20 + place)
        elif mode < 0.85:
            phase = int(rng.choice([0, 1, 4, 5, 5, 6, 7, 8, 8, 8, 8]))
            live = int(rng.choice([31, 63, 61, 55, 47, 39, 23, 29, 59]))
            pivot(w, frontier.SLOT + live + 64 * (2 + 7 * phase), 21 + phase)
        elif mode < 0.93:
            pivot(w, rng.choice(shop_rows))
        else:
            pivot(w, rng.choice(tonic_rows))
        if rng.random() < 0.22:
            return mutate([w], level)
        return w

    def local_move(w, targets):
        # A profile can split e.g. the goal menu at the capital threshold.
        # Fit only rows that actually use the same trainable weights.
        bank = banks[targets[0]]
        targets = targets[banks[targets] == bank]
        # Minimum perturbation in output space over other legal observations.
        # This can change a saturated action without losing unrelated decisions.
        lo, hi = (*frontier.PHASES, frontier.STATES)[bank : bank + 2]
        u = w[bank, :1024].reshape(32, 32)
        v = w[bank, 1024:].reshape(32, 16)[:, :9]
        reference = rng.integers(lo, hi, 192)
        h = np.tanh(features[reference] @ u).astype("d")
        anchors = np.tanh(features[targets] @ u).astype("d")
        common = np.flatnonzero(legal[targets].all(0))
        if len(common) < 2:
            return
        logits = anchors @ v
        top = common[np.argmax(logits[:, common].mean(0))]
        target = int(rng.choice(common[common != top]))
        advantage = logits[:, common].max(axis=1) - logits[:, target] + rng.uniform(1, 9)
        lhs = h.T @ h + 0.6 * np.eye(32) + 16 * anchors.T @ anchors
        shift = np.linalg.solve(lhs, 16 * anchors.T @ advantage)
        v[:, target] += rng.uniform(1.0, 1.4) * shift

    def adapt(w, health):
        if health["reached_mizrael"] < 0.45:
            goals = rng.choice([384, 416, 448, 480, 400], size=4, p=[0.55, 0.25, 0.04, 0.04, 0.12])
            flags = rng.choice([8, 9, 10, 12, 13, 14], size=4)
            local_move(w, frontier.GOAL + goals + 512 * flags)
            if rng.random() < 0.77:
                local_move(w, frontier.CAPITAL + rng.integers(192, 256, 5))
        else:
            subtype = rng.integers(8)
            if subtype <= 2:
                fl = int(rng.choice([0, 1, 2, 4, 5, 5, 5]))
                mask = (
                    32
                    + (64 if fl in (1, 2) else 0)
                    + 128 * rng.integers(2, size=6)
                    + rng.integers(16, size=6)
                )
                local_move(w, frontier.FIELD + mask + 256 * (fl * 6 + rng.integers(3, size=6)))
            elif subtype <= 4:
                phase = int(rng.choice([4, 5, 8, 8, 8]))
                masks = rng.choice([31, 63, 61, 55, 47, 39, 23, 29, 59], size=2)
                local_move(w, frontier.SLOT + masks + 64 * (2 + 7 * phase))
            elif subtype == 5:
                local_move(w, frontier.CAPITAL + rng.integers(64, 256, 4))
            elif subtype == 6:
                local_move(
                    w,
                    frontier.LANDMARK + rng.choice([511, 287, 263, 447], 3) + 512 * rng.integers(16, size=3),
                )
            else:
                local_move(
                    w, frontier.GOAL + rng.choice([384, 400, 416, 511], 4) + 512 * rng.integers(16, size=4)
                )
        return w

    def choose_child(pool, level, health):
        if rng.random() < 0.44:
            return adapt(pool[rng.integers(len(pool))].copy(), health)
        return propose(pool, level, health)

    def nearby(w, b, row, active, counts):
        rows = active[banks[active] == b]
        # Anchor output changes on observed states and penalize changes to decisions
        # more often encountered elsewhere. All edits are to ordinary MLP parameters.
        u = w[b, :1024].reshape(32, 32)
        v = w[b, 1024:].reshape(32, 16)[:, :9]
        x = features[row]
        h = np.tanh(x @ u).astype("d")
        accessible = np.flatnonzero(legal[row])
        if len(accessible) < 2 or h @ h < 1e-10:
            return
        logits = h @ v
        top = accessible[np.argmax(logits[accessible])]
        other = accessible[accessible != top]
        alt = int(rng.choice(other))
        if rng.random() < 0.30:
            alt = int(other[np.argmax(logits[other])])
        rows = rows[(rows != row) & (legal[rows, alt] | legal[rows, top])]
        if len(rows) > 384:
            rows = rng.choice(rows, size=384, replace=False)
        ref = np.tanh(features[rows] @ u).astype("d")
        importance = (counts[rows] + 1.0) ** 0.35
        matrix = ref.T @ (importance[:, None] * ref) + 10 ** rng.uniform(-2, 1) * np.eye(32)
        direction = np.linalg.solve(matrix, h)
        gain = (logits[top] - logits[alt] + rng.uniform(0.5, 8.5)) / max(1e-9, h @ direction)
        balance = rng.uniform(0.25, 0.95)
        v[:, alt] += balance * gain * direction
        v[:, top] -= (1.0 - balance) * gain * direction

    def propose_on_policy(pool, level, health, support):
        if stage == 0:
            return mutate(pool, level)
        if stage == 1:
            return propose(pool, level, health)
        if stage == 2 or rng.random() < (0.54 if stage == 3 else 0.26):
            return choose_child(pool, level, health)
        active, cdf, counts = support
        w = pool[rng.integers(len(pool))].copy()
        for _ in range(1 + int(rng.random() < 0.22)):
            row = active[min(len(active) - 1, np.searchsorted(cdf, rng.random()))]
            b = int(banks[row])
            if stage == 4 and rng.random() < 0.62:
                nearby(w, b, row, active, counts)
            elif rng.random() < 0.53:
                rows = active[banks[active] == b]
                similar = rows[(legal[rows] & legal[row]).sum(axis=1) >= 2]
                targets = np.array([row])
                if rng.random() < 0.37:
                    targets = np.append(targets, rng.choice(similar, size=2))
                local_move(w, targets)
            else:
                pivot(w, row)
        return w

    return propose_on_policy
