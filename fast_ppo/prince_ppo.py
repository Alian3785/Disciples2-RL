"""Episode-level PPO for the Legions mission S106.

The actor chooses one strategy at reset. Each strategy makes its own decisions
throughout a normal game. The return is one scalar per completed episode, so
the critic has one state and no bootstrap term. CUDA runs the games. NumPy
updates the small categorical distribution over a fixed population.
"""
import json
from pathlib import Path

import numpy as np


class PrincePPO:
    def __init__(self, genomes, seed=42, lr=.15, epochs=5, clip=.2, entropy=.01):
        self.genomes = np.array(genomes, order="C", copy=True)
        if (self.genomes.ndim != 2 or not self.genomes.size
                or self.genomes.dtype.kind not in "iuf" or not np.isfinite(self.genomes).all()):
            raise ValueError("Expected a nonempty matrix of finite numeric strategies")
        if (not np.isfinite([lr, clip, entropy]).all() or lr <= 0 or not 0 < clip < 1
                or entropy < 0 or epochs < 1 or int(epochs) != epochs):
            raise ValueError("Invalid PPO hyperparameters")
        self.rng = np.random.default_rng(seed)
        self.lr, self.epochs = float(lr), int(epochs)
        self.clip, self.entropy = float(clip), float(entropy)
        self.value = 0.
        self.steps = self.updates = self.episodes = 0
        self.logits = np.zeros(len(self.genomes))
        self.m = np.zeros_like(self.logits)
        self.v = np.zeros_like(self.logits)

    @property
    def probs(self):
        weights = np.exp(self.logits - self.logits.max())
        return weights / weights.sum()

    @property
    def best(self):
        return int(self.logits.argmax())

    def sample(self, n):
        """Use genomes[ids] in the simulator, keeping results in the same order."""
        return self.rng.choice(len(self.genomes), size=n, p=self.probs).astype(np.int32)

    def _step(self, gradient):
        self.steps += 1
        self.m = .9 * self.m + .1 * gradient
        self.v = .999 * self.v + .001 * gradient**2
        mean = self.m / (1 - .9**self.steps)
        variance = self.v / (1 - .999**self.steps)
        self.logits += self.lr * mean / (np.sqrt(variance) + 1e-8)
        # Keep every strategy's likelihood ratio defined in long runs.
        self.logits = np.maximum(self.logits - self.logits.max(), -40.)

    def update(self, ids, rewards, wins=None):
        """Run once per on-policy batch. Optional win flags are metrics only."""
        ids = np.asarray(ids)
        rewards = np.asarray(rewards, dtype=np.float64)
        if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= len(self.genomes)):
            raise ValueError("Expected one valid strategy ID per episode")
        if rewards.shape != ids.shape or not np.isfinite(rewards).all():
            raise ValueError("Expected one finite reward per episode")
        metrics = {}
        if wins is not None:
            wins = np.asarray(wins)
            if wins.shape != ids.shape or not ((wins == 0) | (wins == 1)).all():
                raise ValueError("Expected one binary victory flag per episode")
            metrics.update(wins=int(wins.sum()), win_rate=float(wins.mean()))

        old = self.probs
        mean = float(rewards.mean())
        std = float(rewards.std())
        # Limit the error of a stale baseline when the reward scale changes.
        # Constant rewards then give zero policy signal, even on the first update.
        baseline = np.clip(self.value, mean - std, mean + std)
        adv = (rewards - baseline) / max(std, 1e-8)
        low, high = 1 - self.clip, 1 + self.clip
        p = old
        ratio = np.ones(len(ids))
        for epoch in range(self.epochs):
            # Differentiate min(r*A, clip(r)*A) per game before aggregating.
            active = np.where(adv > 0, ratio < high, ratio > low)
            scores = np.bincount(ids.astype(np.intp, copy=False), weights=active * adv * ratio,
                                 minlength=len(p)) / len(ids)
            gradient = scores - scores.sum() * p
            logp = np.log(p)
            gradient -= self.entropy * p * (logp - p @ logp)
            self._step(gradient)
            p = self.probs
            ratio = p[ids] / old[ids]
            kl = float(old @ np.log(old / p))
            if kl > .03:
                break

        # A half-step of gradient descent on the scalar critic's half-MSE.
        value_loss = float(np.mean((rewards - self.value)**2))
        self.value += .5 * (mean - self.value)
        self.updates += 1
        self.episodes += len(ids)
        objective = np.minimum(ratio * adv, ratio.clip(low, high) * adv)
        metrics.update(updates=self.updates, episodes=self.episodes, batch_size=len(ids),
                       mean_reward=mean, std_reward=std, value=self.value, value_mse=value_loss,
                       policy_loss=-float(objective.mean()), entropy=-float(p @ np.log(p)),
                       kl=kl, clip_fraction=float(np.mean((ratio < low) | (ratio > high))),
                       epochs=epoch + 1, best=self.best, best_prob=float(p[self.best]))
        return metrics

    def save(self, path):
        state = dict(version=1, lr=self.lr, epochs=self.epochs, clip=self.clip,
                     entropy=self.entropy, value=self.value, steps=self.steps,
                     updates=self.updates, episodes=self.episodes, rng=self.rng.bit_generator.state)
        with Path(path).open("wb") as stream:
            np.savez_compressed(stream, state=json.dumps(state, allow_nan=False),
                                genomes=self.genomes, logits=self.logits, m=self.m, v=self.v)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            state = json.loads(str(data["state"]))
            if state["version"] != 1:
                raise ValueError("Unsupported Prince PPO checkpoint")
            agent = cls(data["genomes"], lr=state["lr"], epochs=state["epochs"],
                        clip=state["clip"], entropy=state["entropy"])
            for key in ("logits", "m", "v"):
                array = data[key]
                if array.shape != agent.logits.shape or not np.isfinite(array).all():
                    raise ValueError(f"Bad checkpoint array {key}")
                setattr(agent, key, array)
        agent.rng.bit_generator.state = state["rng"]
        agent.value, agent.steps = state["value"], state["steps"]
        agent.updates, agent.episodes = state["updates"], state["episodes"]
        return agent
