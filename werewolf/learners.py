"""Tabular learners that score each candidate by its features.

The table maps (day, candidate features) -> estimated return of voting for that candidate.
Updates are every-visit Monte Carlo: after the game, each vote's entry moves toward the
final reward (+1 win, -1 loss) with step size alpha. Exploration is epsilon-greedy.

Shared learning: one table per role, used and updated by every seat holding that role.
Independent learning: each seat keeps its own pair of tables.
"""
import numpy as np
from werewolf.env import candidate_features


class TabularScorer:
    def __init__(self, rng, alpha=0.05, epsilon=0.1, init=0.0):
        self.q, self.rng = {}, rng
        self.alpha, self.epsilon, self.init = alpha, epsilon, init
        self.greedy = False

    def value(self, key):
        return self.q.get(key, self.init)

    def choose(self, obs, candidates):
        keys = {c: (obs.day,) + candidate_features(obs, c) for c in candidates}
        if not self.greedy and self.rng.random() < self.epsilon:
            c = int(self.rng.choice(candidates))
        else:
            vals = {c: self.value(k) for c, k in keys.items()}
            best = max(vals.values())
            c = int(self.rng.choice([c for c in candidates if vals[c] == best]))
        return c, keys[c]

    def update(self, keys, reward):
        if self.greedy:
            return
        for k in keys:
            v = self.value(k)
            self.q[k] = v + self.alpha * (reward - v)


class LearningPolicy:
    """Per-seat wrapper that remembers which table entries it used this game."""
    def __init__(self, scorer):
        self.scorer, self.used = scorer, []

    def start(self, seat, role):
        self.used = []

    def vote(self, obs, candidates):
        c, key = self.scorer.choose(obs, candidates)
        self.used.append(key)
        return c

    def end(self, reward):
        self.scorer.update(self.used, reward)
        self.used = []
