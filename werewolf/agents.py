"""Baseline agents for the 8-player game.

A Seat plays whatever role it is dealt, delegating to a villager policy or a werewolf policy.
"""
import numpy as np
from werewolf.env import VILLAGER, WOLF, candidate_features


class Seat:
    def __init__(self, villager_policy, wolf_policy):
        self.policies = {VILLAGER: villager_policy, WOLF: wolf_policy}
        self.role = None

    def start(self, seat, role):
        self.seat, self.role = seat, role
        p = self.policies[role]
        if hasattr(p, "start"):
            p.start(seat, role)

    def vote(self, obs, candidates):
        return self.policies[self.role].vote(obs, candidates)

    def speak(self, obs, candidates):
        p = self.policies[self.role]
        return p.speak(obs, candidates) if hasattr(p, "speak") else (0, None)

    def end(self, reward):
        p = self.policies[self.role]
        if hasattr(p, "end"):
            p.end(reward)


class RandomPolicy:
    def __init__(self, rng):
        self.rng = rng

    def vote(self, obs, candidates):
        return int(self.rng.choice(candidates))


def suspicion_score(f):
    """Villager heuristic: votes against revealed villagers minus votes for revealed wolves."""
    against_v, for_w = f[0], f[1]
    return against_v - for_w


class HeuristicVillager:
    """Vote for the living player with the worst voting record.
    Ties go to the current vote leader (sequential ballot), otherwise at random."""
    def __init__(self, rng):
        self.rng = rng

    def vote(self, obs, candidates):
        feats = {c: candidate_features(obs, c) for c in candidates}
        best = max(suspicion_score(f) for f in feats.values())
        tied = [c for c in candidates if suspicion_score(feats[c]) == best]
        leaders = [c for c in tied if feats[c][4]]
        return int(self.rng.choice(leaders or tied))


class HeuristicWolf:
    """Both werewolves vote for the same villager: the one that looks most suspicious to
    the village (so the wolves blend in), preferring the current leader, then lowest seat."""
    def vote(self, obs, candidates):
        for voter, target in obs.today:            # sequential ballot: follow a partner who voted
            if voter in obs.partners and target in candidates:
                return int(target)
        targets = [c for c in candidates if c not in obs.partners]
        feats = {c: candidate_features(obs, c) for c in targets}
        best = max(suspicion_score(f) for f in feats.values())
        tied = [c for c in targets if suspicion_score(feats[c]) == best]
        leaders = [c for c in tied if feats[c][4]]
        return int(min(leaders or tied))
