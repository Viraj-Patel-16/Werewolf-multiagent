"""Voting records, public statements and a shared night decision for the wolves."""
from collections import Counter

from werewolf.agents import HeuristicVillager, suspicion_score
from werewolf.env import WOLF, candidate_features
from werewolf.learners import LearningPolicy


def record_score(obs, player):
    score = suspicion_score(candidate_features(obs, player))
    partners = Counter()
    for votes, totals in zip(obs.past_votes, obs.past_tallies):
        target = dict(votes).get(player)
        if target is None:
            continue
        score += int(totals[target] == 1)
        partners.update(v for v, t in votes if v != player and t == target)
    return score + int(any(n >= 2 for n in partners.values()))


class RecordVillager(HeuristicVillager):
    def vote(self, obs, candidates):
        scores = {c: record_score(obs, c) for c in candidates}
        top = max(scores.values())
        tied = [c for c in candidates if scores[c] == top]
        leaders = [c for c in tied if candidate_features(obs, c)[4]]
        return int(self.rng.choice(leaders or tied))


class Investigator(HeuristicVillager):
    def vote(self, obs, candidates):
        known = dict(obs.inspection)
        wolves = [c for c in candidates if known.get(c) == WOLF]
        unknown = [c for c in candidates if c not in known]
        return super().vote(obs, wolves or unknown or candidates)


def choose_key(table, options):
    if not table.greedy and table.rng.random() < table.epsilon:
        return options[int(table.rng.integers(len(options)))]
    best = max(table.value(k) for _, k in options)
    tied = [(a, k) for a, k in options if table.value(k) == best]
    return tied[int(table.rng.integers(len(tied)))]


class Speaker(LearningPolicy):
    def speak(self, obs, candidates):
        options = [((0, None), ("say", obs.day, 0))]
        for c in candidates:
            f = candidate_features(obs, c)
            for sign in (1, -1):
                options.append(((sign, c), ("say", obs.day, sign) + f))
        choice, key = choose_key(self.scorer, options)
        self.used.append(key)
        return choice

    def vote(self, obs, candidates):
        balance = Counter()
        for speaker, sign, target in obs.messages:
            if speaker != obs.me:
                balance[target] += sign
        options = []
        for c in candidates:
            net = max(-2, min(2, balance[c]))
            key = ("vote", obs.day, net) + candidate_features(obs, c)
            options.append((c, key))
        target, key = choose_key(self.scorer, options)
        self.used.append(key)
        return target


def night_features(obs, c):
    wolves = {obs.me, *obs.partners}
    vote = dict(obs.past_votes[-1]).get(c) if obs.past_votes else None
    accused = any(v == c and sign == 1 and t in wolves for v, sign, t in obs.messages)
    return (int(vote in wolves), int(accused), int(vote in obs.alive and vote not in wolves),
            candidate_features(obs, c)[1])


class NightPolicy:
    def __init__(self, mode, table):
        self.mode, self.table = mode, table

    def start(self):
        self.used = []

    def choose(self, obs, candidates):
        features = {c: night_features(obs, c) for c in candidates}
        if self.mode == "learned":
            options = [(c, (obs.day,) + f) for c, f in features.items()]
            target, key = choose_key(self.table, options)
            self.used.append(key)
            return target
        index = {"retaliate": 0, "accuser": 1, "frame": 2, "threat": 3}[self.mode]
        best = max(f[index] for f in features.values())
        return int(self.table.rng.choice([c for c, f in features.items() if f[index] == best]))

    def end(self, reward):
        self.table.update(self.used, reward)
