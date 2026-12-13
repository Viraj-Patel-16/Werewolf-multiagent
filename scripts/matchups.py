"""Evaluate frozen policies on fresh games. The observer never supplies labels to agents."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from werewolf.env import BALLOTS, WerewolfGame, candidate_features, VILLAGER, WOLF
from werewolf.agents import Seat, RandomPolicy, HeuristicVillager, HeuristicWolf, suspicion_score
from werewolf.strategies import RecordVillager, Investigator, record_score
from werewolf.learners import TabularScorer, LearningPolicy

OUT = ROOT / "results"


def load_tables(ballot, seed, rng):
    path = OUT / "curves" / f"{ballot}_shared_selfplay_s{seed}_tables.txt"
    tables = [TabularScorer(rng), TabularScorer(rng)]
    for line in path.read_text().splitlines():
        index, *key, value = line.split()
        tables[int(index)].q[tuple(map(int, key))] = float(value)
    for table in tables:
        table.greedy = True
    return tables


class Voter:
    def __init__(self, policy, kind, table, scores):
        self.policy, self.kind, self.table, self.scores = policy, kind, table, scores

    def start(self, seat, role):
        if hasattr(self.policy, "start"):
            self.policy.start(seat, role)

    def vote(self, obs, candidates):
        if self.kind == "masked":
            obs = replace(obs, past_votes=[[] for _ in obs.past_votes])
        if obs.day == 2:
            self.scores.append({c: self.score(obs, c) for c in candidates})
        return self.policy.vote(obs, candidates)

    def score(self, obs, c):
        if self.kind == "random":
            return 0
        if self.kind == "record":
            return record_score(obs, c)
        f = candidate_features(obs, c)
        if self.kind == "basic":
            return suspicion_score(f)
        return self.table.value((obs.day,) + f)


def rank_score(scores, roles):
    wolves = [s for p, s in scores.items() if roles[p] == WOLF]
    others = [s for p, s in scores.items() if roles[p] == VILLAGER]
    return sum(1 if a > b else 0.5 if a == b else 0 for a in wolves for b in others) / (
        len(wolves) * len(others))


def run(job):
    ballot, village, wolf, seed = job
    rng = np.random.default_rng(seed + 1000)
    game = WerewolfGame(ballot=ballot, rng=np.random.default_rng(seed + 2000))
    vs, ws = load_tables(ballot, seed, rng)
    scores = []
    seats = []
    for _ in range(8):
        v = {"basic": HeuristicVillager(rng), "record": RecordVillager(rng),
             "random": RandomPolicy(rng), "learned": LearningPolicy(vs),
             "masked": LearningPolicy(vs)}[village]
        w = {"random": RandomPolicy(rng), "coordinated": HeuristicWolf(),
             "mimic": HeuristicVillager(rng), "learned": LearningPolicy(ws)}[wolf]
        seats.append(Seat(Voter(v, village, vs, scores), w))
    wins = hits = chance = total = pairs = matches = ranks = 0
    games = 1000
    for _ in range(games):
        scores.clear()
        r = game.play(seats)
        wins += r.winner == VILLAGER
        if len(r.days) < 2:
            continue
        votes = r.days[1]
        targets = [t for _, t, role, _ in votes if role == VILLAGER]
        total += len(targets)
        hits += sum(r.roles[t] == WOLF for t in targets)
        chance += len(targets) * (len(votes) - len(targets)) / (len(votes) - 1)
        for i, t in enumerate(targets):
            pairs += i
            matches += targets[:i].count(t)
        ranks += sum(rank_score(s, r.roles) for s in scores)
    return dict(ballot=ballot, village=village, wolf=wolf, seed=seed, win=wins / games,
                hit=hits / total, chance=chance / total, agree=matches / pairs, auc=ranks / total)


def size_check():
    with (OUT / "size.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["players", "seer", "wins", "games"])
        for n, seer in product((8, 12, 16, 20), (False, True)):
            rng = np.random.default_rng(3000 + n)
            game = WerewolfGame(n, n // 4, "simultaneous", rng, seer=seer)
            seats = [Seat(Investigator(rng), HeuristicWolf()) for _ in range(n)]
            wins = sum(game.play(seats).winner == VILLAGER for _ in range(2000))
            writer.writerow([n, int(seer), wins, 2000])


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    jobs = product(BALLOTS, ("random", "basic", "record", "learned", "masked"),
                   ("random", "coordinated", "mimic", "learned"), range(10))
    with ProcessPoolExecutor(workers) as pool, (OUT / "matchups.csv").open("w", newline="") as f:
        for i, row in enumerate(pool.map(run, jobs)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    size_check()
