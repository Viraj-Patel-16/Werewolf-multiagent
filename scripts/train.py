"""Self-play training of tabular villagers and werewolves on the 8-player game.

Usage:
  python scripts/train.py --ballot sequential --mode shared --seed 0 --games 100000
  python scripts/train.py --ballot secret --mode independent --opponent heuristic

--mode      shared (one table per role) | independent (one table per seat and role)
--opponent  selfplay (werewolves learn too) | heuristic (fixed HeuristicWolf)
Saves learning curves and the final tables in results/curves/.
"""
import argparse, csv, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from werewolf.env import WerewolfGame, VILLAGER, WOLF
from werewolf.agents import Seat, HeuristicWolf
from werewolf.learners import TabularScorer, LearningPolicy



def build(args, rng):
    if args.mode == "shared":
        vs, ws = TabularScorer(rng), TabularScorer(rng)
        scorers = [vs, ws]
        seats = [Seat(LearningPolicy(vs), LearningPolicy(ws) if args.opponent == "selfplay"
                      else HeuristicWolf()) for _ in range(8)]
    else:
        scorers, seats = [], []
        for _ in range(8):
            v, w = TabularScorer(rng), TabularScorer(rng)
            scorers += [v, w]
            seats.append(Seat(LearningPolicy(v), LearningPolicy(w) if args.opponent == "selfplay"
                              else HeuristicWolf()))
    return scorers, seats


def evaluate(game, seats, scorers, n):
    for s in scorers:
        s.greedy = True
    wins, hit, tot, bus, wolf_votes = 0, {1: 0, 2: 0, 3: 0}, {1: 0, 2: 0, 3: 0}, 0, 0
    X, y = [], []
    for _ in range(n):
        rec = game.play(seats)
        wins += rec.winner == VILLAGER
        known = set(rec.night_victims) | set(rec.eliminated_by_vote)
        per = {}
        for d, votes in enumerate(rec.days, start=1):
            for voter, target, vr, tr in votes:
                if vr == VILLAGER:
                    tot[d] += 1; hit[d] += tr == WOLF
                else:
                    wolf_votes += 1; bus += tr == WOLF
                f = per.setdefault(voter, [0, 0, 0])
                f[2] += 1
                if target in known:
                    f[0 if tr == VILLAGER else 1] += 1
        for p, f in per.items():
            X.append(f); y.append(int(rec.roles[p] == WOLF))
    for s in scorers:
        s.greedy = False
    auc = float("nan")
    if game.ballot != "secret" and len(set(y)) == 2:
        X, y, h = np.array(X), np.array(y), len(y) // 2
        clf = LogisticRegression().fit(X[:h], y[:h])
        auc = roc_auc_score(y[h:], clf.predict_proba(X[h:])[:, 1])
    return dict(villager_win=wins / n, day1_hit=hit[1] / max(tot[1], 1),
                day2_hit=hit[2] / max(tot[2], 1), day3_hit=hit[3] / max(tot[3], 1),
                bussing=bus / max(wolf_votes, 1), postgame_auc=auc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ballot", choices=("secret", "simultaneous", "sequential"), default="sequential")
    ap.add_argument("--mode", choices=("shared", "independent"), default="shared")
    ap.add_argument("--opponent", choices=("selfplay", "heuristic"), default="selfplay")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--games", type=int, default=100000)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--eval_games", type=int, default=2000)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    game = WerewolfGame(ballot=args.ballot, rng=rng)
    scorers, seats = build(args, rng)
    out_dir = os.path.join(ROOT, "results", "curves")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{args.ballot}_{args.mode}_{args.opponent}_s{args.seed}.csv")
    rows = []
    for g in range(args.games + 1):
        if g % args.eval_every == 0 or g == args.games:
            r = dict(games=g, **evaluate(game, seats, scorers, args.eval_games))
            rows.append(r)
            print(path.split("/")[-1], r, flush=True)
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(r.keys())); w.writeheader(); w.writerows(rows)
        if g < args.games:
            game.play(seats)

    with open(path.replace(".csv", "_tables.txt"), "w") as f:
        for i, scorer in enumerate(scorers):
            for key, value in sorted(scorer.q.items()):
                print(i, *key, value, file=f)


if __name__ == "__main__":
    main()
