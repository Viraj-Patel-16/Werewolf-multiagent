"""Win rates and suspicion accuracy for baseline matchups under every ballot.

Usage: python scripts/eval_baselines.py [games_per_cell]
Writes results/baselines.csv
"""
import csv, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from werewolf.env import WerewolfGame, BALLOTS, VILLAGER, WOLF
from werewolf.agents import Seat, RandomPolicy, HeuristicVillager, HeuristicWolf

GAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
OUT = os.path.join(ROOT, "results")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def run(ballot, vil_kind, wolf_kind, games, seed):
    rng = np.random.default_rng(seed)
    game = WerewolfGame(ballot=ballot, rng=rng)
    vp = RandomPolicy(rng) if vil_kind == "random" else HeuristicVillager(rng)
    wp = RandomPolicy(rng) if wolf_kind == "random" else HeuristicWolf()
    seats = [Seat(vp, wp) for _ in range(8)]
    wins = 0
    hits = {1: [0, 0], 2: [0, 0], 3: [0, 0]}      # day -> [villager votes on wolves, villager votes]
    chance = {1: [], 2: [], 3: []}
    for _ in range(games):
        rec = game.play(seats)
        wins += rec.winner == VILLAGER
        for d, votes in enumerate(rec.days, start=1):
            alive_wolves = sum(1 for v in votes if v[2] == WOLF)
            for voter, target, vr, tr in votes:
                if vr == VILLAGER:
                    hits[d][0] += tr == WOLF
                    hits[d][1] += 1
                    chance[d].append(alive_wolves / (len(votes) - 1))
    lo, hi = wilson(wins, games)
    row = dict(ballot=ballot, villagers=vil_kind, wolves=wolf_kind, games=games,
               villager_win=wins / games, ci_low=lo, ci_high=hi)
    for d in (1, 2, 3):
        n = hits[d][1]
        row[f"day{d}_hit"] = hits[d][0] / n if n else float("nan")
        row[f"day{d}_chance"] = float(np.mean(chance[d])) if n else float("nan")
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for b in BALLOTS:
        for vk in ("random", "heuristic"):
            for wk in ("random", "heuristic"):
                r = run(b, vk, wk, GAMES, seed=100 * BALLOTS.index(b) + 10 * (vk == "heuristic") + (wk == "heuristic"))
                rows.append(r)
                print(f"{b:12s} V={vk:9s} W={wk:9s} villagers win {r['villager_win']:.3f} "
                      f"[{r['ci_low']:.3f},{r['ci_high']:.3f}]  day2 hit {r['day2_hit']:.3f} "
                      f"(chance {r['day2_chance']:.3f})", flush=True)
    with open(os.path.join(OUT, "baselines.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
