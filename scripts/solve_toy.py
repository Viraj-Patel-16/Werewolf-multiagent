"""Solve the toy Werewolf game with CFR+ and certify the result with NashConv.

Usage: python scripts/solve_toy.py [iterations] [players] [days]

Outputs (in results/):
  toy_nashconv_p<players>_d<days>.csv   iteration, nash_conv
  toy_policy_p<players>_d<days>.pkl     average policy {info_state: {action: prob}}
"""
import csv, os, pickle, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from werewolf import toy_game
from open_spiel.python.algorithms import cfr, exploitability

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
PLAYERS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
DAYS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
TAG = f"p{PLAYERS}_d{DAYS}"
EVERY = 10
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)


def main():
    game = toy_game.load(PLAYERS, DAYS)
    solver = cfr.CFRPlusSolver(game)
    rows, t0 = [], time.time()
    for it in range(1, ITERS + 1):
        solver.evaluate_and_update_policy()
        if it in (1, ITERS) or it % EVERY == 0:
            nc = exploitability.nash_conv(game, solver.average_policy())
            rows.append((it, nc))
            print(f"iter {it:4d}  NashConv {nc:.5f}  ({time.time() - t0:.0f}s)", flush=True)
            with open(os.path.join(OUT, f"toy_nashconv_{TAG}.csv"), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["iteration", "nash_conv"]); w.writerows(rows)

    avg = solver.average_policy()
    table = {}
    for key, idx in avg.state_lookup.items():
        legal = avg.legal_actions_mask[idx]
        probs = avg.action_probability_array[idx]
        table[key] = {a: float(probs[a]) for a in range(len(legal)) if legal[a]}
    with open(os.path.join(OUT, f"toy_policy_{TAG}.pkl"), "wb") as f:
        pickle.dump(table, f)
    print("saved policy with", len(table), "information sets")


if __name__ == "__main__":
    main()
