"""Describe the CFR+ solution of a toy game.

Usage: python scripts/analyze_toy.py [players] [days]

* Villager win probability under the solved strategies vs everyone voting at random.
* Day-1 mimicry per seat: reach-weighted total variation (TV) distance between the
  werewolf's vote and a villager's vote at the same public history (0 = indistinguishable).
Updates results/toy_summary.csv and writes results/toy_by_seat_<tag>.csv
"""
import csv, os, pickle, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from werewolf import toy_game

RES = os.path.join(ROOT, "results")


def walk(state, policy, reach, stats):
    if state.is_terminal():
        stats["vwin"] += reach * state.villagers_won()
        return
    if state.is_chance_node():
        for a, p in state.chance_outcomes():
            walk(state.child(a), policy, reach * p, stats)
        return
    seat = state.current_player()
    probs = policy(state, state.information_state_string(seat))
    if not state.history:                      # day 1 only
        role = "W" if seat == state.wolf else "V"
        stats["seat"].setdefault(seat, {"W": [], "V": []})[role].append(
            (reach, tuple(state.votes), probs))
    for a, p in probs.items():
        if p > 0:
            walk(state.child(a), policy, reach * p, stats)


def run(game, policy):
    stats = {"vwin": 0.0, "seat": {}}
    walk(game.new_initial_state(), policy, 1.0, stats)
    return stats


def mimicry_tv(seat_stats):
    vill = {}
    for r, h, p in seat_stats["V"]:
        acc = vill.setdefault(h, [0.0, {}])
        acc[0] += r
        for a, q in p.items():
            acc[1][a] = acc[1].get(a, 0) + r * q
    tot = num = 0.0
    for r, h, p in seat_stats["W"]:
        if h not in vill or vill[h][0] == 0:
            continue
        vr, vp = vill[h]
        vp = {a: q / vr for a, q in vp.items()}
        tot += r
        num += r * 0.5 * sum(abs(p.get(a, 0) - vp.get(a, 0)) for a in set(p) | set(vp))
    return num / tot if tot else float("nan")


def main():
    players = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    tag = f"p{players}_d{days}"
    game = toy_game.load(players, days)
    with open(os.path.join(RES, f"toy_policy_{tag}.pkl"), "rb") as f:
        table = pickle.load(f)
    solved = run(game, lambda s, k: table[k])
    rand = run(game, lambda s, k: {a: 1 / len(s.legal_actions()) for a in s.legal_actions()})
    with open(os.path.join(RES, f"toy_nashconv_{tag}.csv")) as f:
        last = list(csv.reader(f))[-1]
    print(f"{tag}: villagers win {solved['vwin']:.4f} solved vs {rand['vwin']:.4f} random; "
          f"NashConv {float(last[1]):.5f} after {last[0]} iterations")
    rows = []
    for seat in sorted(solved["seat"]):
        tv = mimicry_tv(solved["seat"][seat])
        rows.append(dict(seat=seat + 1, day1_mimicry_tv=tv))
        print(f"  seat {seat + 1}: day-1 werewolf-vs-villager TV distance {tv:.3f}")
    with open(os.path.join(RES, f"toy_by_seat_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seat", "day1_mimicry_tv"]); w.writeheader(); w.writerows(rows)
    path = os.path.join(RES, "toy_summary.csv")
    rows = {}
    if os.path.exists(path):
        with open(path) as f:
            rows = {row["game"]: list(row.values()) for row in csv.DictReader(f)}
    rows[tag] = [tag, players, days, last[0], last[1], solved["vwin"], rand["vwin"]]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "players", "days", "iterations", "nash_conv",
                    "villager_win_solved", "villager_win_random"])
        w.writerows(rows.values())


if __name__ == "__main__":
    main()
