"""Compare tabular self-play with the one-day OpenSpiel benchmark."""
import csv
import sys
from pathlib import Path

import numpy as np
from open_spiel.python import policy
from open_spiel.python.algorithms import exploitability, expected_game_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from werewolf import toy_game


def train(game, seed, games):
    rng = np.random.default_rng(seed)
    pi = policy.TabularPolicy(game)
    q = np.zeros_like(pi.action_probability_array)
    legal = [np.flatnonzero(row) for row in pi.legal_actions_mask]
    for _ in range(games):
        state = game.new_initial_state()
        state.apply_action(int(rng.integers(5)))
        actions = []
        for seat in range(5):
            i = pi.state_lookup[state.information_state_string(seat)]
            choices = legal[i]
            if rng.random() >= 0.1:
                values = q[i, choices]
                choices = choices[values == values.max()]
            a = int(rng.choice(choices))
            actions.append((i, a))
            state.apply_action(a)
        state.apply_action(int(rng.choice(state.tied_leaders())))
        for (i, a), reward in zip(actions, state.returns()):
            q[i, a] += 0.05 * (reward - q[i, a])
    for i, choices in enumerate(legal):
        values = q[i, choices]
        best = choices[values == values.max()]
        pi.action_probability_array[i] = 0
        pi.action_probability_array[i, best] = 1 / len(best)
    return pi


def main():
    game = toy_game.load(5, 1)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with (out / "toy_learning.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "villager_win", "nash_conv"])
        for seed in range(10):
            pi = train(game, seed, 20000)
            values = expected_game_score.policy_value(game.new_initial_state(), [pi] * 5)
            # Total payoff is +3 on a village win and -3 on a loss.
            writer.writerow([seed, (sum(values) + 3) / 6, exploitability.nash_conv(game, pi)])
            f.flush()


if __name__ == "__main__":
    main()
