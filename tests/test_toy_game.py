"""Sanity checks for the toy game. Run with: python -m pytest -q"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("pyspiel")
from open_spiel.python import policy as P
from open_spiel.python.algorithms import expected_game_score
from werewolf import toy_game


@pytest.mark.parametrize("players, days, infosets", [(5, 1, 682), (4, 2, 1760)])
def test_number_of_information_sets(players, days, infosets):
    game = toy_game.load(players, days)
    assert len(P.TabularPolicy(game).state_lookup) == infosets


@pytest.mark.parametrize("players, days, villager_win", [(5, 1, 1 / 5), (4, 2, 1 / 2)])
def test_random_voting_value(players, days, villager_win):
    game = toy_game.load(players, days)
    uniform = P.UniformRandomPolicy(game)
    values = expected_game_score.policy_value(game.new_initial_state(), [uniform] * players)
    # Each seat is the werewolf with probability 1/players.
    p = villager_win
    expected = (players - 1) / players * (2 * p - 1) + (1 / players) * (1 - 2 * p)
    assert np.allclose(values, expected)


def test_players_never_vote_for_themselves_and_payoffs_are_plus_minus_one():
    game = toy_game.load(4, 2)
    rng = np.random.default_rng(0)
    for _ in range(300):
        state = game.new_initial_state()
        while not state.is_terminal():
            if state.is_chance_node():
                outcomes, probs = zip(*state.chance_outcomes())
                state.apply_action(int(rng.choice(outcomes, p=probs)))
            else:
                me = state.current_player()
                legal = state.legal_actions()
                assert me not in legal and set(legal) <= set(state.alive)
                state.apply_action(int(rng.choice(legal)))
        r = state.returns()
        assert set(r) == {1.0, -1.0}
        assert (r[state.wolf] == 1.0) != state.villagers_won()


def test_information_state_hides_the_werewolf_from_villagers():
    game = toy_game.load(5, 1)
    seen = {}
    for wolf in range(5):
        state = game.new_initial_state()
        state.apply_action(wolf)
        if wolf != 0:
            seen[wolf] = state.information_state_string(0)
    # Seat 0 is a villager in every case and sees exactly the same thing.
    assert len(set(seen.values())) == 1
