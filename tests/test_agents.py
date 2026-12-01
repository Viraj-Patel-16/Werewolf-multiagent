"""Checks for the baseline agents. Run with: python -m pytest -q"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from werewolf.env import WerewolfGame, BALLOTS, VILLAGER, WOLF
from werewolf.agents import Seat, RandomPolicy, HeuristicVillager, HeuristicWolf


@pytest.mark.parametrize("ballot", BALLOTS)
def test_heuristic_wolves_vote_together_for_a_villager(ballot):
    rng = np.random.default_rng(0)
    game = WerewolfGame(ballot=ballot, rng=rng)
    seats = [Seat(HeuristicVillager(rng), HeuristicWolf()) for _ in range(8)]
    for _ in range(300):
        rec = game.play(seats)
        for votes in rec.days:
            wolf_votes = [(t, tr) for v, t, vr, tr in votes if vr == WOLF]
            assert len({t for t, _ in wolf_votes}) == 1
            assert all(tr == VILLAGER for _, tr in wolf_votes)


def test_seat_uses_the_policy_for_its_role():
    class Tag:
        def __init__(self, name):
            self.name, self.calls = name, 0

        def vote(self, obs, candidates):
            self.calls += 1
            assert (obs.role == WOLF) == (self.name == "wolf")
            return candidates[0]

    rng = np.random.default_rng(1)
    v, w = Tag("villager"), Tag("wolf")
    WerewolfGame(rng=rng).play([Seat(v, w) for _ in range(8)])
    assert v.calls > 0 and w.calls > 0


def test_heuristic_villagers_beat_random_only_when_votes_are_public():
    rng = np.random.default_rng(2)
    rates = {}
    for ballot in ("secret", "sequential"):
        game = WerewolfGame(ballot=ballot, rng=rng)
        seats = [Seat(HeuristicVillager(rng), HeuristicWolf()) for _ in range(8)]
        rates[ballot] = np.mean([game.play(seats).winner == VILLAGER for _ in range(3000)])
    assert rates["sequential"] > rates["secret"] + 0.1
