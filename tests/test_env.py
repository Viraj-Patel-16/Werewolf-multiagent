"""Sanity checks for the 8-player game. Run with: python -m pytest -q"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from werewolf.env import WerewolfGame, BALLOTS, VILLAGER, WOLF, candidate_features


class Spy:
    """Votes at random and records every observation it is shown."""
    def __init__(self, rng):
        self.rng, self.seen = rng, []

    def vote(self, obs, candidates):
        self.seen.append(obs)
        assert obs.me not in candidates and set(candidates) <= set(obs.alive)
        return int(self.rng.choice(candidates))


def play_many(ballot, games, seed):
    rng = np.random.default_rng(seed)
    spy = Spy(rng)
    game = WerewolfGame(ballot=ballot, rng=rng)
    records = [game.play([spy] * 8) for _ in range(games)]
    return spy, records


@pytest.mark.parametrize("ballot", BALLOTS)
def test_games_end_within_three_days_with_a_winner(ballot):
    _, records = play_many(ballot, 500, seed=0)
    for rec in records:
        assert rec.winner in (VILLAGER, WOLF)
        assert 1 <= len(rec.days) <= 3
        assert sum(rec.roles == WOLF) == 2
        assert all(rec.roles[v] == VILLAGER for v in rec.night_victims)


def test_werewolves_know_each_other_and_villagers_know_nobody():
    spy, _ = play_many("simultaneous", 100, seed=1)
    for obs in spy.seen:
        if obs.role == VILLAGER:
            assert obs.partners == ()
        else:
            assert all(p in obs.alive for p in obs.partners)


def test_secret_ballot_hides_who_voted_for_whom():
    spy, _ = play_many("secret", 200, seed=2)
    for obs in spy.seen:
        assert all(day == [] for day in obs.past_votes)
        assert obs.today == []
        assert len(obs.past_tallies) == obs.day - 1      # totals are still public


def test_simultaneous_ballot_reveals_votes_only_after_the_day():
    spy, _ = play_many("simultaneous", 200, seed=3)
    for obs in spy.seen:
        assert obs.today == []
        assert len(obs.past_votes) == obs.day - 1


def test_sequential_ballot_shows_todays_earlier_votes():
    spy, _ = play_many("sequential", 1, seed=4)
    day1 = [o for o in spy.seen if o.day == 1]
    assert [len(o.today) for o in day1] == list(range(len(day1)))


def test_features_are_capped():
    spy, _ = play_many("sequential", 200, seed=5)
    for obs in spy.seen:
        for c in obs.alive:
            assert all(0 <= x <= 2 for x in candidate_features(obs, c))
