"""Checks for the tabular learners. Run with: python -m pytest -q"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from werewolf.env import WerewolfGame, Observation, VILLAGER
from werewolf.agents import Seat
from werewolf.learners import TabularScorer, LearningPolicy


def obs_day1(me=0):
    alive = tuple(range(8))
    return Observation(me=me, role=VILLAGER, partners=(), day=1, alive=alive, revealed={},
                       past_votes=[], past_tallies=[], today=[], ballot="sequential")


def test_update_moves_values_toward_the_reward():
    s = TabularScorer(np.random.default_rng(0), alpha=0.5)
    key = (1, 0, 0, 0, 0, 0, 0)
    s.update([key], 1.0)
    assert s.value(key) == 0.5
    s.update([key], -1.0)
    assert s.value(key) == -0.25


def test_greedy_choice_picks_the_best_scoring_candidate():
    s = TabularScorer(np.random.default_rng(0))
    s.greedy = True
    obs = obs_day1()
    obs.today.extend([(3, 5)])                 # candidate 5 now has one vote today
    s.q[(1, 0, 0, 0, 1, 1, 0)] = 0.9            # features of a leading candidate with 1 vote
    c, key = s.choose(obs, [1, 2, 5])
    assert c == 5 and key == (1, 0, 0, 0, 1, 1, 0)


def test_greedy_mode_does_not_learn():
    s = TabularScorer(np.random.default_rng(0))
    s.greedy = True
    s.update([(1, 0, 0, 0, 0, 0, 0)], 1.0)
    assert s.q == {}


def test_shared_learners_play_and_learn():
    rng = np.random.default_rng(1)
    vs, ws = TabularScorer(rng), TabularScorer(rng)
    seats = [Seat(LearningPolicy(vs), LearningPolicy(ws)) for _ in range(8)]
    game = WerewolfGame(ballot="sequential", rng=rng)
    for _ in range(200):
        game.play(seats)
    assert vs.q and ws.q
    assert all(-1.0 <= v <= 1.0 for v in list(vs.q.values()) + list(ws.q.values()))
