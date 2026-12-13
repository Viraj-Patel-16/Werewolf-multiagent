import numpy as np
import pytest

from scripts.matchups import Voter, rank_score
from werewolf.agents import Seat, HeuristicVillager, HeuristicWolf
from werewolf.env import BALLOTS, VILLAGER, WOLF, Observation, WerewolfGame
from werewolf.learners import TabularScorer
from werewolf.strategies import (Speaker, Investigator, NightPolicy, record_score,
                                 night_features)


def history():
    return Observation(0, WOLF, (1,), 2, (0, 1, 2, 3, 4), {5: VILLAGER},
                       [[(0, 5), (1, 5), (2, 0), (3, 4), (4, 5), (5, 4)]],
                       [{5: 3, 0: 1, 4: 2}], [], "simultaneous", ((3, 1, 1),))


def test_record_evidence():
    obs = history()
    assert record_score(obs, 2) == 1
    assert record_score(obs, 3) == 0
    obs.past_votes.append([(3, 1), (5, 1)])
    obs.past_tallies.append({1: 2})
    assert record_score(obs, 3) == 1


def test_night_rules_use_public_information():
    obs = history()
    table = TabularScorer(np.random.default_rng(0))
    for name, target in [("retaliate", 2), ("frame", 3), ("accuser", 3)]:
        assert NightPolicy(name, table).choose(obs, [2, 3, 4]) == target
    obs.past_votes = [[]]
    assert night_features(obs, 2) == (0, 0, 0, 0)


@pytest.mark.parametrize("ballot", BALLOTS)
def test_learning_and_freezing(ballot):
    rng = np.random.default_rng(4)
    v, w, n = [TabularScorer(rng) for _ in range(3)]
    seats = [Seat(Speaker(v), Speaker(w)) for _ in range(8)]
    game = WerewolfGame(ballot=ballot, rng=rng, discussion=True, night=NightPolicy("learned", n))
    for _ in range(50):
        r = game.play(seats)
        assert all(r.roles[p] == VILLAGER for p in r.night_victims)
        for statements, votes in zip(r.messages, r.days):
            assert {p for p, _, _ in statements} == {p for p, *_ in votes}
            assert all(target != speaker for speaker, _, target in statements)
    for table in (v, w):
        assert {k[0] for k in table.q} == {"say", "vote"}
    assert n.q
    if ballot == "secret":
        assert all(k[1] == k[3] == k[4] == 0 for k in n.q)
    before = [t.q.copy() for t in (v, w, n)]
    for t in (v, w, n):
        t.greedy = True
    game.play(seats)
    assert [t.q for t in (v, w, n)] == before


def test_private_inspection_and_simultaneous_statements():
    class Spy(Investigator):
        def speak(self, obs, candidates):
            assert not obs.messages and not obs.today
            return (0, None)

        def vote(self, obs, candidates):
            assert len(obs.messages) == len(obs.alive)
            if obs.inspection:
                seen.add(obs.me)
            return super().vote(obs, candidates)

    rng = np.random.default_rng(11)
    for _ in range(100):
        seen = set()
        r = WerewolfGame(rng=rng, discussion=True, seer=True).play([Spy(rng) for _ in range(8)])
        assert len(seen) == bool(r.inspections)
        assert all(r.roles[p] == VILLAGER for p in seen)
        assert all(r.roles[p] == role and p not in seen for p, role in r.inspections)


def test_mask_preserves_aggregate_counts():
    class Spy:
        def vote(self, obs, candidates):
            assert obs.past_votes == [[]]
            assert obs.past_tallies == [{5: 3, 0: 1, 4: 2}]
            return candidates[0]

    obs = history()
    voter = Voter(Spy(), "masked", TabularScorer(np.random.default_rng()), [])
    voter.vote(obs, [2, 3, 4])
    assert obs.past_votes[0]


def test_rank_ties_and_order():
    roles = [WOLF, VILLAGER, VILLAGER]
    assert rank_score({0: 2, 1: 1, 2: 2}, roles) == 0.75
    assert rank_score({0: 0, 1: 1, 2: 2}, roles) == 0


@pytest.mark.parametrize("size", [8, 12, 16, 20])
def test_size_and_repeatability(size):
    def play():
        rng = np.random.default_rng(9)
        seats = [Seat(HeuristicVillager(rng), HeuristicWolf()) for _ in range(size)]
        return WerewolfGame(size, size // 4, "simultaneous", rng).play(seats)

    a, b = play(), play()
    assert a.days == b.days and a.night_victims == b.night_victims
    assert sum(a.roles == WOLF) == size // 4
    assert len(a.days) <= size // 2
