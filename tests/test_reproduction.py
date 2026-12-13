import numpy as np

from scripts import matchups
from werewolf.env import Observation, VILLAGER
from werewolf.learners import TabularScorer
from werewolf.strategies import Speaker


def test_frozen_tables_preserve_roles_and_signs(tmp_path, monkeypatch):
    monkeypatch.setattr(matchups, "OUT", tmp_path)
    (tmp_path / "curves").mkdir()
    path = tmp_path / "curves" / "secret_shared_selfplay_s1_tables.txt"
    path.write_text("0 1 0 0 0 0 0 0 -0.75\n1 1 0 0 0 0 0 0 0.2\n")
    v, w = matchups.load_tables("secret", 1, np.random.default_rng(0))
    key = (1, 0, 0, 0, 0, 0, 0)
    assert v.greedy and w.greedy
    assert v.value(key) == -0.75 and w.value(key) == 0.2


def test_a_speaker_can_respond_to_others_but_not_its_own_message():
    table = TabularScorer(np.random.default_rng(1))
    table.greedy = True
    table.q[("vote", 1, 1, 0, 0, 0, 0, 0, 0)] = 1.0
    table.q[("vote", 1, 0, 0, 0, 0, 0, 0, 0)] = 0.5
    p = Speaker(table)
    obs = Observation(0, VILLAGER, (), 1, (0, 1, 2), {}, [], [], [], "simultaneous",
                      ((0, 1, 2), (2, 1, 1), (1, 0, None)))
    assert p.vote(obs, [1, 2]) == 1
    obs.messages = ((0, 1, 2), (2, -1, 1), (1, 0, None))
    assert p.vote(obs, [1, 2]) == 2
    assert p.used[-1][2] == 0


def test_no_role_leak_in_fixed_vote_scores():
    table = TabularScorer(np.random.default_rng(1))
    obs = Observation(0, VILLAGER, (), 2, (0, 1, 2), {3: 0}, [[(1, 3), (2, 1)]],
                      [{3: 1, 1: 1}], [], "simultaneous")
    scores = matchups.Voter(None, "basic", table, [])
    assert scores.score(obs, 1) == 1
    assert scores.score(obs, 2) == 0
    obs.revealed[1] = 1
    assert scores.score(obs, 2) == -1
