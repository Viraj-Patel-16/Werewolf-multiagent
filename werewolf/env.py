"""Voting-only Werewolf: the 8-player main game with three ballot types.

Rules
-----
* N players (default 8), K werewolves (default 2). Roles assigned uniformly at random.
  Werewolves know each other; villagers know only their own role.
* Each round = night, then day.
  - Night: one living villager is eliminated and revealed (uniform by default).
  - Day: every living player votes for one other living player. Plurality elimination,
    ties broken uniformly at random. The eliminated player's role is revealed.
* Villagers win when all werewolves are gone. Werewolves win when they equal or
  outnumber villagers. With 8 players and 2 werewolves the game ends within 3 rounds.
* Payoff: +1 to every member of the winning team, -1 to every loser.

Ballots (what is public)
------------------------
* "secret":       only each day's vote totals are revealed.
* "simultaneous": all votes are cast at once, then who-voted-for-whom is revealed.
* "sequential":   players vote one at a time in a fresh random order each day,
                  and every vote is public as soon as it is cast.
"""
from dataclasses import dataclass, field
import numpy as np

VILLAGER, WOLF = 0, 1
BALLOTS = ("secret", "simultaneous", "sequential")


@dataclass
class Observation:
    """Everything one player may see when it is asked to vote."""
    me: int
    role: int
    partners: tuple            # other werewolves (empty for villagers)
    day: int                   # 1, 2 or 3
    alive: tuple
    revealed: dict             # player -> role, for every eliminated player
    past_votes: list           # per earlier day: list of (voter, target); empty lists if secret
    past_tallies: list         # per earlier day: dict target -> votes received
    today: list                # (voter, target) already cast today (sequential only)
    ballot: str
    messages: tuple = ()
    inspection: tuple = ()


@dataclass
class GameRecord:
    roles: np.ndarray
    ballot: str
    winner: int = -1
    days: list = field(default_factory=list)   # per day: list of (voter, target, voter_role, target_role)
    eliminated_by_vote: list = field(default_factory=list)
    night_victims: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    inspections: list = field(default_factory=list)


class WerewolfGame:
    def __init__(self, n_players=8, n_wolves=2, ballot="sequential", rng=None,
                 night=None, discussion=False, seer=False):
        if ballot not in BALLOTS or not 0 < 2 * n_wolves < n_players:
            raise ValueError("Invalid ballot or team sizes")
        self.n, self.k, self.ballot = n_players, n_wolves, ballot
        self.rng = rng if rng is not None else np.random.default_rng()
        self.night, self.discussion, self.seer = night, discussion, seer

    # ------------------------------------------------------------------
    def play(self, agents):
        """Play one game. `agents[i]` must have .vote(obs, candidates) -> target.
        Agents may also have .start(seat, role) and .end(reward). Returns a GameRecord."""
        rng, n = self.rng, self.n
        roles = np.zeros(n, dtype=int)
        roles[rng.choice(n, self.k, replace=False)] = WOLF
        rec = GameRecord(roles=roles, ballot=self.ballot)
        for i, a in enumerate(agents):
            if hasattr(a, "start"):
                a.start(i, int(roles[i]))

        alive = list(range(n))
        revealed = {}
        past_votes, past_tallies = [], []
        day = 0
        seer = int(rng.choice(np.flatnonzero(roles == VILLAGER))) if self.seer else None
        if self.night:
            self.night.start()

        def observe(player):
            partners = tuple(p for p in alive if roles[p] == WOLF and p != player)
            return Observation(
                me=player, role=int(roles[player]), day=day, alive=tuple(alive),
                partners=partners if roles[player] == WOLF else (),
                revealed=dict(revealed), past_votes=past_votes, past_tallies=past_tallies,
                today=list(today) if self.ballot == "sequential" else [],
                ballot=self.ballot, messages=messages,
                inspection=tuple(rec.inspections) if player == seer else ())

        while True:
            villagers = [p for p in alive if roles[p] == VILLAGER]
            today, messages = [], ()
            day += 1
            if self.night:
                wolf = next(p for p in alive if roles[p] == WOLF)
                view = observe(wolf)
                view.messages = rec.messages[-1] if rec.messages else ()
                victim = self.night.choose(view, villagers)
                if victim not in villagers:
                    raise ValueError("Invalid night choice")
            else:
                victim = int(rng.choice(villagers))
            alive.remove(victim)
            revealed[victim] = VILLAGER
            rec.night_victims.append(victim)
            if self._winner(alive, roles) is not None:
                break
            # ---- day vote ------------------------------------------------
            if seer in alive:
                unseen = [p for p in alive if p != seer and p not in dict(rec.inspections)]
                if unseen:
                    p = int(rng.choice(unseen))
                    rec.inspections.append((p, int(roles[p])))
            if self.discussion:
                statements = []
                for speaker in alive:
                    candidates = [p for p in alive if p != speaker]
                    sign, target = agents[speaker].speak(observe(speaker), candidates)
                    if (sign, target) != (0, None) and (sign not in (-1, 1) or target not in candidates):
                        raise ValueError("Invalid statement")
                    statements.append((speaker, sign, target))
                messages = tuple(statements)
                rec.messages.append(messages)
            order = list(rng.permutation(alive)) if self.ballot == "sequential" else list(alive)
            for voter in order:
                voter = int(voter)
                obs = observe(voter)
                candidates = [p for p in alive if p != voter]
                target = int(agents[voter].vote(obs, candidates))
                assert target in candidates
                today.append((voter, target))
            tally = {}
            for _, t in today:
                tally[t] = tally.get(t, 0) + 1
            top = max(tally.values())
            out = int(rng.choice([p for p, c in tally.items() if c == top]))
            alive.remove(out)
            revealed[out] = int(roles[out])
            rec.days.append([(v, t, int(roles[v]), int(roles[t])) for v, t in today])
            rec.eliminated_by_vote.append(out)
            past_votes = past_votes + [today if self.ballot != "secret" else []]
            past_tallies = past_tallies + [tally]
            if self._winner(alive, roles) is not None:
                break

        rec.winner = self._winner(alive, roles)
        if self.night:
            self.night.end(1.0 if rec.winner == WOLF else -1.0)
        for i, a in enumerate(agents):
            if hasattr(a, "end"):
                a.end(1.0 if roles[i] == rec.winner else -1.0)
        return rec

    @staticmethod
    def _winner(alive, roles):
        w = sum(1 for p in alive if roles[p] == WOLF)
        v = len(alive) - w
        if w == 0:
            return VILLAGER
        if w >= v:
            return WOLF
        return None


# ----------------------------------------------------------------------
# Candidate features shared by the heuristic and learning agents
# ----------------------------------------------------------------------
FEATURE_NAMES = ("voted_out_villagers", "voted_for_wolves", "past_votes_received",
                 "votes_today", "leading_today", "is_partner")


def candidate_features(obs, c):
    """Small, capped description of candidate `c` from `obs.me`'s point of view."""
    against_v = for_w = 0
    for day_votes in obs.past_votes:          # empty lists under the secret ballot
        for voter, target in day_votes:
            if voter != c or target not in obs.revealed:
                continue
            if obs.revealed[target] == VILLAGER:
                against_v += 1
            else:
                for_w += 1
    past_recv = sum(t.get(c, 0) for t in obs.past_tallies)
    today = [t for _, t in obs.today]
    votes_today = today.count(c)
    leading = int(votes_today > 0 and votes_today == max(today.count(x) for x in set(today)))
    return (min(against_v, 2), min(for_w, 2), min(past_recv, 2),
            min(votes_today, 2), leading, int(c in obs.partners))
