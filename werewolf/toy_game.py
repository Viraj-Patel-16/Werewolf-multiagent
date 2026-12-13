"""Toy Werewolf game for CFR+ and exact policy evaluation, written as an OpenSpiel Python game.

Rules
-----
Parameters: players (default 5), days (default 1).
* Nature picks one werewolf uniformly at random.
* Each day, living players vote sequentially and publicly in seat order.
  Each votes for one *other* living player and sees every earlier vote (today and before).
* Plurality elimination; ties broken uniformly at random (a chance node).
  An eliminated villager is revealed (an eliminated werewolf ends the game).
* Villagers win (+1 each, werewolf -1) if the werewolf is eliminated on any day.
  The werewolf wins if it survives every day or equals the number of villagers.

players=5, days=1 has 2 * (1 + 4 + 16 + 64 + 256) = 682 information sets.
"""
import numpy as np
import pyspiel

NUM_PLAYERS = 5

_GAME_TYPE = pyspiel.GameType(
    short_name="python_toy_werewolf",
    long_name="Toy Werewolf (1 wolf, sequential public vote)",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
    information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
    utility=pyspiel.GameType.Utility.GENERAL_SUM,
    reward_model=pyspiel.GameType.RewardModel.TERMINAL,
    max_num_players=10,
    min_num_players=3,
    provides_information_state_string=True,
    provides_information_state_tensor=False,
    provides_observation_string=False,
    provides_observation_tensor=False,
    parameter_specification={"players": 5, "days": 1},
)

class ToyWerewolfGame(pyspiel.Game):
    def __init__(self, params=None):
        params = params or {}
        self.n = int(params.get("players", NUM_PLAYERS))
        self.days = int(params.get("days", 1))
        info = pyspiel.GameInfo(num_distinct_actions=self.n, max_chance_outcomes=self.n,
                                num_players=self.n, min_utility=-1.0, max_utility=1.0,
                                utility_sum=None, max_game_length=self.days * (self.n + 1) + 1)
        super().__init__(_GAME_TYPE, info, params)

    def new_initial_state(self):
        return ToyWerewolfState(self)


class ToyWerewolfState(pyspiel.State):
    def __init__(self, game):
        super().__init__(game)
        self.n, self.days = game.n, game.days
        self.wolf = None
        self.alive = list(range(self.n))
        self.history = []       # finished days: (tuple of (voter, target), eliminated)
        self.votes = []         # today's (voter, target)
        self.done = False

    def current_player(self):
        if self.done:
            return pyspiel.PlayerId.TERMINAL
        if self.wolf is None or len(self.votes) == len(self.alive):
            return pyspiel.PlayerId.CHANCE
        return self.alive[len(self.votes)]

    def tied_leaders(self):
        counts = np.bincount([t for _, t in self.votes], minlength=self.n)
        top = counts.max()
        return [p for p in range(self.n) if counts[p] == top]

    def chance_outcomes(self):
        if self.wolf is None:
            return [(p, 1.0 / self.n) for p in range(self.n)]
        leaders = self.tied_leaders()
        return [(p, 1.0 / len(leaders)) for p in leaders]

    def _legal_actions(self, player):
        return [p for p in self.alive if p != player]

    def _apply_action(self, action):
        if self.wolf is None:
            self.wolf = action
        elif len(self.votes) < len(self.alive):
            self.votes.append((self.current_player(), action))
        else:
            self.history.append((tuple(self.votes), action))
            self.votes = []
            self.alive.remove(action)
            villagers = len(self.alive) - (self.wolf in self.alive)
            if (action == self.wolf or len(self.history) == self.days
                    or (self.wolf in self.alive and villagers <= 1)):
                self.done = True

    def is_terminal(self):
        return self.done

    def villagers_won(self):
        return self.wolf not in self.alive

    def returns(self):
        if not self.done:
            return [0.0] * self.n
        v = 1.0 if self.villagers_won() else -1.0
        return [-v if p == self.wolf else v for p in range(self.n)]

    def information_state_string(self, player=None):
        if player is None:
            player = self.current_player()
        role = "W" if player == self.wolf else "V"
        past = ";".join(",".join(f"{a}>{b}" for a, b in d) + f"|out{e}" for d, e in self.history)
        today = ",".join(f"{a}>{b}" for a, b in self.votes)
        return f"seat{player}|{role}|{past}||{today}"

    def _action_to_string(self, player, action):
        return f"vote{action}" if player >= 0 else f"chance{action}"

    def __str__(self):
        return f"wolf={self.wolf} history={self.history} today={self.votes}"


pyspiel.register_game(_GAME_TYPE, ToyWerewolfGame)


def load(players=5, days=1):
    return pyspiel.load_game("python_toy_werewolf", {"players": players, "days": days})
