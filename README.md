# Learning to Catch the Wolf

COMP 4116 Multiagent Systems final project (Alexandru Adam, Viraj Patel, Dylan Loree).

We study a voting-only version of Werewolf. Can villagers identify the werewolves from votes
alone, and can the werewolves hide? We use two games: a toy game small enough to solve
exactly, and an 8-player game for learning agents.

## Status

- [x] Toy game as an OpenSpiel game
- [x] CFR+ solver with a NashConv check
- [x] Analysis of the solved strategies
- [ ] 8-player game with secret, simultaneous and sequential ballots
- [ ] Random and heuristic baselines
- [ ] Learning agents

## Toy game

`werewolf/toy_game.py`, loaded with `toy_game.load(players, days)`.

- Nature picks one werewolf at random. Villagers know only their own role.
- Each day, living players vote publicly in seat order. Each player sees every earlier vote.
- The player with the most votes is eliminated, with ties broken at random. A day without the
  werewolf's elimination reveals that the eliminated player was a villager.
- Villagers win if the werewolf is eliminated on any day; otherwise the werewolf wins.
  Every winner gets +1 and every loser gets -1.

| Version | Information sets | Villager win rate if everyone votes at random |
| --- | --- | --- |
| 5 players, 1 day | 682 | 1/5 |
| 4 players, 2 days | 1,760 | 1/2 |

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

OpenSpiel supports Linux and macOS. On Windows, use WSL.

## Reproduce the results

Run from the repo root. Outputs go to `results/`, which git ignores.

| Step | Command | Time on a laptop |
| --- | --- | --- |
| Solve the 5-player, 1-day game | `python scripts/solve_toy.py 300 5 1` | about 6 min |
| Solve the 4-player, 2-day game | `python scripts/solve_toy.py 150 4 2` | about 15 min |
| Summarise a solved game | `python scripts/analyze_toy.py 5 1` | seconds |

`solve_toy.py` runs CFR+ and records NashConv (the total amount players could gain by
deviating; 0 means an exact equilibrium) every 10 iterations. `analyze_toy.py` reports the
villagers' win rate under the solved strategies, compared with random voting, and how
differently the werewolf and a villager vote at the same history on day 1.
