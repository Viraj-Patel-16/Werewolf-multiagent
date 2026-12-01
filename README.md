# Learning to Catch the Wolf

COMP 4116 Multiagent Systems final project (Alexandru Adam, Viraj Patel, Dylan Loree).

We study a voting-only version of Werewolf. Can villagers identify the werewolves from votes
alone, and can the werewolves hide? We use two games: a toy game small enough to solve
exactly, and an 8-player game for learning agents.

## Status

- [x] Toy game as an OpenSpiel game
- [x] CFR+ solver with a NashConv check
- [x] Analysis of the solved strategies
- [x] 8-player game with secret, simultaneous and sequential ballots
- [x] Random and heuristic baselines, with evaluation and charts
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

## 8-player game

`werewolf/env.py`: 8 players, 2 werewolves who know each other, up to 3 rounds.

- **Night:** one living villager, chosen at random, is eliminated and revealed.
- **Day:** every living player votes for another living player. The player with the most
  votes is eliminated (ties broken at random), and their role is revealed.
- **Winner:** villagers when both werewolves are gone; werewolves when they equal or
  outnumber the villagers. With 8 players this always happens within 3 rounds.

The ballot decides what players can see:

| Ballot | What everyone sees |
| --- | --- |
| `secret` | Only each day's vote totals and the eliminated player's role |
| `simultaneous` | Everyone votes at once, then who voted for whom is revealed |
| `sequential` | Players vote one at a time in a random order, and each vote is public immediately |

A policy needs `vote(obs, candidates) -> target` and may define `start(seat, role)` and
`end(reward)`. Pass a list of 8 policies to `WerewolfGame(ballot=...).play(...)`.
`werewolf/agents.py` has the baselines. `Seat(villager_policy, wolf_policy)` plays whichever
role it is dealt. `RandomPolicy` votes uniformly at random. `HeuristicVillager` votes for the
player with the worst record (votes against revealed villagers minus votes for revealed
werewolves). `HeuristicWolf` has both werewolves vote together for the villager who looks
most suspicious.

`candidate_features(obs, c)` summarises what a player can see about candidate `c`, each
value capped at 2: `voted_out_villagers`, `voted_for_wolves`, `past_votes_received`,
`votes_today`, `leading_today`, `is_partner`. Under the secret ballot the per-voter
features are always 0.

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
| Baseline win rates on every ballot | `python scripts/eval_baselines.py 20000` | about 1 min |
| Charts | `python scripts/plots.py` | seconds |

`solve_toy.py` runs CFR+ and records NashConv (the total amount players could gain by
deviating; 0 means an exact equilibrium) every 10 iterations. `analyze_toy.py` reports the
villagers' win rate under the solved strategies, compared with random voting, and how
differently the werewolf and a villager vote at the same history on day 1.
