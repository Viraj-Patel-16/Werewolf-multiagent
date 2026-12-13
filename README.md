# Learning to Catch the Wolf

COMP 4116 Multiagent Systems final project (Alexandru Adam, Viraj Patel, Dylan Loree).

We start with a voting-only version of Werewolf. Can villagers identify the werewolves from votes
alone, and can the werewolves hide? We use two games: a toy game small enough to check
every possible vote, and an 8-player game for learning agents. We then let players
talk before voting and let the werewolves choose whom to eliminate at night.

## Status

- [x] Toy game as an OpenSpiel game
- [x] CFR+ solver with a NashConv check
- [x] Analysis of the solved strategies
- [x] 8-player game with secret, simultaneous and sequential ballots
- [x] Random and heuristic baselines, with evaluation and charts
- [x] Tabular self-play learners (shared and independent)
- [x] Learners on the toy game, compared with the CFR+ solution
- [x] Self-play with 10 seeds per condition
- [x] Learned villagers against different werewolf strategies
- [x] Discussion and night choices
- [x] Games with 8, 12, 16 and 20 players, with and without a seer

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

- **Night:** one living villager, chosen at random by default, is eliminated and revealed.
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

`werewolf/learners.py` has the learners. A `TabularScorer` maps (day, candidate features) to
the estimated return of voting for that candidate. It votes epsilon-greedily (epsilon = 0.1),
and after each game moves every entry it used toward the final reward (+1 or -1) with step
size 0.05. With `--mode shared`, all villagers share one table and both werewolves share
another; with `--mode independent`, every seat has its own pair of tables.

`candidate_features(obs, c)` summarises what a player can see about candidate `c`, each
value capped at 2: `voted_out_villagers`, `voted_for_wolves`, `past_votes_received`,
`votes_today`, `leading_today`, `is_partner`. Under the secret ballot the per-voter
features are always 0.

## Additional strategies

What if the werewolves vote just like villagers? In `scripts/matchups.py` we give the
werewolves the same `HeuristicVillager` rule as the villagers. They can now vote against
their own partner. We also try hiding who voted for whom from the trained villagers.
They still see the vote totals.

`werewolf/strategies.py` has the other strategies. `RecordVillager` adds a point for
each time a player was the only one to vote for someone, and one more if they voted
with the same player on at least two days. In games with a seer, one villager privately
checks another player's role each night and votes for a known werewolf if possible.

## Communication

Before voting, each player can accuse someone, defend someone or stay silent. Everyone
chooses at once. We then reveal all the statements and let the players vote. A player
can accuse someone and still vote for somebody else.

At night, the werewolves can choose whom to eliminate. For example, we compare going
after someone who voted against a werewolf with going after someone who accused one.
We also let the werewolves learn whom to pick.

## Setup

Run from the repo root. On Windows, use WSL for the full test suite. The 8-player game
runs without OpenSpiel, but the toy game needs it.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## Reproduce the results

Run these in order. Outputs go to `results/`, which Git ignores. Running the same
experiment again replaces its results. Times are approximate and vary by machine.

| Step | Command | Estimated time |
| --- | --- | --- |
| Solve the 5-player, 1-day game | `python scripts/solve_toy.py 300 5 1` | about 8 min |
| Summarise the 1-day game | `python scripts/analyze_toy.py 5 1` | seconds |
| Solve the 4-player, 2-day game | `python scripts/solve_toy.py 200 4 2` | about 5 min |
| Summarise the 2-day game | `python scripts/analyze_toy.py 4 2` | seconds |
| Train learners on the 1-day game | `python scripts/learn_toy.py` | about 1 min |
| Baseline win rates on every ballot | `python scripts/eval_baselines.py 20000` | about 1 min |
| All 60 self-play runs | `python scripts/batch.py 2` | tens of minutes |
| Different opponents, group sizes and seer | `python scripts/matchups.py 2` | several minutes |
| Discussion and night choices | `python scripts/extensions.py 2` | several minutes |
| Charts and learning summary | `python scripts/plots.py` | seconds |
| Figures for the paper | `python scripts/figures.py` | seconds |

The `2` passed to `batch.py`, `matchups.py` and `extensions.py` sets the number of
workers. For one learning run, try `python scripts/train.py --ballot sequential --mode shared --seed 0`.

## Results

**Toy game (CFR+).** NashConv is the sum of what each player could gain by changing
their strategy alone. A NashConv of 0 means nobody can gain by switching.

| Version | Villagers win, CFR+ | Villagers win, random voting | NashConv |
| --- | --- | --- | --- |
| 5 players, 1 day (300 iterations) | 20.00% | 20.00% | 0.00031 |
| 4 players, 2 days (200 iterations) | 50.04% | 50.00% | 0.00842 |

In the 1-day game the werewolf votes almost exactly like a villager in the first four
seats. Only the last voter differs much. After 20,000 games per seed, the learners
won 32.8% of games as villagers, but their mean NashConv was still 0.625.

**Baselines (8 players, 20,000 games each, against coordinated heuristic werewolves).**

| Ballot | Random villagers | Heuristic villagers |
| --- | --- | --- |
| Secret | 10.2% | 10.7% |
| Public, all at once | 10.2% | 31.9% |
| Public, one at a time | 8.7% | 36.0% |

In a separate test of 10,000 games, both teams used the basic villager rule. Villagers
won 22.4% with simultaneous public votes. That is close to the 22.9% we get from random voting.

**Self-play learners (10 seeds, 100,000 games per seed, mean villager win rate).**

| Ballot | Independent | Shared | Postgame role-prediction AUC (shared) |
| --- | --- | --- | --- |
| Secret | 21.5% | 24.5% | n/a |
| Public, all at once | 27.3% | 32.6% | 0.76 |
| Public, one at a time | 32.0% | 35.3% | 0.81 |

The classifier sees the completed game, including roles revealed after a vote.
To check what villagers knew when they voted, we also measured how often their
day-2 votes hit a werewolf and how often they voted together.

**Discussion (10 seeds, 30,000 games per seed, simultaneous votes and random nights).**

| Players | Villagers win |
| --- | --- |
| Trained and tested without discussion | 30.6% |
| Trained and tested with discussion | 54.9% |
| Same trained speakers, tested without discussion | 41.4% |

When we turned off discussion after training, villagers won less often in 7 of 10 runs.
With discussion, targeting an accuser at night lowered the villagers' win rate from
54.9% to 53.7%.
