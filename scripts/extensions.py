"""Shared self-play with optional statements and a learned night action."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from werewolf.agents import Seat
from werewolf.env import WerewolfGame, VILLAGER, WOLF
from werewolf.learners import TabularScorer, LearningPolicy
from werewolf.strategies import Speaker, NightPolicy


def evaluate(game, seats, games):
    wins = spoken = messages = named = killed = accused = silenced = 0
    for _ in range(games):
        r = game.play(seats)
        wins += r.winner == VILLAGER
        for statements in r.messages:
            spoken += sum(sign != 0 for _, sign, _ in statements)
            messages += len(statements)
        for day, victim in enumerate(r.night_victims[1:]):
            out = r.eliminated_by_vote[day]
            critics = {v for v, t, vr, tr in r.days[day]
                       if v != out and t != out and vr == VILLAGER and tr == WOLF}
            if critics:
                named += 1
                killed += victim in critics
            if r.messages:
                accusers = {v for v, sign, t in r.messages[day]
                            if sign == 1 and v != out and t != out
                            and r.roles[v] == VILLAGER and r.roles[t] == WOLF}
                if accusers:
                    accused += 1
                    silenced += victim in accusers
    return dict(win=wins / games, speech=spoken / messages if messages else None,
                retaliation=killed / named if named else None, eligible=named,
                silenced=silenced / accused if accused else None, accused=accused)


def run(job):
    seed, talk, learn = job
    rng = np.random.default_rng(seed + 100)
    v, w, night = [TabularScorer(rng) for _ in range(3)]
    policy = Speaker if talk else LearningPolicy
    seats = [Seat(policy(v), policy(w)) for _ in range(8)]
    game = WerewolfGame(ballot="simultaneous", rng=rng, discussion=talk,
                        night=NightPolicy("learned", night) if learn else None)
    for _ in range(30000):
        game.play(seats)
    for table in (v, w, night):
        table.greedy = True
    rows = []
    modes = ["random", "learned"] if learn else ["random", "retaliate", "threat", "frame"]
    if talk and not learn:
        modes.append("accuser")
    if talk:
        modes.append("silent")
    for mode in modes:
        game.rng = np.random.default_rng(200 + seed)
        v.rng, w.rng, night.rng = [np.random.default_rng(i + seed) for i in (300, 400, 500)]
        game.discussion = talk and mode != "silent"
        game.night = None if mode in ("random", "silent") else NightPolicy(mode, night)
        rows.append(dict(seed=seed, talk=int(talk), trained_night=int(learn), night=mode,
                         **evaluate(game, seats, 2000)))
    return rows


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    jobs = product(range(10), (False, True), (False, True))
    with ProcessPoolExecutor(workers) as pool, (out / "extensions.csv").open("w", newline="") as f:
        for i, rows in enumerate(pool.map(run, jobs)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
