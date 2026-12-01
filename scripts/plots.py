"""Presentation figures from results/. Usage: python scripts/plots.py
Writes results/figures/toy_nashconv.png and results/figures/baselines.png
"""
import glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BALLOTS = ["secret", "simultaneous", "sequential"]
BALLOT_LABEL = {"secret": "Secret\n(totals only)", "simultaneous": "Public,\nall at once",
                "sequential": "Public,\none at a time"}

plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "figure.dpi": 150})


def title(ax, head, sub):
    ax.set_title(head, loc="left", fontsize=14, fontweight="bold", color=INK, pad=24)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=11, color=MUTED)


def toy_nashconv():
    files = sorted(glob.glob(os.path.join(RES, "toy_nashconv_*.csv")))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for path, col in zip(files, (BLUE, ORANGE)):
        tag = os.path.basename(path)[len("toy_nashconv_"):-4]     # e.g. p5_d1
        p, d = tag.split("_")
        df = pd.read_csv(path)
        ax.plot(df.iteration, df.nash_conv, color=col, lw=2)
        ax.annotate(f"{p[1:]} players, {d[1:]} day{'s' if d[1:] != '1' else ''}",
                    (df.iteration.iloc[-1], df.nash_conv.iloc[-1]), xytext=(-6, 8),
                    textcoords="offset points", ha="right", color=INK, fontsize=11)
    ax.set_yscale("log"); ax.set_xlabel("CFR+ iteration"); ax.set_ylabel("NashConv (log scale)")
    title(ax, "The toy games solve to near-equilibrium",
          "Total gain any player could get by deviating; 0 = exact equilibrium")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "toy_nashconv.png")); plt.close(fig)


def baselines():
    path = os.path.join(RES, "baselines.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    df = df[df.wolves == "heuristic"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x, w = np.arange(3), 0.36
    for i, (kind, col, lab) in enumerate([("random", ORANGE, "Random villagers"),
                                          ("heuristic", BLUE, "Heuristic villagers")]):
        d = df[df.villagers == kind].set_index("ballot").loc[BALLOTS]
        xs = x + (i - 0.5) * w
        ax.bar(xs, d.villager_win * 100, w - 0.04, color=col, label=lab)
        ax.errorbar(xs, d.villager_win * 100, yerr=[(d.villager_win - d.ci_low) * 100,
                    (d.ci_high - d.villager_win) * 100], fmt="none", ecolor=INK, capsize=3, lw=1)
        for xx, v, hi in zip(xs, d.villager_win, d.ci_high):
            ax.text(xx, hi * 100 + 1.0, f"{v * 100:.0f}%", ha="center", color=INK, fontsize=11)
    ax.set_xticks(x, [BALLOT_LABEL[b] for b in BALLOTS]); ax.set_ylabel("Villager win rate (%)")
    ax.set_ylim(0, 50); ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
    title(ax, "Reading votes only helps when votes are public",
          f"8 players vs 2 coordinated heuristic werewolves, {int(df.games.iloc[0]):,} games per bar, 95% CI")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "baselines.png")); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    toy_nashconv(); baselines()
    print("figures in", FIG)
