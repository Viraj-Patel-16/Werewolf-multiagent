"""Figures and seed-level comparisons used in the paper."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results"
FIG = OUT / "figures"
INK, BLUE, RUST = "#183249", "#006e73", "#ad4625"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#c5ced6",
                     "xtick.color": INK, "ytick.color": INK, "ytick.major.size": 0})


def save(fig, name):
    fig.tight_layout(pad=0.5)
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight")
    plt.close(fig)


def curves():
    frames = []
    for path in sorted((OUT / "curves").glob("*_selfplay_s*.csv")):
        ballot, mode, _, seed = path.stem.split("_")
        frames.append(pd.read_csv(path).assign(ballot=ballot, mode=mode, seed=seed))
    df = pd.concat(frames)
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.7), sharey=True)
    for ax, ballot, label in zip(axes, ("secret", "simultaneous", "sequential"),
                                 ("Secret", "Public together", "Public in order")):
        for mode, color in (("independent", RUST), ("shared", BLUE)):
            part = df[(df.ballot == ballot) & (df["mode"] == mode)]
            line = part.groupby("games").villager_win.mean()
            ax.plot(line.index / 1000, line * 100, lw=2, label=mode.capitalize(), color=color)
        ax.set_title(label, color=INK, fontsize=11)
        ax.set(xticks=[0, 50, 100], ylim=(0, 52), yticks=[0, 10, 20, 30, 40, 50])
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Village wins (%)")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set_xlabel("Training games (thousands)")
    save(fig, "curves.png")


def history():
    df = pd.read_csv(OUT / "matchups.csv")
    g = df.pivot(index=["ballot", "wolf", "seed"], columns="village", values="win")
    delta = 100 * (g.learned - g.masked)
    delta.groupby(level=[0, 1]).agg(["mean", "std", "min", "max"]).to_csv(OUT / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    for ax, b, label in zip(axes, ["simultaneous", "sequential"], ["Public together", "Public in order"]):
        ax.axvline(0, color=INK, lw=1)
        for y, kind in enumerate(["mimic", "random", "learned", "coordinated"]):
            x = delta.loc[b, kind].values
            ax.scatter(x, y + np.linspace(-0.13, 0.13, len(x)), color=BLUE, s=18, alpha=0.65)
            ax.scatter(x.mean(), y, color=RUST, marker="D", edgecolor="white", s=60)
        ax.set_title(label, color=INK, fontsize=11)
        ax.set(yticks=range(4), yticklabels=["Copy", "Random", "Learned", "Coordinated"],
               xlim=(-24, 48), ylim=(-0.45, 3.45), xticks=[-20, 0, 20, 40])
        ax.grid(axis="x", alpha=0.25)
    fig.supxlabel("Change in village wins with voting history (percentage points)", fontsize=10)
    save(fig, "history.png")


def discussion():
    df = pd.read_csv(OUT / "extensions.csv")
    d = df.query("trained_night == 0")
    x = [d[(d.talk == t) & (d.night == m)].sort_values("seed").win.to_numpy() * 100
         for t, m in [(0, "random"), (1, "random"), (1, "silent")]]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for line in zip(*x):
        ax.plot(range(3), line, color=BLUE, lw=1, marker="o", alpha=0.48, ms=4)
    ax.plot(range(3), np.mean(x, axis=1), color=RUST, lw=2.5, marker="D", ms=6)
    ax.set(xticks=range(3), xticklabels=["No talk training", "Talk enabled", "Trained speakers muted"],
           ylim=(0, 85), ylabel="Village wins (%)")
    ax.grid(axis="y", alpha=0.25)
    save(fig, "discussion.png")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    curves()
    history()
    discussion()
