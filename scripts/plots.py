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
                    (df.iteration.iloc[-1], df.nash_conv.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", ha="left", va="center", color=INK, fontsize=11)
        xmax = max(locals().get("xmax", 0), df.iteration.max())
    ax.set_xlim(0, xmax * 1.3)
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


BALLOT_COLOR = {"secret": "#8a8a8a", "simultaneous": ORANGE, "sequential": BLUE}
BALLOT_NAME = {"secret": "Secret", "simultaneous": "Public, all at once",
               "sequential": "Public, one at a time"}


def load_curves():
    frames = []
    for path in glob.glob(os.path.join(RES, "curves", "*_selfplay_s*.csv")):
        ballot, mode, _, seed = os.path.basename(path)[:-4].split("_")
        d = pd.read_csv(path)
        d["ballot"], d["mode"], d["seed"] = ballot, mode, seed
        frames.append(d)
    return pd.concat(frames) if frames else None


def learning(df, metric, fname, ylabel, head, sub, ballots, ref=None, ref_label=None,
             scale=100, ylim=None, mode="shared"):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for b in ballots:
        d = df[(df.ballot == b) & (df["mode"] == mode)]
        if d.empty:
            continue
        g = d.groupby("games")[metric]
        m, s = g.mean() * scale, g.std().fillna(0) * scale
        x = m.index / 1000
        ax.plot(x, m, color=BALLOT_COLOR[b], lw=2)
        ax.fill_between(x, m - s, m + s, color=BALLOT_COLOR[b], alpha=0.15, lw=0)
        ax.annotate(BALLOT_NAME[b], (x[-1], m.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=11)
    if ref is not None:
        ax.axhline(ref * scale, color=MUTED, lw=1, ls="--")
        ax.text(0, ref * scale, ref_label, va="bottom", color=MUTED, fontsize=10)
    ax.set_xlabel("Training games (thousands)"); ax.set_ylabel(ylabel)
    if ylim: ax.set_ylim(*ylim)
    ax.set_xlim(0, df.games.max() / 1000 * 1.32)
    title(ax, head, sub)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def learning_bars(df):
    last = df[df.games == df.games.max()]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x, w = np.arange(3), 0.36
    for i, (mode, col, lab) in enumerate([("independent", ORANGE, "Independent tables"),
                                         ("shared", BLUE, "Shared table per role")]):
        g = last[last["mode"] == mode].groupby("ballot").villager_win
        m, sd, n = g.mean().loc[BALLOTS], g.std().loc[BALLOTS], g.count().min()
        xs = x + (i - 0.5) * w
        ax.bar(xs, m * 100, w - 0.04, color=col, label=f"{lab} ({n} seeds)")
        ax.errorbar(xs, m * 100, yerr=sd * 100, fmt="none", ecolor=INK, capsize=3, lw=1)
        for xx, v, e in zip(xs, m, sd):
            ax.text(xx, (v + e) * 100 + 1.0, f"{v * 100:.0f}%", ha="center", color=INK, fontsize=11)
    ax.axhline(23, color=MUTED, lw=1, ls="--")
    ax.text(2.42, 23.6, "random\nvoting", color=MUTED, fontsize=10, va="bottom", ha="left")
    ax.set_xlim(-0.5, 2.85)
    ax.set_xticks(x, [BALLOT_LABEL[b] for b in BALLOTS]); ax.set_ylabel("Villager win rate (%)")
    ax.set_ylim(0, 55); ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
    title(ax, "With public votes, learned villagers win more often",
          "Self-play, 100,000 training games; bars = mean over seeds, whiskers = 1 s.d.")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "learning_win.png")); plt.close(fig)


def learning_summary(df):
    last = df[df.games == df.games.max()]
    out = (last.groupby(["ballot", "mode"])
               .agg(seeds=("seed", "nunique"), villager_win=("villager_win", "mean"),
                    villager_win_sd=("villager_win", "std"), day2_hit=("day2_hit", "mean"),
                    bussing=("bussing", "mean"), mimicry_auc=("mimicry_auc", "mean"))
               .reset_index())
    out.to_csv(os.path.join(RES, "learning_summary.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    toy_nashconv(); baselines()
    df = load_curves()
    if df is not None:
        n = df[df["mode"] == "shared"].groupby("ballot").seed.nunique().min()
        learning_bars(df)
        learning(df, "mimicry_auc", "learning_mimicry.png", "Role-prediction AUC",
                 "Learned werewolves have not learned to hide",
                 "How well a classifier spots werewolves from their votes; 0.5 = indistinguishable",
                 ["simultaneous", "sequential"], ref=0.5, ref_label="werewolves fully hidden",
                 scale=1, ylim=(0.4, 1.0))
        learning_summary(df)
    print("figures in", FIG)
