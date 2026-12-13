"""Run with python gui.py from the project folder."""
import csv
import os
import signal
import shutil
import subprocess
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from queue import Queue
from threading import Thread
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import numpy as np
from werewolf.agents import Seat, HeuristicVillager, HeuristicWolf, RandomPolicy
from werewolf.env import WerewolfGame, WOLF
from werewolf.strategies import Investigator, RecordVillager

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TASKS = {
    "Play one game": "Ballot Seed Villagers Wolves",
    "Train agents": "Ballot Seed Mode Games",
    "Compare baselines": "Games",
    "Full training (60 runs)": "",
    "Strategy matchups and Seer": "",
    "Discussion and night choices": "",
    "Generate figures": "",
    "Toy game (5 players)": "Iterations",
    "Toy game (4 players)": "Iterations",
    "Toy game learning": "",
    "Run tests": "Module",
    "Full tests (OpenSpiel)": "",
}
FIELDS = {
    "Ballot": ["simultaneous", "sequential", "secret"], "Seed": 2,
    "Villagers": ["Basic", "Extended", "Random", "Basic + Seer"],
    "Wolves": ["Coordinated", "Copy", "Random"], "Mode": ["shared", "independent"],
    "Games": 1000, "Iterations": 10,
    "Module": ["All"] + sorted(p.name for p in (ROOT / "tests").glob("test_*.py")),
}


def replay(ballot, seed, villagers, wolves):
    rng = np.random.default_rng(seed)
    v = {"Basic": HeuristicVillager, "Extended": RecordVillager, "Random": RandomPolicy,
         "Basic + Seer": Investigator}[villagers]
    w = {"Coordinated": HeuristicWolf(), "Copy": HeuristicVillager(rng), "Random": RandomPolicy(rng)}
    game = WerewolfGame(ballot=ballot, rng=rng, seer=v is Investigator)
    r = game.play([Seat(v(rng), w[wolves]) for _ in range(8)])
    roles = ["wolf" if role == WOLF else "villager" for role in r.roles]
    yield f"{'Wolves' if r.winner == WOLF else 'Villagers'} win   |   Seed {seed}   |   {ballot}"
    yield "Wolves: " + ", ".join(str(i+1) for i in np.flatnonzero(r.roles == WOLF))
    for i, victim in enumerate(r.night_victims):
        yield f"\nNight {i+1}    Player {victim+1} eliminated"
        if i >= len(r.days):
            break
        if i < len(r.inspections):
            target, _ = r.inspections[i]
            yield f"  Seer checked player {target+1} ({roles[target]})"
        if ballot == "secret":
            totals = np.bincount([t for _, t, _, _ in r.days[i]])
            yield "  Totals: " + ", ".join(f"P{p+1}: {n}" for p, n in enumerate(totals) if n)
        else:
            yield "  Votes: " + "   ".join(f"{a+1}→{b+1}" for a, b, _, _ in r.days[i])
        out = r.eliminated_by_vote[i]
        yield f"Day {i+1}      Player {out+1} voted out ({roles[out]})"


def commands(task, args):
    if task == "Train agents":
        ballot, seed, mode, games = args
        return [["scripts/train.py", "--ballot", ballot, "--seed", seed, "--mode", mode,
                 "--games", games, "--eval_every", min(5000, max(1, games // 5)),
                 "--eval_games", max(20, min(2000, games))]]
    if task == "Compare baselines":
        return [["scripts/eval_baselines.py", *args]]
    if task.startswith("Toy game ("):
        size = [5, 1] if "5 players" in task else [4, 2]
        return [["scripts/solve_toy.py", *args, *size], ["scripts/analyze_toy.py", *size]]
    if "tests" in task:
        target = "tests" if not args or args[0] == "All" else "tests/" + args[0]
        return [["-m", "pytest", "-v", "-rs", target]]
    if task == "Generate figures":
        return [["gui.py", "--figures"]]
    script = {"Full training (60 runs)": "batch", "Strategy matchups and Seer": "matchups",
              "Discussion and night choices": "extensions", "Toy game learning": "learn_toy"}
    return [["scripts/" + script[task] + ".py"]]


def workspace():
    # Existing scripts write relative to their own location.
    folder = RESULTS / "gui" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for name in ("scripts", "werewolf"):
        (folder / name).mkdir(parents=True)
        for path in (ROOT / name).glob("*.py"):
            shutil.copy(path, folder / name)
    shutil.copy(ROOT / "gui.py", folder)
    for name in ("", "curves"):
        dest = folder / "results" / name
        dest.mkdir()
        for path in (RESULTS / name).glob("*"):
            if path.suffix in (".csv", ".txt"):
                shutil.copy(path, dest)
    return folder


class Window:
    def __init__(self, root):
        self.root = root
        self.folder = None
        self.proc = None
        self.cancelled = False
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.messages = Queue()
        root.title("Werewolf | Simulation and experiments")
        root.geometry("860x560")
        root.minsize(680, 450)
        left = ttk.Frame(root, padding=16)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Werewolf", font=("TkDefaultFont", 17, "bold")).pack(anchor="w", pady=8)
        self.task = ttk.Combobox(left, values=list(TASKS), state="readonly", width=30)
        self.task.current(0)
        self.task.pack(fill="x", pady=6)
        self.form = ttk.Frame(left)
        self.form.pack(fill="x")
        self.task.bind("<<ComboboxSelected>>", self.fields)
        self.fields()
        self.button = ttk.Button(left, text="Run", command=self.run)
        self.button.pack(fill="x", pady=12)
        self.viewer = ttk.Button(left, text="View results / graphs", command=self.view)
        self.viewer.pack(fill="x")
        self.status = ttk.Label(left, text="Ready", wraplength=215)
        self.status.pack(anchor="w", pady=10)
        self.output = ScrolledText(root, width=48, wrap="word", padx=16, pady=14,
                                   bg="#151e2b", fg="#e3efff", font="TkFixedFont", state="disabled")
        self.output.pack(fill="both", expand=True, padx=(0, 14), pady=14)
        self.run()
        self.poll()

    def fields(self, event=None):
        for widget in self.form.winfo_children():
            widget.destroy()
        self.options = {}
        for name in TASKS[self.task.get()].split():
            choices = FIELDS[name]
            ttk.Label(self.form, text=name).pack(anchor="w", pady=(7, 1))
            if isinstance(choices, list):
                box = ttk.Combobox(self.form, values=choices, state="readonly")
                box.current(0)
            else:
                box = ttk.Entry(self.form)
                box.insert(0, choices)
            box.pack(fill="x")
            self.options[name] = box

    def show(self, text, clear=False):
        self.output.config(state="normal")
        if clear:
            self.output.delete("1.0", "end")
        self.output.insert("end", text)
        self.output.see("end")
        self.output.config(state="disabled")

    def run(self):
        task = self.task.get()
        args = []
        for name, box in self.options.items():
            value = box.get()
            if isinstance(FIELDS[name], int):
                low, high = {"Seed": (0, 2147483647), "Iterations": (1, 2000)}.get(name, (1, 1000000))
                if len(value) > 10 or not value.isdecimal() or not low <= int(value) <= high:
                    self.status.config(text=f"{name} must be {low} to {high}.")
                    return
                value = int(value)
            args.append(value)
        if task == "Play one game":
            self.show("\n".join(replay(*args)), True)
            self.status.config(text="Game complete")
            return
        self.show(task + "\n\n", True)
        self.status.config(text="Running…")
        self.cancelled = False
        self.button.config(text="Stop", command=self.stop)
        self.viewer.config(state="disabled")
        self.task.config(state="disabled")
        Thread(target=self.execute, args=(task, args), daemon=True).start()

    def execute(self, task, args):
        try:
            folder = ROOT
            if "tests" not in task:
                if not self.folder:
                    self.folder = workspace()
                folder = self.folder
                self.messages.put(f"Session output: {folder / 'results'}\n\n")
            python = [sys.executable]
            if sys.platform == "win32" and task.startswith(("Toy game", "Full tests")):
                python = ["wsl.exe", "--exec", "sh", "-c",
                          'for p in .venv/bin/python ~/.cache/mas4116-dl/bin/python python3; do '
                          'if "$p" -c "import pyspiel" 2>/dev/null; then exec "$p" "$@"; fi; done; '
                          'echo "Install OpenSpiel in WSL first."; exit 1', "sh"]
            for cmd in commands(task, args):
                if self.cancelled:
                    break
                self.proc = subprocess.Popen([*python, "-u", *map(str, cmd)], cwd=folder,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             start_new_session=os.name != "nt", text=True, errors="replace")
                for line in self.proc.stdout:
                    self.messages.put(line)
                if self.proc.wait():
                    raise RuntimeError(f"Exit code {self.proc.returncode}")
            self.messages.put(("Finished",))
        except Exception as error:
            self.messages.put((str(error),))

    def stop(self):
        if not self.proc or self.proc.poll() is not None:
            return
        self.cancelled = True
        if os.name == "nt":
            subprocess.run(["taskkill", "/pid", str(self.proc.pid), "/t", "/f"], capture_output=True)
        else:
            os.killpg(self.proc.pid, signal.SIGTERM)

    def close(self):
        if self.task.instate(["disabled"]):
            messagebox.showinfo("Running", "Stop the current job or wait for it to finish before closing.")
        else:
            self.root.destroy()

    def poll(self):
        while not self.messages.empty():
            msg = self.messages.get()
            if isinstance(msg, tuple):
                self.proc = None
                status = "Stopped" if self.cancelled else msg[0]
                self.show("\n" + status)
                self.status.config(text=status)
                self.task.config(state="readonly")
                self.button.config(text="Run", command=self.run)
                self.viewer.config(state="normal")
            else:
                self.show(msg)
        self.root.after(100, self.poll)

    def view(self):
        folders = {"Project results": RESULTS}
        for path in sorted(RESULTS.glob("gui/*/results"), reverse=True):
            folders[path.parent.name] = path
        window = tk.Toplevel(self.root)
        window.title("Werewolf | Results")
        window.geometry("960x570")
        bar = ttk.Frame(window, padding=10)
        bar.pack(fill="x")
        source = ttk.Combobox(bar, state="readonly", values=list(folders), width=26)
        source.pack(side="left")
        source.current(1 if len(folders) > 1 else 0)
        file = ttk.Combobox(bar, state="readonly", width=42)
        file.pack(side="left", padx=10, fill="x", expand=True)
        area = ttk.Frame(window, padding=10)
        area.pack(fill="both", expand=True)

        def display(event=None):
            for child in area.winfo_children():
                child.destroy()
            if not file.get():
                ttk.Label(area, text="No results yet. Run an experiment first.").pack()
                return
            path = folders[source.get()] / file.get()
            if path.suffix == ".png":
                img = tk.PhotoImage(file=str(path))
                scale = max(1, (img.width()+899)//900, (img.height()+469)//470)
                area.image = img.subsample(scale)
                ttk.Label(area, image=area.image).pack(expand=True)
            elif path.suffix == ".log":
                log = ScrolledText(area)
                log.pack(fill="both", expand=True)
                log.insert("end", path.read_text(errors="replace"))
                log.config(state="disabled")
            else:
                with path.open(encoding="utf-8-sig", newline="") as f:
                    rows = csv.reader(f)
                    headers = next(rows, [])
                    table = ttk.Treeview(area, columns=headers, show="headings")
                    for key in headers:
                        table.heading(key, text=key.replace("_", " ").capitalize())
                        table.column(key, width=max(135, len(key)*9), anchor="center")
                    for row in rows:
                        table.insert("", "end", values=row)
                x = ttk.Scrollbar(area, orient="horizontal", command=table.xview)
                y = ttk.Scrollbar(area, command=table.yview)
                table.configure(xscrollcommand=x.set, yscrollcommand=y.set)
                x.pack(side="bottom", fill="x")
                y.pack(side="right", fill="y")
                table.pack(fill="both", expand=True)

        def refresh(event=None):
            base = folders[source.get()]
            paths = [p for pattern in ("*.csv", "figures/*.png", "curves/*.csv", "*.log")
                     for p in sorted(base.glob(pattern)) if p.stat().st_size]
            file["values"] = [str(p.relative_to(base)) for p in paths]
            default = max(paths, key=lambda p: p.stat().st_mtime, default=None)
            if base == RESULTS and base / "learning_summary.csv" in paths:
                default = base / "learning_summary.csv"
            file.set(str(default.relative_to(base)) if default else "")
            display()

        if sys.platform == "win32" and RESULTS.exists():
            ttk.Button(bar, text="Open folder", command=lambda: os.startfile(folders[source.get()])).pack()
        source.bind("<<ComboboxSelected>>", refresh)
        file.bind("<<ComboboxSelected>>", display)
        refresh()


def figures():
    from scripts import figures, plots
    figures.FIG.mkdir(exist_ok=True)
    plots.baselines()
    plots.toy_nashconv()
    if plots.load_curves() is not None:
        figures.curves()
    if (RESULTS / "matchups.csv").exists():
        figures.history()
    if (RESULTS / "extensions.csv").exists():
        figures.discussion()
    print([p.name for p in figures.FIG.glob("*.png")] or "Run an experiment first.")


if __name__ == "__main__" and "--figures" in sys.argv:
    figures()
elif __name__ == "__main__":
    root = tk.Tk()
    Window(root)
    root.mainloop()
