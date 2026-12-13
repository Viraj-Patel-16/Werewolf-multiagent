"""Run independent seeds in parallel, one log per training run."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def train(job):
    seed, ballot, mode = job
    log = ROOT / "results" / f"{ballot}_{mode}_{seed}.log"
    cmd = [sys.executable, "scripts/train.py", "--ballot", ballot, "--mode", mode,
           "--seed", str(seed), "--games", "100000"]
    with log.open("w") as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, check=True)
    print(log.stem, flush=True)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    (ROOT / "results").mkdir(exist_ok=True)
    runs = product(range(10), ("simultaneous", "secret", "sequential"), ("shared", "independent"))
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        list(pool.map(train, runs))
