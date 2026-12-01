#!/bin/sh
# Self-play learning runs: 3 ballots x 2 learner types x 5 seeds, 100,000 games each.
# Runs 2 at a time; about 4 minutes per run on a laptop core.
cd "$(dirname "$0")/.." || exit 1
for b in secret simultaneous sequential; do
  for m in shared independent; do
    for s in 0 1 2 3 4; do
      echo "--ballot $b --mode $m --seed $s --games 100000"
    done
  done
done | xargs -P 2 -L 1 python scripts/train.py
