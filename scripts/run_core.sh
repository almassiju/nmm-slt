#!/usr/bin/env bash
# Train + dev-evaluate the 1-week core set: C0-C5 seed 1, then seeds 2 and 3 for C0 and C5 (10 runs).
# Usage: bash scripts/run_core.sh            (re-running skips finished runs; resumes unfinished ones)
set -e
train_eval () {  # $1 = config file, $2 = seed
  name=$(python -c "import yaml,sys;print(yaml.safe_load(open('$1'))['name'])")
  run="runs/${name}_seed$2"
  if [ -f "$run/DONE" ]; then echo "skip $run (done)";
  elif [ -f "$run/last.pt" ]; then python -m nmslt.train --config "$1" --seed "$2" --resume;
  else python -m nmslt.train --config "$1" --seed "$2"; fi
  [ -f "$run/eval_dev/scores.json" ] || python -m nmslt.evaluate --run "$run" --split dev
}
for c in c0 c1 c2 c3 c4 c5; do train_eval configs/$c.yaml 1; done
for s in 2 3; do train_eval configs/c0.yaml $s; train_eval configs/c5.yaml $s; done
python -m nmslt.stats --split dev
python scripts/collect_records.py   # all training details -> results/training_records.md
python -m nmslt.report               # master_training_report.csv, checks, errors, summary
