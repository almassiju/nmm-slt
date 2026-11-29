#!/usr/bin/env bash
# FINAL STEP, run ONCE after every setting is frozen: decode the test set for all finished runs.
set -e
# Learning-rate tuning runs (*_lr*) were only used to choose the learning rate on dev; they are not
# evaluated on test.
for run in runs/*_seed*; do
  case "$run" in *_lr*) continue ;; esac
  [ -f "$run/best.pt" ] && python -m nmslt.evaluate --run "$run" --split test
done
python -m nmslt.stats --split test
python scripts/collect_records.py   # adds test scores to results/training_records.md
python -m nmslt.report               # adds test scores and checks to master_training_report.csv
