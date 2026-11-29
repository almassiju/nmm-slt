# FINAL STEP, run ONCE after every setting is frozen: decode the test set for all finished runs.
$ErrorActionPreference = "Stop"
# Learning-rate tuning runs (*_lr*) were only used to choose the learning rate on dev; they are not
# evaluated on test.
Get-ChildItem runs -Directory -Filter "*_seed*" | Where-Object { $_.Name -notmatch '_lr' } | ForEach-Object {
  if (Test-Path "$($_.FullName)/best.pt") { python -m nmslt.evaluate --run $_.FullName --split test }
}
python -m nmslt.stats --split test
python scripts/collect_records.py   # adds test scores to results/training_records.md
python -m nmslt.report               # adds test scores and checks to master_training_report.csv
