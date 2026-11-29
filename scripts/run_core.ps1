# Windows PowerShell version of run_core.sh (1-week core set: 10 runs).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_core.ps1
$ErrorActionPreference = "Stop"
function Train-Eval($cfg, $seed) {
  $name = python -c "import yaml;print(yaml.safe_load(open('$cfg'))['name'])"
  $run = "runs/${name}_seed$seed"
  if (Test-Path "$run/DONE") { Write-Host "skip $run (done)" }
  elseif (Test-Path "$run/last.pt") { python -m nmslt.train --config $cfg --seed $seed --resume }
  else { python -m nmslt.train --config $cfg --seed $seed }
  if ($LASTEXITCODE -ne 0) { throw "training failed: $cfg seed $seed" }
  if (-not (Test-Path "$run/eval_dev/scores.json")) { python -m nmslt.evaluate --run $run --split dev }
}
foreach ($c in "c0","c1","c2","c3","c4","c5") { Train-Eval "configs/$c.yaml" 1 }
foreach ($s in 2,3) { Train-Eval "configs/c0.yaml" $s; Train-Eval "configs/c5.yaml" $s }
python -m nmslt.stats --split dev
python scripts/collect_records.py   # all training details -> results/training_records.md
python -m nmslt.report               # master_training_report.csv, checks, errors, summary
