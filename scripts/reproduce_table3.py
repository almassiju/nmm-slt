"""Rebuild every number of Table 3 of the paper from the committed runs/ files only.

No dataset, no checkpoints and no GPU are needed: the script reads runs/*/log.csv, meta.json, config.yaml, DONE
and runs/*/eval_{dev,test}/{hyp,ref,names}.txt + scores.json, which are in the repository.

  python scripts/reproduce_table3.py

Writes (overwrites) in results/:
  runs.csv, summary.csv, significance.csv      via scripts/phase2_analysis.py (tables + paired bootstrap)
  rouge_runs.csv, rouge_summary.csv, ci_95.csv via scripts/rouge_ci.py (ROUGE-L + 95 % bootstrap intervals)

In a git clone, `git status results/` afterwards shows no change if the numbers are reproduced exactly.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import phase2_analysis as pa  # noqa: E402


def main() -> None:
    runs, out = ROOT / "runs", ROOT / "results"
    rows = pa.collect_runs(runs)
    pa.tables(rows, out)          # runs.csv, summary.csv
    pa.significance(rows, out)    # significance.csv
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "rouge_ci.py"), str(runs), str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    for f in ("rouge_runs.csv", "rouge_summary.csv", "ci_95.csv"):
        print(f"wrote results/{f}")
    print("\nTable 3 (test):")
    import csv
    summ = {r["config"]: r for r in csv.DictReader(open(out / "summary.csv", encoding="utf-8"))}
    rouge = {r["config"]: r for r in csv.DictReader(open(out / "rouge_summary.csv", encoding="utf-8"))
             if r["split"] == "test"}
    print(f"{'config':<15}{'seeds':>6}  {'BLEU-4':<15}{'chrF':<15}ROUGE-L")
    for c, s in summ.items():
        r = rouge.get(c, {})
        rl = r.get("rougeL_mean", "") + (f" ± {r['rougeL_std']}" if r.get("rougeL_std") else "")
        print(f"{c:<15}{s['n_seeds']:>6}  {s['test_bleu4_pm']:<15}{s['test_chrf_pm']:<15}{rl}")


if __name__ == "__main__":
    main()
