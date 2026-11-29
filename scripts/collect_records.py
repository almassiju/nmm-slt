"""Collect the training records of every run into ONE file: results/training_records.md

  python scripts/collect_records.py                      # real runs in runs/
  python scripts/collect_records.py --runs runs_synth    # smoke-test runs
  python scripts/collect_records.py --runs runs runs_synth --out results/training_records.md

For each run it writes: settings (config.yaml), environment (meta.json), the per-epoch log
(log.csv), and the dev/test scores (eval_*/scores.json). Re-run it any time; the file is rebuilt.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
KEY_SETTINGS = ["streams", "fusion", "seed", "d_model", "heads", "ff_dim", "encoder_layers",
                "temporal_layers", "decoder_layers", "dropout", "cue_dropout", "lr", "warmup_steps",
                "weight_decay", "label_smoothing", "batch_size", "max_epochs", "patience", "beam_size"]


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt(x, nd=2):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else ("-" if x is None else str(x))


def run_section(run: Path) -> tuple[str, dict]:
    cfg = yaml.safe_load((run / "config.yaml").read_text()) if (run / "config.yaml").exists() else {}
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    status = "finished" if (run / "DONE").exists() else ("in progress / interrupted" if (run / "last.pt").exists() else "not started")
    lines = [f"## {run.name}", "", f"- **Folder:** `{run.relative_to(ROOT).as_posix()}`", f"- **Status:** {status}"]
    if meta:
        lines.append(f"- **Environment:** torch {meta.get('torch')}, device {meta.get('device')}, "
                     f"{meta.get('parameters', 0)/1e6:.2f} M parameters, "
                     f"{meta.get('train_videos')} train / {meta.get('dev_videos')} dev videos")
    if cfg:
        lines.append("- **Settings:** " + ", ".join(f"{k}={cfg[k]}" for k in KEY_SETTINGS if k in cfg))
    summary = {"run": run.name, "status": status, "epochs": 0, "best_dev_bleu": None,
               "dev_bleu": None, "dev_chrf": None, "test_bleu": None, "test_chrf": None, "minutes": 0.0}

    log = run / "log.csv"
    if log.exists():
        with open(log, newline="") as f:
            rows = list(csv.reader(f))
        if len(rows) > 1:
            header, body = rows[0], rows[1:]
            summary["epochs"] = len(body)
            bi = header.index("dev_bleu4")
            summary["best_dev_bleu"] = max(float(r[bi]) for r in body)
            summary["minutes"] = sum(float(r[header.index("minutes")]) for r in body)
            lines += ["", "### Per-epoch log", "", md_table(header, body)]

    for split in ("dev", "test"):
        p = run / f"eval_{split}" / "scores.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        summary[f"{split}_bleu"], summary[f"{split}_chrf"] = s.get("bleu"), s.get("chrf")
        lines += ["", f"### Evaluation: {split} (beam {s.get('beam')}, n={s.get('n')})", "",
                  f"- BLEU-4 **{fmt(s.get('bleu'))}**, chrF **{fmt(s.get('chrf'))}**",
                  f"- BLEU n-gram precisions: {', '.join(fmt(x) for x in s.get('bleu_precisions', []))}; "
                  f"brevity penalty {fmt(s.get('bleu_bp'), 3)}"]
        if s.get("gate_mean"):
            lines.append("- Mean gates: " + ", ".join(f"{k}={v:.3f}" for k, v in sorted(s["gate_mean"].items())))
        for k, v in s.items():
            if k.startswith("subset_"):
                lines.append(f"- Subset {k[7:]} (n={v.get('n')}): BLEU-4 {fmt(v.get('bleu'))}, chrF {fmt(v.get('chrf'))}")
        lines.append(f"- Signatures: `{s.get('bleu_sig')}` / `{s.get('chrf_sig')}`")
    return "\n".join(lines), summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"])
    ap.add_argument("--out", default="results/training_records.md")
    a = ap.parse_args()

    runs = sorted(r for d in a.runs if (ROOT / d).is_dir()
                  for r in (ROOT / d).iterdir() if r.is_dir() and (r / "config.yaml").exists())
    sections, summaries = [], []
    for r in runs:
        text, s = run_section(r)
        sections.append(text)
        summaries.append(s)

    doc = ["# Training records", "",
           f"Generated {datetime.now():%Y-%m-%d %H:%M} from: {', '.join(a.runs)}. "
           "Rebuild with `python scripts/collect_records.py`.", ""]
    if not runs:
        doc.append("_No runs found yet._")
    else:
        doc += ["## Summary", "", md_table(
            ["run", "status", "epochs", "train min", "best dev BLEU-4", "dev BLEU-4", "dev chrF", "test BLEU-4", "test chrF"],
            [[s["run"], s["status"], s["epochs"], fmt(s["minutes"], 1), fmt(s["best_dev_bleu"]), fmt(s["dev_bleu"]),
              fmt(s["dev_chrf"]), fmt(s["test_bleu"]), fmt(s["test_chrf"])] for s in summaries]), ""]
        doc += [x + "\n" for x in sections]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(doc), encoding="utf-8")
    print(f"{len(runs)} runs -> {out}")


if __name__ == "__main__":
    main()
