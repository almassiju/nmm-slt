"""Stage 7: collect all evaluated runs into results tables, significance tests and plots.

  python -m nmslt.stats --split dev
  python -m nmslt.stats --split test          # after the single final test decoding

Writes results/<split>/:
  runs.csv          one row per run (config, seed, BLEU-4, chrF, subsets, gates)
  summary.csv       one row per config: mean +/- std over seeds
  significance.csv  paired bootstrap of every run against the C0 run with the same seed
  bleu_by_config.png, gates_by_cue.png
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from .metrics import paired_bootstrap
from .utils import read_json

RUN_RE = re.compile(r"^(?P<cfg>.+)_seed(?P<seed>\d+)$")


def collect(runs_dir: Path, split: str) -> list[dict]:
    rows = []
    for sc in sorted(runs_dir.glob(f"*/eval_{split}/scores.json")):
        run = sc.parent.parent.name
        m = RUN_RE.match(run)
        if not m:  # tuning runs with a tag are skipped
            continue
        r = read_json(sc)
        rows.append({"run": run, "config": m["cfg"], "seed": int(m["seed"]), "bleu": r["bleu"],
                     "chrf": r["chrf"], "n": r["n"], "dir": sc.parent,
                     "neg_bleu": r.get("subset_negation", {}).get("bleu"),
                     "num_bleu": r.get("subset_numeral", {}).get("bleu"),
                     "gates": r.get("gate_mean", {})})
    return rows


def lines(p: Path) -> list[str]:
    return p.read_text(encoding="utf-8").splitlines()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--baseline", default="c0_manual")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    rows = collect(Path(args.runs), args.split)
    if not rows:
        raise SystemExit(f"No evaluated runs found (runs/*/eval_{args.split}/scores.json). Run nmslt.evaluate first.")
    out = Path(args.out) / args.split
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "config", "seed", "bleu4", "chrf", "neg_bleu4", "num_bleu4", "gate_U", "gate_O", "gate_H", "gate_F"])
        for r in rows:
            g = r["gates"]
            w.writerow([r["run"], r["config"], r["seed"], f"{r['bleu']:.2f}", f"{r['chrf']:.2f}",
                        "" if r["neg_bleu"] is None else f"{r['neg_bleu']:.2f}",
                        "" if r["num_bleu"] is None else f"{r['num_bleu']:.2f}",
                        *[f"{g[c]:.3f}" if c in g else "" for c in ("U", "O", "H", "F")]])

    configs = sorted({r["config"] for r in rows})
    summary = []
    for c in configs:
        rs = [r for r in rows if r["config"] == c]
        b, ch = np.array([r["bleu"] for r in rs]), np.array([r["chrf"] for r in rs])
        sd = (lambda x: float(x.std(ddof=1)) if len(x) > 1 else float("nan"))
        summary.append({"config": c, "seeds": len(rs), "bleu_mean": b.mean(), "bleu_std": sd(b),
                        "chrf_mean": ch.mean(), "chrf_std": sd(ch)})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "seeds", "bleu4_mean", "bleu4_std", "chrf_mean", "chrf_std"])
        for s in summary:
            w.writerow([s["config"], s["seeds"], f"{s['bleu_mean']:.2f}", f"{s['bleu_std']:.2f}",
                        f"{s['chrf_mean']:.2f}", f"{s['chrf_std']:.2f}"])
    print(f"\n{args.split.upper()} summary (mean +/- std over seeds)")
    print(f"{'config':24s} {'seeds':>5s} {'BLEU-4':>14s} {'chrF':>14s}")
    for s in summary:
        print(f"{s['config']:24s} {s['seeds']:5d} {s['bleu_mean']:7.2f} +/- {s['bleu_std']:4.2f} "
              f"{s['chrf_mean']:7.2f} +/- {s['chrf_std']:4.2f}")

    base = {r["seed"]: r for r in rows if r["config"] == args.baseline}
    sig_rows = []
    for r in rows:
        if r["config"] == args.baseline or r["seed"] not in base:
            continue
        b0 = base[r["seed"]]
        n0, n1 = lines(b0["dir"] / "names.txt"), lines(r["dir"] / "names.txt")
        if n0 != n1:
            print(f"[warn] {r['run']}: different sentence order than baseline; skipped")
            continue
        res = paired_bootstrap(lines(b0["dir"] / "hyp.txt"), lines(r["dir"] / "hyp.txt"),
                               lines(r["dir"] / "ref.txt"), n=args.n_boot)
        sig_rows.append([r["run"], b0["run"], f"{res['delta_bleu']:+.2f}", f"{res['p_bleu']:.3f}",
                         f"{res['delta_chrf']:+.2f}", f"{res['p_chrf']:.3f}"])
    if sig_rows:
        with open(out / "significance.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "baseline_run", "delta_bleu4", "p_bleu4", "delta_chrf", "p_chrf"])
            w.writerows(sig_rows)
        print(f"\nPaired bootstrap vs {args.baseline} ({args.n_boot} resamples; p < 0.05 = significant)")
        for s in sig_rows:
            print(f"  {s[0]:30s} dBLEU {s[2]:>6s} (p={s[3]})  dchrF {s[4]:>6s} (p={s[5]})")
    else:
        print(f"\n[note] no significance test: baseline '{args.baseline}' runs not found for matching seeds")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .theme import HEX, apply_matplotlib
        apply_matplotlib()

        fig, ax = plt.subplots(figsize=(7, 3.2))
        x = np.arange(len(summary))
        ax.bar(x, [s["bleu_mean"] for s in summary], yerr=[0 if np.isnan(s["bleu_std"]) else s["bleu_std"] for s in summary],
               capsize=4, color=[HEX["accent"] if "gated" in s["config"] else HEX["muted"] for s in summary],
               ecolor=HEX["paper_text"], width=0.65, zorder=2)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(x, [s["config"] for s in summary], rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(f"{args.split} BLEU-4")
        ax.set_title("BLEU-4 by configuration (mean, error bar = std over seeds)", fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(out / "bleu_by_config.png", dpi=200)
        gated = [r for r in rows if r["gates"]]
        if gated:
            cues = sorted({c for r in gated for c in r["gates"]})
            fig, ax = plt.subplots(figsize=(7, 3.2))
            names = sorted({r["config"] for r in gated})
            w = 0.8 / max(len(cues), 1)
            for j, c in enumerate(cues):
                vals = [np.mean([r["gates"][c] for r in gated if r["config"] == n and c in r["gates"]] or [np.nan])
                        for n in names]
                ax.bar(np.arange(len(names)) + j * w, vals, w, label=c, color=HEX.get(c, None), zorder=2)
            ax.set_xticks(np.arange(len(names)) + w * (len(cues) - 1) / 2, names, rotation=30, ha="right", fontsize=9)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel("mean gate value")
            ax.set_ylim(0, 1)
            ax.legend(title="cue", fontsize=9)
            ax.set_title("How much each non-manual cue is used (gated fusion)", fontsize=10, loc="left")
            fig.tight_layout()
            fig.savefig(out / "gates_by_cue.png", dpi=200)
        print(f"\nplots and tables in {out}")
    except Exception as e:  # plotting must never block the results
        print(f"[warn] plotting skipped: {e}")


if __name__ == "__main__":
    main()
