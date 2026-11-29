"""Training curves from runs/*/log.csv: (a) greedy dev BLEU-4 per epoch for C0, C4, C5 (3 seeds each);
(b) epoch-mean dev gate values of the three C5 seeds. Every value is read from log.csv."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = Path(sys.argv[1]); out = Path(sys.argv[2])
def log(r):
    rows = list(csv.DictReader(open(runs / r / "log.csv", encoding="utf-8-sig")))
    seen = {}
    for x in rows: seen[int(x["epoch"])] = x          # keep last entry per epoch (resumed runs)
    return [seen[e] for e in sorted(seen)]

INK, MUTED, GRID = "#1f2430", "#5b6170", "#e3e5ea"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.3), gridspec_kw={"wspace": 0.28})
cfg = [("c0_manual", "C0 hands only", "#257de0"), ("c4_all_concat", "C4 concat", "#f47230"),
       ("c5_all_gated", "C5 gated", "#00b894")]
for key, lab, col in cfg:
    for s in (1, 2, 3):
        L = log(f"{key}_seed{s}")
        ep = [int(x["epoch"]) for x in L]; y = [float(x["dev_bleu4"]) for x in L]
        a.plot(ep, y, color=col, lw=1.2, alpha=0.9, label=lab if s == 1 else None)
a.set_xlabel("epoch"); a.set_ylabel("dev BLEU-4 (greedy)")
a.set_title("(a) Dev BLEU-4 during training, 3 seeds each", fontsize=8, loc="left", color=INK)
a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
a.legend(frameon=False, fontsize=7, loc="lower right")

cues = [("gate_U", "upper face U", "#6a4ce2"), ("gate_O", "mouth O", "#ee7fac"), ("gate_H", "head pose H", "#008a17")]
styles = {1: "-", 2: "--", 3: ":"}
for col_key, lab, col in cues:
    for s in (1, 2, 3):
        L = log(f"c5_all_gated_seed{s}")
        ep = [int(x["epoch"]) for x in L]; y = [float(x[col_key]) for x in L]
        b.plot(ep, y, color=col, lw=1.2, ls=styles[s], label=lab if s == 1 else None)
for s in (1, 2, 3):
    b.plot([], [], color=MUTED, lw=1.2, ls=styles[s], label=f"seed {s}")
b.set_xlabel("epoch"); b.set_ylabel("mean gate value (dev)")
b.set_title("(b) C5 gates during training", fontsize=8, loc="left", color=INK)
b.grid(axis="y", color=GRID, lw=0.6); b.set_axisbelow(True); b.set_ylim(0, 0.27)
b.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
