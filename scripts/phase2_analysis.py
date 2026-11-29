"""Results and analysis tables from finished runs (no training; every number is read from runs/ or results/).

  python scripts/gate_timesteps.py --batch_size 64     # once: per-timestep gates -> results/gate_timesteps/
  python scripts/phase2_analysis.py                    # tables + figure
  python scripts/phase2_analysis.py --examples         # also results/examples.md (loads opus-mt-de-en)

Writes in results/:
  runs.csv             one row per run: epochs, best epoch, greedy dev BLEU used for model selection,
                       beam-4 dev and test BLEU-4 / chrF, batch-splitting note
  summary.csv          one row per config: number of seeds, mean and std over seeds (dev and test)
  significance.csv     paired bootstrap on test (1000 resamples): C0 seed 1 vs every config seed 1,
                       seed-matched C0 vs every multi-seed config, and a multi-seed test
                       (resample sentences, average corpus scores over seeds on each side)
  gate_stats.csv       gate statistics per gated run, split, subset, cue; level = timestep or video
  subsets.csv          test BLEU-4 / chrF on the negation and numeral subsets (C0, C4, C5)
  detection_table.csv  landmark detection rates per split (from data_quality_checks.csv)
  fig_gates.png        gate figure
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import sacrebleu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nmslt.metrics import corpus_scores, paired_bootstrap  # noqa: E402
from nmslt.text import NEGATION  # noqa: E402

RUN_RE = re.compile(r"^(?P<cfg>c\d+_[a-z_]+)_seed(?P<seed>\d+)$")
CUES = ["U", "O", "H"]
N_BOOT = 1000
BOOT_SEED = 12345  # same seed as nmslt.metrics.paired_bootstrap


def lines(p: Path) -> list[str]:
    return p.read_text(encoding="utf-8").splitlines()


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def collect_runs(runs_dir: Path) -> list[dict]:
    rows = []
    for d in sorted(runs_dir.iterdir()):
        m = RUN_RE.match(d.name)
        if not m or not (d / "DONE").exists():
            continue  # learning-rate tuning runs (tag suffix) are not part of the results
        log = list(csv.DictReader(open(d / "log.csv", newline="")))
        dev_greedy = [float(r["dev_bleu4"]) for r in log]
        best_i = int(np.argmax(dev_greedy))  # first maximum = the epoch saved as best.pt (strict >)
        meta = read_json(d / "meta.json")
        cfg_txt = (d / "config.yaml").read_text()
        accum = re.search(r"^accum_steps:\s*(\d+)", cfg_txt, re.M)
        note = ""
        if accum and int(accum.group(1)) > 1:
            note = f"batch split in {accum.group(1)} parts all epochs (effective batch 32)"
        for ch in meta.get("accum_steps_changes", []):
            note = (f"batch split in {ch['accum_steps']} parts from epoch {ch['from_epoch']} "
                    f"(effective batch 32); best epoch {best_i + 1} unaffected"
                    if best_i + 1 < ch["from_epoch"] else
                    f"batch split in {ch['accum_steps']} parts from epoch {ch['from_epoch']} (effective batch 32)")
        r = {"run": d.name, "config": m["cfg"], "seed": int(m["seed"]), "dir": d, "epochs": len(log),
             "best_epoch": best_i + 1, "dev_greedy_bleu4": dev_greedy[best_i],
             "code_version": meta.get("code_version", ""), "note": note}
        for split in ("dev", "test"):
            sc = d / f"eval_{split}" / "scores.json"
            if sc.exists():
                s = read_json(sc)
                r[f"{split}_bleu4"], r[f"{split}_chrf"] = s["bleu"], s["chrf"]
                r[f"{split}_scores"] = s
        rows.append(r)
    return rows


def fmt(x, nd=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}")


# ---------------------------------------------------------------- 1. runs + summary
def tables(rows: list[dict], out: Path) -> list[dict]:
    write_csv(out / "runs.csv",
              ["run", "config", "seed", "epochs", "best_epoch", "dev_greedy_bleu4_selection",
               "dev_bleu4", "dev_chrf", "test_bleu4", "test_chrf", "code_version", "note"],
              [[r["run"], r["config"], r["seed"], r["epochs"], r["best_epoch"], fmt(r["dev_greedy_bleu4"]),
                fmt(r.get("dev_bleu4")), fmt(r.get("dev_chrf")), fmt(r.get("test_bleu4")), fmt(r.get("test_chrf")),
                r["code_version"], r["note"]] for r in rows])
    summary = []
    for c in sorted({r["config"] for r in rows}):
        rs = [r for r in rows if r["config"] == c and "test_bleu4" in r]
        s = {"config": c, "n_seeds": len(rs), "seeds": " ".join(str(r["seed"]) for r in rs)}
        for k in ("dev_bleu4", "dev_chrf", "test_bleu4", "test_chrf"):
            x = np.array([r[k] for r in rs])
            s[k + "_mean"] = float(x.mean())
            s[k + "_std"] = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
        summary.append(s)
    hdr = ["config", "n_seeds", "seeds"]
    for k in ("dev_bleu4", "dev_chrf", "test_bleu4", "test_chrf"):
        hdr += [k + "_mean", k + "_std"]
    hdr += ["dev_bleu4_pm", "dev_chrf_pm", "test_bleu4_pm", "test_chrf_pm"]

    def pm(s, k):
        sd = s[k + "_std"]
        return f"{s[k + '_mean']:.2f}" + ("" if np.isnan(sd) else f" ± {sd:.2f}")
    write_csv(out / "summary.csv", hdr,
              [[s["config"], s["n_seeds"], s["seeds"]] +
               [fmt(s[k]) for k in hdr[3:11]] +
               [pm(s, k) for k in ("dev_bleu4", "dev_chrf", "test_bleu4", "test_chrf")] for s in summary])
    return summary


# ---------------------------------------------------------------- 2. significance
def sent_stats(hyps, refs):
    bleu, chrf = sacrebleu.BLEU(), sacrebleu.CHRF()
    h = [x.strip().lower() for x in hyps]
    r = [x.strip().lower() for x in refs]
    sb = np.array([bleu._extract_corpus_statistics([x], [[y]])[0] for x, y in zip(h, r)])
    sc = np.array([chrf._extract_corpus_statistics([x], [[y]])[0] for x, y in zip(h, r)])
    return sb, sc


def multi_seed_bootstrap(sys_a: list[Path], sys_b: list[Path], n: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Paired bootstrap with several seeds per system: each resample draws sentences with replacement;
    on that resample the corpus BLEU/chrF of every seed is computed and averaged per system.
    p = 2 x share of resamples whose delta has the opposite sign of the observed delta (capped at 1),
    the same definition as nmslt.metrics.paired_bootstrap."""
    bleu, chrf = sacrebleu.BLEU(), sacrebleu.CHRF()
    refs = lines(sys_a[0] / "ref.txt")
    names = lines(sys_a[0] / "names.txt")
    for d in sys_a + sys_b:
        assert lines(d / "names.txt") == names and lines(d / "ref.txt") == refs, d
    A = [sent_stats(lines(d / "hyp.txt"), refs) for d in sys_a]
    B = [sent_stats(lines(d / "hyp.txt"), refs) for d in sys_b]

    def score(stats, idx):
        sb, sc = stats
        return (bleu._compute_score_from_stats(list(sb[idx].sum(0))).score,
                chrf._compute_score_from_stats(list(sc[idx].sum(0))).score)

    def delta(idx):
        a = np.mean([score(s, idx) for s in A], axis=0)
        b = np.mean([score(s, idx) for s in B], axis=0)
        return b - a
    N = len(refs)
    obs = delta(np.arange(N))
    rng = np.random.default_rng(seed)
    flips = np.zeros(2)
    for _ in range(n):
        d = delta(rng.integers(0, N, N))
        flips += (np.sign(d) != np.sign(obs)) | (obs == 0)
    p = np.minimum(1.0, 2 * flips / n)
    return {"delta_bleu": float(obs[0]), "p_bleu": float(p[0]), "delta_chrf": float(obs[1]), "p_chrf": float(p[1])}


def significance(rows: list[dict], out: Path) -> list[list]:
    by = {(r["config"], r["seed"]): r for r in rows if "test_bleu4" in r}
    base = "c0_manual"
    res = []

    def add(kind, a_runs, b_runs, r):
        res.append([kind, "test", " ".join(x["run"] for x in a_runs), " ".join(x["run"] for x in b_runs),
                    len(b_runs), f"{r['delta_bleu']:+.2f}", f"{r['p_bleu']:.3f}",
                    f"{r['delta_chrf']:+.2f}", f"{r['p_chrf']:.3f}", N_BOOT,
                    "yes" if r["p_bleu"] < 0.05 else "no", "yes" if r["p_chrf"] < 0.05 else "no"])
    configs = sorted({c for c, _ in by if c != base})
    a1 = by[(base, 1)]
    for c in configs:  # seed 1 vs seed 1
        if (c, 1) in by:
            b = by[(c, 1)]
            add("seed1_vs_seed1", [a1], [b],
                paired_bootstrap(lines(a1["dir"] / "eval_test" / "hyp.txt"), lines(b["dir"] / "eval_test" / "hyp.txt"),
                                 lines(b["dir"] / "eval_test" / "ref.txt"), n=N_BOOT))
    for c in configs:  # multi-seed configs
        seeds = sorted(s for cc, s in by if cc == c)
        if len(seeds) < 2:
            continue
        for s in seeds:
            if s != 1 and (base, s) in by:
                a, b = by[(base, s)], by[(c, s)]
                add("seed_matched", [a], [b],
                    paired_bootstrap(lines(a["dir"] / "eval_test" / "hyp.txt"),
                                     lines(b["dir"] / "eval_test" / "hyp.txt"),
                                     lines(b["dir"] / "eval_test" / "ref.txt"), n=N_BOOT))
        common = [s for s in seeds if (base, s) in by]
        A, B = [by[(base, s)] for s in common], [by[(c, s)] for s in common]
        add(f"multi_seed_mean_{len(common)}", A, B,
            multi_seed_bootstrap([x["dir"] / "eval_test" for x in A], [x["dir"] / "eval_test" for x in B]))
    write_csv(out / "significance.csv",
              ["comparison", "split", "baseline_runs", "system_runs", "n_seeds", "delta_bleu4", "p_bleu4",
               "delta_chrf", "p_chrf", "n_boot", "significant_bleu4_p<0.05", "significant_chrf_p<0.05"], res)
    return res


# ---------------------------------------------------------------- 3. gates
def subset_names(data: Path) -> dict[str, set[str]]:
    return {s: {l.strip() for l in (data / "subsets" / f"{s}.txt").read_text(encoding="utf-8").splitlines() if l.strip()}
            for s in ("negation", "numeral")}


def stats_of(x: np.ndarray) -> list:
    return [len(x), f"{x.mean():.3g}", f"{np.median(x):.3g}", f"{np.percentile(x, 95):.3g}",
            f"{100 * (x > 0.1).mean():.2f}", f"{x.max():.3g}"]


def gate_stats(rows: list[dict], out: Path, data: Path) -> list[list]:
    subs = subset_names(data)
    res = []
    for r in rows:
        for split in ("dev", "test"):
            npz = out / "gate_timesteps" / f"{r['run']}_{split}.npz"
            gj = r["dir"] / f"eval_{split}" / "gates.json"
            if not npz.exists() or not gj.exists():
                continue
            z = np.load(npz)
            names = list(z["names"])
            per_video = read_json(gj)
            groups = {"all": None}
            if split == "test":
                groups.update(subs)
            for g, keep in groups.items():
                vid_ok = np.array([keep is None or n in keep for n in names])
                for c in CUES:
                    if c not in z.files:
                        continue
                    ts = z[c][vid_ok[z[f"{c}_video_idx"]]]
                    pv = np.array([v[c] for n, v in per_video.items() if keep is None or n in keep])
                    res.append([r["run"], r["config"], r["seed"], split, g, c, "timestep"] + stats_of(ts))
                    res.append([r["run"], r["config"], r["seed"], split, g, c, "video_mean"] + stats_of(pv))
    write_csv(out / "gate_stats.csv",
              ["run", "config", "seed", "split", "subset", "cue", "level", "n", "mean", "median", "p95",
               "pct_timesteps_or_videos_above_0.1", "max"], res)
    return res


def fig_gates(rows: list[dict], gate_rows: list[list], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from nmslt.theme import CUE_LABEL, HEX, apply_matplotlib
    apply_matplotlib()
    plt.rcParams.update({"grid.color": HEX["paper_grid"], "text.color": HEX["paper_text"],
                         "axes.labelcolor": HEX["paper_text"], "xtick.color": HEX["paper_muted"],
                         "ytick.color": HEX["paper_muted"], "axes.edgecolor": HEX["paper_muted"]})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})

    # (a) distribution of per-timestep gates on test, every gated run
    ax = axes[0]
    runs = [r for r in rows if (out / "gate_timesteps" / f"{r['run']}_test.npz").exists()]
    pos, data, cols, labels, ticks = [], [], [], [], []
    x = 0
    for r in runs:
        z = np.load(out / "gate_timesteps" / f"{r['run']}_test.npz")
        cues = [c for c in CUES if c in z.files]
        start = x
        for c in cues:
            data.append(np.clip(z[c], 1e-12, 1))
            pos.append(x)
            cols.append(HEX[c])
            x += 1
        ticks.append((start + x - 1) / 2)
        labels.append(f"{r['config'].split('_')[0].upper()}\nseed {r['seed']}")
        x += 0.8
    bp = ax.boxplot(data, positions=pos, widths=0.7, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops={"color": HEX["paper_text"], "linewidth": 1.4})
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c)
        patch.set_edgecolor(c)
        patch.set_alpha(0.85)
    for k in ("whiskers", "caps"):
        for i, line in enumerate(bp[k]):
            line.set_color(cols[i // 2])
    ax.axhline(0.1, color=HEX["paper_muted"], linestyle="--", linewidth=1)
    ax.text(pos[-1] + 0.5, 0.1, " 0.1", va="center", fontsize=8, color=HEX["paper_muted"])
    ax.set_yscale("log")
    ax.set_ylim(1e-11, 1.5)
    ax.set_xticks(ticks, labels, fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("gate value per timestep (log scale)")
    ax.set_title("(a) Test: gate values per encoder timestep\nbox = 25–75%, whiskers = 5–95%",
                 loc="left", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=HEX[c]) for c in CUES]
    ax.legend(handles, [CUE_LABEL[c] for c in CUES], loc="upper right", ncol=3, fontsize=8)

    # (b) C5 test mean gate per seed (timestep level): all vs negation vs numeral
    ax = axes[1]
    groups = ["all", "negation", "numeral"]
    markers = {1: "o", 2: "s", 3: "^"}
    w = 0.26
    for j, c in enumerate(CUES):
        for g_i, g in enumerate(groups):
            for r in gate_rows:
                if r[1] == "c5_all_gated" and r[3] == "test" and r[4] == g and r[5] == c and r[6] == "timestep":
                    ax.scatter(g_i + (j - 1) * w, float(r[8]), color=HEX[c], marker=markers.get(r[2], "o"),
                               s=34, zorder=3, edgecolor=HEX["paper_text"], linewidth=0.5)
    n_sub = {g: next(r[7] for r in gate_rows if r[1] == "c5_all_gated" and r[3] == "test" and r[4] == g
                     and r[6] == "video_mean") for g in groups}
    ax.axhline(0.1, color=HEX["paper_muted"], linestyle="--", linewidth=1)
    ax.set_yscale("log")
    ax.set_ylim(1e-11, 1.5)
    ax.set_xlim(-0.6, 2.6)
    ax.set_xticks(np.arange(3), [f"{g}\n(n = {n_sub[g]} sentences)" for g in groups], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("mean gate value (log scale)")
    ax.set_title("(b) C5 test: mean gate by sentence subset\none marker per seed", loc="left", fontsize=10)
    cue_h = [plt.Line2D([], [], color=HEX[c], marker="o", linestyle="", markersize=6) for c in CUES]
    seed_h = [plt.Line2D([], [], color=HEX["paper_muted"], marker=m, linestyle="", markersize=6)
              for m in markers.values()]
    ax.legend(cue_h + seed_h, [CUE_LABEL[c] for c in CUES] + [f"seed {s}" for s in markers],
              fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig_gates.png", dpi=200, facecolor=HEX["paper_bg"])
    print(f"wrote {(out / 'fig_gates.png').relative_to(ROOT)}")


# ---------------------------------------------------------------- 4. subsets
def subsets(rows: list[dict], out: Path, data: Path) -> None:
    subs = subset_names(data)
    res = []
    keep_cfg = ("c0_manual", "c4_all_concat", "c5_all_gated")
    for r in rows:
        if r["config"] not in keep_cfg or "test_scores" not in r:
            continue
        d = r["dir"] / "eval_test"
        names, hyps, refs = lines(d / "names.txt"), lines(d / "hyp.txt"), lines(d / "ref.txt")
        for s in ("negation", "numeral"):
            sc = r["test_scores"][f"subset_{s}"]
            extra = ""
            if s == "negation":  # how many outputs contain any negation word
                idx = [i for i, n in enumerate(names) if n in subs[s]]
                hit = sum(bool(NEGATION & set(hyps[i].lower().split())) for i in idx)
                extra = f"{hit}/{len(idx)}"
            res.append([r["run"], r["config"], r["seed"], s, sc["n"], fmt(sc["bleu"]), fmt(sc["chrf"]), extra])
    for c in keep_cfg:  # mean over seeds
        for s in ("negation", "numeral"):
            v = [x for x in res if x[1] == c and x[3] == s and isinstance(x[2], int)]
            if len(v) > 1:
                b, ch = np.array([float(x[5]) for x in v]), np.array([float(x[6]) for x in v])
                res.append([f"{c} (mean of {len(v)} seeds)", c, "mean", s, v[0][4],
                            f"{b.mean():.2f} ± {b.std(ddof=1):.2f}", f"{ch.mean():.2f} ± {ch.std(ddof=1):.2f}", ""])
    write_csv(out / "subsets.csv", ["run", "config", "seed", "subset", "n_sentences", "bleu4", "chrf",
                                    "outputs_with_negation_word"], res)


# ---------------------------------------------------------------- 5. detection
def detection(out: Path) -> None:
    res = {}
    with open(out / "data_quality_checks.csv", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            m = re.match(r"Detection rate: (.+)", row["Check Name"])
            if m:
                for split, v in re.findall(r"(train|dev|test) ([\d.]+)%", row["Actual Finding"]):
                    res.setdefault(split, {})[m.group(1)] = v
                checked = row["Checked At"]
    parts = ["left hand", "right hand", "face", "pose"]
    write_csv(out / "detection_table.csv",
              ["split"] + [f"{p.replace(' ', '_')}_pct" for p in parts] + ["source"],
              [[s] + [res[s][p] for p in parts] + [f"results/data_quality_checks.csv DQ-14..17 ({checked})"]
               for s in ("train", "dev", "test")])


# ---------------------------------------------------------------- 6. examples
def examples(rows: list[dict], out: Path, data: Path) -> None:
    by = {(r["config"], r["seed"]): r for r in rows}
    a, b = by[("c0_manual", 1)]["dir"] / "eval_test", by[("c5_all_gated", 1)]["dir"] / "eval_test"
    names, refs = lines(a / "names.txt"), lines(a / "ref.txt")
    h0, h5 = lines(a / "hyp.txt"), lines(b / "hyp.txt")
    assert lines(b / "names.txt") == names
    chrf = lambda h, r: sacrebleu.sentence_chrf(h.lower(), [r.lower()]).score  # noqa: E731
    c0 = np.array([chrf(h, r) for h, r in zip(h0, refs)])
    c5 = np.array([chrf(h, r) for h, r in zip(h5, refs)])
    ok = np.array([bool(6 <= len(r.split()) <= 16 and h0[i].strip() and h5[i].strip())
                   for i, r in enumerate(refs)], dtype=bool)
    neg = subset_names(data)["negation"]
    d = c5 - c0
    order = np.argsort(-d)
    win = [i for i in order if ok[i] and names[i] not in neg][:2]
    lose = [i for i in order[::-1] if ok[i] and names[i] not in neg][:2]
    neg_idx = sorted([i for i, n in enumerate(names) if n in neg], key=lambda i: -(c0[i] + c5[i]))[:2]

    from nmslt.english import get_translator
    tr = get_translator()
    picked = win + lose + neg_idx
    texts = [t for i in picked for t in (refs[i], h0[i], h5[i])]
    en = tr(texts) if tr else [""] * len(texts)
    en_of = dict(zip(texts, en))

    md = ["# Qualitative examples (test set, C0 seed 1 vs C5 seed 1)", "",
          "All German sentences are copied from `runs/c0_manual_seed1/eval_test/` and "
          "`runs/c5_all_gated_seed1/eval_test/` (beam 4, lower-case as in PHOENIX-2014-T). "
          "English lines are an **automatic translation** of the German by Helsinki-NLP/opus-mt-de-en "
          "(display only; they can add their own errors). Scores are sentence-level chrF.", "",
          "**Selection rule (fixed before reading the sentences):** among test sentences with 6–16 reference words "
          "and non-empty outputs, outside the negation subset: the 2 with the largest chrF gain of C5 over C0 and "
          "the 2 with the largest loss. Negation: the 2 sentences of the 9-sentence negation subset with the highest "
          "average chrF of the two systems (the most readable ones).", ""]
    sections = [("C5 better than C0", win), ("C0 better than C5", lose), ("Negation", neg_idx)]
    k = 1
    for title, idx in sections:
        md += [f"## {title}", ""]
        for i in idx:
            md += [f"### Example {k}: `{names[i]}`", "",
                   "| | German | English (automatic) |", "|---|---|---|",
                   f"| Reference | {refs[i]} | {en_of.get(refs[i], '')} |",
                   f"| C0 (hands only) — chrF {c0[i]:.1f} | {h0[i]} | {en_of.get(h0[i], '')} |",
                   f"| C5 (all cues, gated) — chrF {c5[i]:.1f} | {h5[i]} | {en_of.get(h5[i], '')} |", ""]
            k += 1
    md += ["## Negation words in all 9 negation-subset sentences", "",
           "| Video | Reference | C0 has negation word | C5 has negation word |", "|---|---|---|---|"]
    for i, n in enumerate(names):
        if n in neg:
            has = lambda h: "yes" if NEGATION & set(h.lower().split()) else "no"  # noqa: E731
            md.append(f"| `{n}` | {refs[i]} | {has(h0[i])} | {has(h5[i])} |")
    if tr is None:
        md += ["", "_English model could not be loaded; English columns are empty._"]
    (out / "examples.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {(out / 'examples.md').relative_to(ROOT)}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--skip_significance", action="store_true")
    args = ap.parse_args(argv)
    out, data = Path(args.out), Path(args.data)
    rows = collect_runs(Path(args.runs))
    tables(rows, out)
    if not args.skip_significance:
        significance(rows, out)
    g = gate_stats(rows, out, data)
    fig_gates(rows, g, out)
    subsets(rows, out, data)
    detection(out)
    if args.examples:
        examples(rows, out, data)


if __name__ == "__main__":
    main()
