"""ROUGE-L (LCS F1 on whitespace tokens, sentence mean x100, as defined in the Term-I plan) for every run,
and 95% paired-bootstrap confidence intervals (1000 resamples of test sentences, 3-seed mean per resample)
for C4-C0 and C5-C0 on BLEU-4, chrF and ROUGE-L. Reads runs/*/eval_{dev,test}/{hyp,ref,names}.txt only."""
import sys, csv, statistics as st
from pathlib import Path
import numpy as np, sacrebleu
runs = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
L = lambda p: p.read_text(encoding="utf-8").splitlines()
def lcs(a, b):
    if not a or not b: return 0
    prev = [0]*(len(b)+1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b): cur.append(prev[j]+1 if x == y else max(prev[j+1], cur[j]))
        prev = cur
    return prev[-1]
def rouge_sent(h, r):
    h, r = h.split(), r.split(); l = lcs(h, r)
    if l == 0: return 0.0
    P, R = l/len(h), l/len(r); return 2*P*R/(P+R)
names = ["c0_manual","c1_upperface","c2_mouth","c3_headpose","c4_all_concat","c5_all_gated"]
rows = []; per = {}
for d in sorted(runs.glob("c[0-5]_*_seed[0-9]")):
    for split in ("dev","test"):
        e = d/f"eval_{split}"; hyp, ref = L(e/"hyp.txt"), L(e/"ref.txt")
        rs = np.array([rouge_sent(h, r) for h, r in zip(hyp, ref)])*100
        b = sacrebleu.corpus_bleu(hyp, [ref]).score; c = sacrebleu.corpus_chrf(hyp, [ref]).score
        rows.append([d.name, split, f"{b:.2f}", f"{c:.2f}", f"{rs.mean():.2f}"])
        per[(d.name, split)] = (hyp, ref, rs)
with open(out/"rouge_runs.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["run","split","bleu4_check","chrf_check","rougeL"]); w.writerows(rows)
summ = []
for cfg in names:
    for split in ("dev","test"):
        v = [float(r[4]) for r in rows if r[0].startswith(cfg+"_seed") and r[1] == split]
        summ.append([cfg, split, len(v), f"{st.mean(v):.2f}", f"{st.stdev(v):.2f}" if len(v) > 1 else ""])
with open(out/"rouge_summary.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["config","split","n_seeds","rougeL_mean","rougeL_std"]); w.writerows(summ)
# bootstrap CIs
bleu, chrf = sacrebleu.BLEU(), sacrebleu.CHRF()
def stats(hyp, ref):
    return (np.array([bleu._extract_corpus_statistics([h], [[r]])[0] for h, r in zip(hyp, ref)], dtype=float),
            np.array([chrf._extract_corpus_statistics([h], [[r]])[0] for h, r in zip(hyp, ref)], dtype=float))
def score(sb, sc, rs, idx):
    return np.array([bleu._compute_score_from_stats(list(sb[idx].sum(0))).score,
                     chrf._compute_score_from_stats(list(sc[idx].sum(0))).score, rs[idx].mean()])
ci_rows = []
rng = np.random.default_rng(12345)
A = [per[(f"c0_manual_seed{s}", "test")] for s in (1,2,3)]
SA = [stats(h, r) + (rs,) for h, r, rs in A]
N = len(A[0][0]); idxs = [rng.integers(0, N, N) for _ in range(1000)]
for cfg in ("c4_all_concat","c5_all_gated"):
    B = [per[(f"{cfg}_seed{s}", "test")] for s in (1,2,3)]
    SB = [stats(h, r) + (rs,) for h, r, rs in B]
    full = np.arange(N)
    obs = np.mean([score(*x, full) for x in SB], 0) - np.mean([score(*x, full) for x in SA], 0)
    ds = np.array([np.mean([score(*x, i) for x in SB], 0) - np.mean([score(*x, i) for x in SA], 0) for i in idxs])
    lo, hi = np.percentile(ds, 2.5, 0), np.percentile(ds, 97.5, 0)
    for k, m in enumerate(["BLEU-4","chrF","ROUGE-L"]):
        ci_rows.append([f"{cfg} - c0_manual", m, f"{obs[k]:+.2f}", f"{lo[k]:+.2f}", f"{hi[k]:+.2f}"])
with open(out/"ci_95.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["comparison (test, 3-seed mean)","metric","delta","ci95_low","ci95_high"]); w.writerows(ci_rows)
print(open(out/"rouge_summary.csv").read()); print(open(out/"ci_95.csv").read())
