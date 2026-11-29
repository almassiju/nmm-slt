Superseded: the final Term II paper (paper/term2_final/) already covers these points.

# Term I paper vs. what was actually done: changes for the Term II paper

Checked on 29 Nov 2026 against `F459_TermI_Team_06.pdf` (the Term I proposal, 5 pages). The LaTeX source was not
available, so this file lists every place that must change and gives replacement text. Every number comes from a
project file, named in the last column. Nothing was tuned on test.

Ready-to-paste LaTeX tables and paragraphs are in `results/paper_snippets.tex`. Section C below adds the two
paragraphs that file does not have.

## A. Mismatch table

| # | Where in the Term I paper | Paper says | What was done / file says | Source file |
|---|---|---|---|---|
| 1 | Abstract; §1 contribution 2; §4 "Conditions" | every configuration trained with seeds 1, 2 and 3 (18 core runs) | C0, C4 and C5 have 3 seeds; C1, C2 and C3 have 1 seed each: 12 core runs | `results/summary.csv` (column `n_seeds`) |
| 2 | §4 "Conditions" | learning rate 5×10⁻⁴ | 1×10⁻³, chosen on dev with C0 seed 1 (dev greedy BLEU-4: 1e-4 → 11.12, 5e-4 → 11.95, 1e-3 → 12.63) | `configs/base.yaml`; `results/runs.csv` (lr rows) |
| 3 | §3(a), Fig. 1, §3(c) | 25 fps input; T′ = T/2 | landmarks extracted from every 2nd frame (12.5 fps); the encoder stride 2 then gives one step per 4 original frames. Videos longer than 400 sampled frames are uniformly subsampled | `README.md` §5 (`--stride 2`); `configs/base.yaml` (`max_frames: 400`) |
| 4 | §4 "Compute"; feasibility report | campus GPU or free Colab; ≤1 GPU-hour per run, about 18 GPU-hours | all runs on one 8 GB CPU-only laptop, about 4–20 min per epoch; C5 seeds 2 and 3 used 2 × 16 gradient accumulation (same update as batch 32) | `results/RESULTS_SUMMARY.md` §6; `configs/c5.yaml` |
| 5 | §4 "Compute" | about 12 M parameters | 10.1 M (C0), 14.9 M (C4), 15.4 M (C5) | counted from `runs/<run>/best.pt` |
| 6 | §4 "Compute" | 4 processes at 20 frames/s, 3.3 h; about 1 GB stored | 3 worker processes (an earlier attempt ran out of memory); the cached model streams take 0.62 GB. Extraction speed was not recorded | `results/training_summary.txt` (E-003, E-004); size of `data/cache` |
| 7 | §4 "Dataset" (week-1 gate) | 100 **hand-inspected** frames; a failing cue is excluded after 2× upsampling | The 100-frame visual check has **not** been done by team members yet (DQ-18). Face detection 96.4 % on dev (passes ≥ 90 %); hands scored 74 % in the check (fails 90 %) but were kept, because M is the baseline input of every configuration; no upsampling run was made. Reported as a limitation | `results/gate_decision.md`; `results/data_quality_checks.csv` DQ-18 |
| 8 | §1 contribution 3; §4 optional configs | gated fusion compared with an undecoupled whole-face stream (C9) and cue pairs (C6–C8), non-manual only (C10) "if time allows" | not run (configs exist in `configs/`), so the Procrustes decoupling is untested | `README.md` config table ("optional (not run)") |
| 9 | §4 "Controls" | test evaluated once, after all choices were fixed on dev | each run was decoded on test once. C4 seeds 2 and 3 were added after C4 seed 1's dev and test scores had been seen. No other choice (hyperparameters, checkpoints, demo videos) was made using test scores | `results/RESULTS_SUMMARY.md` §1 |
| 10 | §4 "Limitations" | subset results reported with bootstrap intervals | subset results are mean ± std over seeds; no bootstrap interval or test was computed for the subsets | `results/subsets.csv` |
| 11 | §4 "Conditions" | early stopping on dev BLEU-4 | early stopping and checkpoint choice use **greedy** dev BLEU-4; reported scores use beam 4 | `nmslt/train.py`; `README.md` notes on runs |
| 12 | Table 1 caption | "Our study is planned, not completed" | completed (core set) | — |
| 13 | Table 2 schedule | test evaluation week of 20 Nov | core set evaluated by 19 Nov; C4 seeds 2–3 finished 29 Nov | `results/test_backup_2026-11-19/`; `results/runs.csv` |
| 14 | §4 "Hypotheses" | H1–H4 | outcomes in section B | `results/significance.csv`, `results/subsets.csv` |
| 15 | not in the paper | — | padding effect in the encoder: batch-dependent outputs (corpus BLEU-4 changes ≤ 0.26 on dev) | `results/padding_check_dev.txt` |

**Unchanged and correct** (checked against the code): 7,096 / 519 / 642 sentences (`data/text/*.tsv`); vocabulary
2,887 words + 4 special tokens = 2,891 entries (`data/text/vocab.json`); M = 42 hand + 6 arm points with velocities,
U = 60 upper-face points, O = 40 lip points, H = yaw, pitch, roll + translation (`nmslt/partition.py`,
`nmslt/data.py`); d = 256, encoder layers 4 (M) / 1 (cues), temporal 2, decoder 3, kernel 5, cue dropout 0.2,
label smoothing 0.1, dropout 0.1, batch 32, beam 4 (`configs/base.yaml`); gate g = σ(wᵀ[m; a] + b) with residual
form (`nmslt/model.py`); sacreBLEU BLEU-4 and chrF, lowercased; paired bootstrap with 1,000 samples
(`results/significance.csv`).

## B. Hypotheses: outcome

| Hypothesis (Term I) | Outcome | Evidence (test) | Source |
|---|---|---|---|
| H1: all cues beat M | **Supported for C4 (concatenation), not for C5 (gated).** C4 +1.46 BLEU-4, +1.58 chrF, p < 0.001 (3 seeds); C5 −0.07 BLEU-4, p = 0.840 | `results/significance.csv` (multi_seed_mean_3) |
| H2: O gives the largest single-cue gain | **Not supported.** C2 (mouth) −0.31 BLEU-4 vs C0 seed 1, p = 0.542; no single cue differs significantly from C0 (1 seed each, gated) | `results/significance.csv` (seed1_vs_seed1) |
| H3: H helps most on the negation subset | **Not testable.** The negation subset has 9 sentences; BLEU-4 is below 6 for every model; C3 has one seed | `results/subsets.csv` |
| H4: gating beats concatenation; decoupling beats whole face | **Gating: rejected** (C4 14.56 ± 0.50 vs C5 13.04 ± 0.32 test BLEU-4; the gates closed, ≤ 0.87 % of timesteps above 0.1). **Decoupling: not tested** (C9 not run) | `results/summary.csv`; `results/gate_stats.csv` |

## C. LaTeX to add (beyond `results/paper_snippets.tex`)

### C1. Changes from the proposal (put in the Experimental setup section)

```latex
\paragraph{Changes from the proposal.}
All runs were trained on a single 8\,GB CPU-only laptop, not on a GPU. This limited the core set to
12 runs: three seeds for C0, C4 and C5 and one seed for C1--C3. The learning rate was tuned on dev with
C0 seed~1 and set to $10^{-3}$ (dev greedy BLEU-4: 11.12, 11.95 and 12.63 for $10^{-4}$, $5\times10^{-4}$
and $10^{-3}$). Landmarks were extracted from every second frame (12.5\,fps), and checkpoints were selected
by greedy dev BLEU-4. C4 seeds 2 and 3 were added after C4 seed~1's dev and test scores had been seen; no
other choice (hyperparameters, checkpoints, demo videos) was made using test scores. The optional
configurations C6--C10, including the undecoupled whole-face stream, were not run.
```
Sources: `results/summary.csv`, `configs/base.yaml`, `results/runs.csv`, `README.md`.

### C2. Hypotheses (put in the Results or Discussion section)

```latex
\paragraph{Hypotheses.}
H1 holds only for concatenation: C4 improves on C0 by $+1.46$ BLEU-4 and $+1.58$ chrF
(three seeds, paired bootstrap, $p<0.001$), while the gated C5 does not ($-0.07$ BLEU-4, $p=0.840$).
H2 is not supported: no single cue changes BLEU-4 significantly (one seed each; mouth $-0.31$, $p=0.542$).
H3 cannot be tested, since the negation subset has only nine test sentences. H4 is rejected for the
fusion: concatenation outperforms gating (14.56 vs.\ 13.04 test BLEU-4), because the gates close during
training and stay above 0.1 on at most 0.87\,\% of timesteps. Whether decoupling head pose helps was
not tested.
```
Sources: `results/significance.csv`, `results/subsets.csv`, `results/summary.csv`, `results/gate_stats.csv`.

### C3. Week-1 gate sentence (replace "100 hand-inspected frames")

Use one of these, depending on whether the team does the visual check before submission:

- **If two team members check the 100 frames** (`data/gate/dev/checklist_blank.csv`), rerun
  `python -m nmslt.gate --split dev --decide` and use the new percentages from `results/gate_decision.md`:
  ```latex
  Two team members inspected 100 random dev frames: <U>\,\% of upper-face, <O>\,\% of mouth and
  <M>\,\% of hand landmarks were placed correctly; the face mesh was detected in 96.4\,\% of dev frames.
  ```
- **If not:**
  ```latex
  The face mesh was detected in 96.4\,\% of dev frames, above the 90\,\% threshold. The planned visual
  check of 100 frames by two team members was not completed and is left as a limitation.
  ```
Source: `results/gate_decision.md`, `results/detection_table.csv`.
