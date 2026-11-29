# Where every result number in the paper comes from (nmm-slt project)

| Paper location | Numbers | Source file |
|---|---|---|
| Abstract, Table 2, Conclusion | all dev/test BLEU-4 and chrF, mean ± std | results/summary.csv |
| Sec. 5 Main result | +1.46 / +1.58, p<0.001; +0.89 p=0.120, +1.59 p=0.004, +1.88 p<0.001; C5 −0.07 p=0.840, −0.49 p=0.112; C1–C3 −0.91/−0.31/−0.23, p≥0.076 | results/significance.csv |
| Sec. 5 Main result | C0 test spread 12.72–13.35; all C4 seeds above all C0 seeds | results/runs.csv |
| Table 3, Sec. 5 Gate values | gate statistics, 16,396 timesteps, 0.87 %, 0.0162/0.0170/0.0172 | results/gate_stats.csv |
| Sec. 5 Gate values | epoch-mean gates 0.07–0.25 at epoch 1, <0.02 by epoch 5, ≤0.041 after | runs/c5_all_gated_seed{1,2,3}/log.csv (gate_U/O/H columns) |
| Figure 3 | dev BLEU-4 and gate values per epoch | runs/{c0_manual,c4_all_concat,c5_all_gated}_seed{1,2,3}/log.csv via make_fig_training.py |
| Table 3 Test ROUGE-L; abstract and Sec. 5 ROUGE-L and all 95 % intervals | ROUGE-L means ± std; CIs for C4−C0 and C5−C0 | extra_results/rouge_summary.csv, extra_results/ci_95.csv, made by rouge_ci.py from runs/*/eval_test (BLEU/chrF recomputed there match runs.csv exactly: extra_results/rouge_runs.csv) |
| Sec. 5 Subsets | numeral and negation BLEU-4/chrF, n=97 and n=9, per-seed gains 2.6–4.1 | results/subsets.csv |
| Sec. 5 Landmark quality | detection rates | results/detection_table.csv (from data_quality_checks.csv DQ-14..17) |
| Sec. 5 Landmark quality | states that the 100-frame visual check was NOT done (gate_decision.md numbers are not used) | team confirmation |
| Table 4 | German outputs | runs/{c0_manual,c4_all_concat,c5_all_gated}_seed1/eval_test/hyp.txt, line 61 |
| Table 4 | English lines (automatic, opus-mt-de-en) | results/examples.md, Example 1 |
| Sec. 4 Training | LR tuning 11.12 / 11.95 / 12.63 | configs/base.yaml comment; runs/c0_manual_seed1_lr*/ |
| Sec. 4 Training | 9.4 M–14.7 M parameters, CPU | runs/*/meta.json (9,373,259 … 14,661,710) |
| Sec. 4 Training | median 4.5–18.5 min per epoch | runs/*/log.csv (minutes column, median per run) |
| Sec. 4 Dataset | 8,257 videos extracted | results/training_errors.csv E-003 |
| Sec. 6 Limitations | padding leak 48–62 %, ≤0.26 BLEU-4 | results/padding_check_dev.txt |
| Sec. 6 Limitations | batch split C5 seeds 2/3; resumed runs | results/runs.csv notes; configs/c5.yaml; results/RESULTS_SUMMARY.md §6 |

Parameter count: meta.json counts unique trainable parameters (9.37 M for C0 to 14.66 M for C5). The input word
embedding and output layer share weights (tied), so they are counted once. A count of 10.1–15.4 M is about 0.74 M
higher, which is the size of the tied embedding matrix (about 2,891 words x 256) counted twice.

Added reference: Tiedemann & Thottingal, OPUS-MT, EAMT 2020, pp. 479–480 (aclanthology.org/2020.eamt-1.61).
EAMT is ranked C on the ICORE portal (CORE2023; check the ICORE2026 entry). It is cited only as the tool used
for English display, not as related work.
