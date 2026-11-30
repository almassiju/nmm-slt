# Non-Manual Markers in Sign Language Translation (BITS F459, Team 06)

**Incorporating Non-Manual Markers into Sign Language Translation: A Multimodal Deep Learning Approach**

This repository is the complete, end-to-end implementation:

| Stage | What runs | Code |
|---|---|---|
| 1 | MediaPipe Holistic Landmarker on every PHOENIX-2014-T frame | `nmslt/extract.py` |
| 2 | German sentences, vocabulary, frozen test subsets | `nmslt/text.py` |
| 3 | Data-quality gate (go/no-go per cue) | `nmslt/gate.py` |
| 4 | Normalisation, head-pose separation (Procrustes), cue streams M/U/O/H | `nmslt/partition.py` |
| 5 | Training (baseline, concatenation, proposed gated fusion) | `nmslt/train.py`, `nmslt/model.py` |
| 6 | Beam-search translation + BLEU-4/chrF (sacreBLEU) | `nmslt/evaluate.py` |
| 7 | Results tables, paired bootstrap, plots | `nmslt/stats.py` |
| 8 | Demo: translation + gate plot per video; live demo window; webcam | `nmslt/demo.py`, `nmslt/live_demo.py` |

Everything is free: Python, PyTorch, MediaPipe (Apache 2.0), sacreBLEU (Apache 2.0), and the
RWTH-PHOENIX-Weather-2014T dataset (CC BY-NC-SA 3.0, non-commercial research).

**Paper:** [`paper/term2_final/F459_TermII_Team_06.pdf`](paper/term2_final/F459_TermII_Team_06.pdf)
(LaTeX source and figure scripts in the same folder; `NUMBER_SOURCES.md` there lists the file behind every number).

## Reproduce Table 3 of the paper (one command, about 30 s, no dataset or GPU needed)

```bash
git clone https://github.com/almassiju/nmm-slt.git
cd nmm-slt
python -m venv .venv
.venv\Scripts\Activate.ps1            # Windows;  macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt       # for this step alone, "pip install numpy sacrebleu==2.6.0" is enough
python scripts/reproduce_table3.py
git status results/                   # "nothing to commit": every number was reproduced exactly
```

`scripts/reproduce_table3.py` reads only the files committed in `runs/` (each run's `config.yaml`, `log.csv`,
`meta.json`, and the beam-4 outputs and references in `eval_dev/` and `eval_test/`) and rewrites
`results/summary.csv`, `results/significance.csv` and `results/runs.csv` (via `scripts/phase2_analysis.py`), and
`results/rouge_summary.csv`, `results/ci_95.csv` and `results/rouge_runs.csv` (via `scripts/rouge_ci.py`). It then prints
the table below. The full pipeline that produced `runs/` (download, landmark extraction, training, test decoding)
is in sections 4–10; the trained weights are in the GitHub release (see *Trained weights*).

**Table 3** (RWTH-PHOENIX-Weather-2014T, beam 4, sacreBLEU, lowercased; mean ± sample std over seeds).
Sources: `results/summary.csv` (BLEU-4, chrF) and `results/rouge_summary.csv` (ROUGE-L).

| Config | Cues | Fusion | Seeds | Dev BLEU-4 | Dev chrF | Test BLEU-4 | Test chrF | Test ROUGE-L |
|---|---|---|---|---|---|---|---|---|
| C0 | M | – | 3 | 12.79 ± 0.80 | 35.35 ± 0.66 | 13.11 ± 0.34 | 35.80 ± 0.36 | 31.45 ± 0.38 |
| C1 | M+U | gated | 1 | 13.25 | 35.82 | 12.43 | 35.39 | 30.17 |
| C2 | M+O | gated | 1 | 12.61 | 35.47 | 13.03 | 35.99 | 31.45 |
| C3 | M+H | gated | 1 | 12.74 | 35.36 | 13.12 | 35.82 | 30.98 |
| **C4** | M+U+O+H | concat | 3 | **14.03 ± 0.61** | **36.95 ± 0.51** | **14.56 ± 0.50** | **37.38 ± 0.39** | **33.59 ± 0.73** |
| C5 | M+U+O+H | gated (proposed) | 3 | 13.11 ± 0.60 | 35.21 ± 0.65 | 13.04 ± 0.32 | 35.31 ± 0.50 | 31.08 ± 0.69 |

M: hands and arms; U: upper face; O: mouth; H: head pose. Full write-up:
[`results/RESULTS_SUMMARY.md`](results/RESULTS_SUMMARY.md).

**Main findings.**
- **Non-manual cues help when simply concatenated.** C4 beats the hands-only baseline C0 on test by +1.46 BLEU-4
  (95 % interval +0.75 to +2.16), +1.58 chrF (+1.02 to +2.19) and +2.15 ROUGE-L (+1.30 to +3.05), averaged over
  3 seeds (paired bootstrap, 1000 resamples; p < 0.001 for BLEU-4 and chrF; `results/ci_95.csv`,
  `results/significance.csv`).
- **The proposed gated fusion (C5) does not help** (−0.07 BLEU-4, 95 % interval −0.70 to +0.55, p = 0.840). Its gates
  close early in training: no cue gate is above 0.1 on more than 0.87 % of timesteps (`results/gate_stats.csv`,
  `results/fig_gates.png`).
- **The face cues carry useful signal.** C4 uses the same face streams as C5, so the gating is the likely problem.
  Face landmarks are detected in about 96 % of frames (`results/detection_table.csv`).

## Team 06

- Almas S
- Abhishek Baburajan
- Mohammed Zeshan Subair

All three members worked jointly on every stage of the project: data and landmark extraction, model and training,
evaluation and analysis, the demo, and the report.

## Trained weights

The checkpoints (`best.pt`, the epoch with the best greedy dev BLEU-4) of C0, C4 and C5, seeds 1–3, are attached to
GitHub release **v1.0** as `nmm-slt_weights_v1.0.zip` (458.5 MB; SHA-256
`ae41aa8300242c128a052c970c54f49d31bb591afc0d2b5d3b65ac83844c0c88`). They are not in git because of their size.
Unzip it in the repository root; it restores `runs/<run>/best.pt` next to the committed run files:
```bash
gh release download v1.0 --repo almassiju/nmm-slt     # or download the zip from the Releases page
python -c "import zipfile; zipfile.ZipFile('nmm-slt_weights_v1.0.zip').extractall('.')"
```
With the weights, `nmslt.evaluate` and the demos work without retraining (they also need `data/` from steps 4–8).
The weights are derived from RWTH-PHOENIX-Weather-2014T and are shared under the same licence, CC BY-NC-SA 3.0
(non-commercial research only).

---

## 0. Open the project

Put the `nmm-slt` folder on a short path without spaces (we use `E:\nmm-slt`), open it in VS Code and open a
terminal there (**Terminal → New Terminal**). All commands below are run from the `nmm-slt` folder.

## 1. Install Python 3.12

- Windows: install from python.org and tick **"Add python.exe to PATH"**.
- Check: `python --version` (3.11 or 3.12 recommended; 3.10 minimum).

## 2. Create the environment and install packages

Windows (PowerShell):
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt
```
macOS / Linux:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
**NVIDIA GPU (recommended for training):** after the line above, install the CUDA build of PyTorch
using the command shown at https://pytorch.org/get-started/locally/ (pick Pip + your CUDA version), e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu124`.
In VS Code, select the interpreter: `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.

## 3. Check the setup and run the tests (5–10 minutes)

```bash
python scripts/download_model.py      # MediaPipe holistic_landmarker.task -> models/
python scripts/check_setup.py         # every line should say [ok]
python -m pytest -q                   # 15 unit tests (T-03 ... T-11, report checks, gradient accumulation)
python scripts/smoke_test.py          # full pipeline on SYNTHETIC data
```
The smoke test must end with `SMOKE TEST PASSED`. It runs every step except MediaPipe on a tiny
synthetic dataset, so you know the code works on your machine before the real data arrives.
If `download_model.py` is blocked, open the URL printed in that file in a browser and save the
file as `models/holistic_landmarker.task`.

Optional, 10-15 min on CPU: `python scripts/synthetic_experiment.py` trains C0 (hands only) and C5 (hands +
face, gated) on synthetic data where one word is visible only in the face. C5 should clearly beat C0, and the
gate of the uninformative mouth stream should end lowest. This would show the code can use non-manual information
when it exists; it says nothing about real sign language. Note: no result of this experiment is saved in the
repository yet, so do not quote it until it has been run and its output kept.

## 4. Get the dataset

Source: https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/ (free, no registration,
CC BY-NC-SA 3.0). The archive is 39 GB; download it in a browser or with `curl`, which resumes if the
connection drops (run the same command again):
```bash
curl -L -C - -o datasets/phoenix-2014-T.v3.tar.gz https://www-i6.informatik.rwth-aachen.de/ftp/pub/rwth-phoenix/2016/phoenix-2014-T.v3.tar.gz
```
We keep it in `datasets/` inside the project (git-ignored). Until the download finishes,
`python scripts/smoke_test.py` runs the whole pipeline on synthetic data.

Two ways to use it:

- **A. Unpack it (faster, parallel).** Needs roughly another 40–60 GB (estimate).
  Windows: 7-Zip → *Extract here* twice (.gz then .tar). macOS/Linux: `tar -xzf phoenix-2014-T.v3.tar.gz`.
- **B. Do not unpack.** `extract.py --archive` reads frames straight from the .tar.gz
  (single process, slower, no extra disk).

## 5. Extract landmarks (Stage 1)

First a 3-video test to measure speed:
```bash
python -m nmslt.extract --frames_root datasets/PHOENIX-2014-T-release-v3 --splits dev --max_videos 3 --workers 1
```
It prints frames/second. Then dev first (for the gate), then everything:
```bash
python -m nmslt.extract --frames_root datasets/PHOENIX-2014-T-release-v3 --splits dev --workers 4
python -m nmslt.extract --frames_root datasets/PHOENIX-2014-T-release-v3 --splits train test --workers 4
```
Archive mode (no unpacking; also copies the annotation CSVs to `data/annotations/`):
```bash
python -m nmslt.extract --archive datasets/phoenix-2014-T.v3.tar.gz --splits dev
python -m nmslt.extract --archive datasets/phoenix-2014-T.v3.tar.gz --splits train test
```
Defaults: every 2nd frame (`--stride 2`, 12.5 fps). Re-running skips videos already done.
Output: `data/raw/<split>/<video>.npz`, sample frames in `data/samples/`.

## 6. Text, vocabulary, frozen subsets (Stage 2)

```bash
python -m nmslt.text --annotations datasets/PHOENIX-2014-T-release-v3     # folder mode: searches for *.corpus.csv
python -m nmslt.text --annotations data/annotations                          # archive mode
```
Expect 7,096 / 519 / 642 sentences and about 2,887 word types. Do not change `data/subsets/` after this step.

## 7. Data-quality gate (Stage 3, go/no-go)

```bash
python -m nmslt.gate --split dev --sample 100
```
Open the images in `data/gate/dev/`, fill `data/gate/dev/checklist.csv` with `y`/`n`, then:
```bash
python -m nmslt.gate --split dev --decide          # writes results/gate_decision.md
```
If face cues fail: re-extract dev with `--upsample 2 --overwrite` and repeat once.

## 8. Build the cue streams (Stage 4)

```bash
python -m nmslt.partition --data data
```
Prints the leakage check, the detection rate per split, and writes `data/cache/`, `data/stats/`.

## 9. Train and evaluate (Stages 5–6)

Tune the learning rate on dev with C0 only (then never change `configs/base.yaml` again):
```bash
python -m nmslt.train --config configs/c0.yaml --seed 1 --lr 1e-4 --tag lr1e-4
python -m nmslt.train --config configs/c0.yaml --seed 1 --lr 5e-4 --tag lr5e-4
python -m nmslt.train --config configs/c0.yaml --seed 1 --lr 1e-3 --tag lr1e-3
```
Put the best `lr` in `configs/base.yaml`. Then run the 1-week core set (10 runs; finished runs are skipped,
interrupted runs resume):
```bash
bash scripts/run_core.sh                                          # macOS / Linux
powershell -ExecutionPolicy Bypass -File scripts\run_core.ps1     # Windows
```
Or one run at a time:
```bash
python -m nmslt.train --config configs/c5.yaml --seed 1           # add --resume after a disconnect
python -m nmslt.evaluate --run runs/c5_all_gated_seed1 --split dev
```

| Config | Streams | Fusion | Question |
|---|---|---|---|
| c0 | M | none | manual-only baseline |
| c1 | M+U | gated | upper face |
| c2 | M+O | gated | mouth |
| c3 | M+H | gated | head pose |
| c4 | M+U+O+H | concat | all cues, simple fusion |
| c5 | M+U+O+H | gated | all cues, proposed fusion |
| c6–c10 | see `configs/` | | optional (not run) |

Runs actually trained: C0 and C5 with seeds 1–3, C1–C3 with seed 1, C4 with seeds 1–3. C4 seeds 2 and 3 were
added after C4 seed 1's dev and test scores had been seen. No other choice (hyperparameters, checkpoints, demo
videos) was made using test scores. Notes:
- **Memory.** On the 8 GB laptop C5 needed `accum_steps: 2` (each batch of 32 processed as 2 × 16 with gradients
  added; the same update as batch 32, checked by a unit test). C5 seed 2 used it from epoch 18 on (its best epoch is
  10), seed 3 for all epochs. Each run's `runs/<run>/config.yaml` and `meta.json` record the true setting.
- **Model selection** uses greedy dev BLEU-4 after each epoch (`log.csv`, `DONE`); reported dev and test scores use
  beam 4 (`eval_dev/`, `eval_test/`). These two dev numbers differ.
- After an interruption, `--resume` continues training, but the data shuffle order restarts, so a resumed run is
  not bit-identical to an uninterrupted one (C1 seed 1, C5 seed 2).

## Training report (open in Excel)

Every training run, its checks and an overall verdict are collected in **`results/master_training_report.csv`**
(one row per run). It updates itself whenever `nmslt.train` or `nmslt.evaluate` finishes or fails; to update it
by hand:
```bash
python -m nmslt.report                  # add --recheck_data to re-scan the processed dataset
```

| File | Contents |
|---|---|
| `results/master_training_report.csv` | per run: dataset, model, settings, metrics, range checks, overfitting, final result, next action |
| `results/metric_checks.csv` | every check per run: actual value, expected min/max, PASS / WARNING / FAIL, explanation, correction |
| `results/data_quality_checks.csv` | missing/invalid values, duplicates, leakage, detection rates, scaling, outliers |
| `results/training_errors.csv` | every error and interruption, cause, solution, resolved or not (rows are never deleted) |
| `results/metric_dictionary.csv` | meaning of every column, metric, abbreviation and status |
| `results/training_summary.txt` | the same in plain sentences |

Expected ranges are in `configs/report_thresholds.yaml`, each with its source. This is a translation task,
so classification and regression metrics (accuracy, F1, MAE, ...) are marked NOT APPLICABLE; values
that do not exist yet are marked NOT EVALUATED, never estimated.

## 10. Final test (ONCE) and results (Stage 7)

```bash
powershell -ExecutionPolicy Bypass -File scripts\run_test.ps1    # Windows (skips the *_lr* tuning runs)
bash scripts/run_test.sh                                          # macOS / Linux
```
Both scripts skip the `*_lr*` learning-rate tuning runs. Results: `results/test/summary.csv`, `significance.csv`, `runs.csv`, `bleu_by_config.png`,
`gates_by_cue.png`.

Analysis tables and figures (no training; every number is read from `runs/`):
```bash
python scripts/reproduce_table3.py                   # Table 3 only: summary, significance, ROUGE-L, 95 % intervals
python scripts/gate_timesteps.py --batch_size 64     # per-timestep gate values -> results/gate_timesteps/ (needs weights + data)
python scripts/phase2_analysis.py --examples         # tables, fig_gates.png, subsets, examples.md (needs data/)
```

| File | Contents |
|---|---|
| `results/summary.csv` | per config: number of seeds, dev and test BLEU-4 / chrF, mean ± std |
| `results/runs.csv` | per run: epochs, best epoch, greedy dev BLEU-4 (selection), beam dev/test scores, notes |
| `results/significance.csv` | paired bootstrap on test: C0 seed 1 vs every config, seed-matched, and multi-seed |
| `results/rouge_summary.csv`, `results/rouge_runs.csv` | ROUGE-L per config and per run (`scripts/rouge_ci.py`) |
| `results/ci_95.csv` | 95 % bootstrap intervals of C4 − C0 and C5 − C0 on test (BLEU-4, chrF, ROUGE-L) |
| `results/gate_stats.csv`, `results/fig_gates.png` | gate mean / median / 95th percentile / % > 0.1, all and per subset |
| `results/subsets.csv` | negation (9) and numeral (97) test subsets for C0, C4, C5 |
| `results/detection_table.csv` | landmark detection rates per split |
| `results/examples.md` | 6 test sentences: reference, C0, C5, with automatic English translations |
| `results/RESULTS_SUMMARY.md` | one-page summary, findings and limitations |

## 11. Demo (Stage 8)

```bash
python -m nmslt.demo --run runs/c5_all_gated_seed1 --compare runs/c0_manual_seed1 --random 3
python -m nmslt.demo --run runs/c5_all_gated_seed1 --video <video_name> --show
```
Prints reference vs. both translations and saves `results/demo/<video>.png` (landmarks + gate curves).

## 12. Live demo window (for the presentation)

**Presentation day:** follow [`DEMO_CHECKLIST.md`](DEMO_CHECKLIST.md) (commands, running order, what to do if
something fails). Pre-rendered backup videos: `results/demo_backup/`.

Dark-themed window: the real test video plays with landmarks drawn on the signer (orange hands,
purple upper face, pink mouth, teal head). At the end the reference, the hands-only baseline and the `--run`
model's translation appear (green = word matches the reference in order, red = wrong or misplaced). For a gated
model the top-right panel shows its gate bars frame by frame (in our runs they stay near zero); for C4 it lists the
face cues, which concatenation always uses.

Main demo, the best model in the paper (C4) against the hands-only baseline, then C5 to show the closed gates:
```bash
python -m nmslt.live_demo --run runs/c4_all_concat_seed1 --compare runs/c0_manual_seed1 --videos results/demo_backup/picks.txt --frames_root datasets/PHOENIX-2014-T-release-v3
python -m nmslt.live_demo --run runs/c5_all_gated_seed1  --compare runs/c0_manual_seed1 --videos results/demo_backup/picks.txt --frames_root datasets/PHOENIX-2014-T-release-v3
```
- Keys: `SPACE` pause, `N` next video, `R` replay, `S` screenshot, `Q` quit.
- Choose good examples beforehand: put video names (one per line) in `my_picks.txt` and use `--videos my_picks.txt`.
  Include one sentence with *nicht*/*kein* (see `data/subsets/negation.txt`) and one where the model is wrong.
- Backup in case the live run fails: add `--save results/demo/live_demo.mp4` (and `--no_window` to only record).
- Without `--frames_root` (archive mode) the signer is drawn as a skeleton instead of the real video.

**English:** the model outputs **German** (PHOENIX-2014-T sentences are German, and all scores are on German).
For viewers who do not read German, both demos add an **automatic English line** (`EN: ...`) under every
German sentence, using the free offline model Helsinki-NLP/opus-mt-de-en (Apache 2.0). The first run
downloads it once (a few hundred MB, needs internet); after that it works offline. Turn it off with
`--no_english`. Test it on its own: `python -m nmslt.english "am tag regen im norden"`.
Say in the presentation that the English line is an automatic translation of the German output.

**Live camera** (optional, experimental):
```bash
python -m nmslt.live_demo --webcam                                    # live face/hand tracking + eyebrow, mouth, head meters
python -m nmslt.live_demo --webcam --run runs/c5_all_gated_seed1      # + SPACE to record a sentence, SPACE to translate
```
Keep a neutral face for the first 2 seconds (calibration). The camera clip goes through exactly the same
pipeline as the test videos, but the model only knows German Sign Language weather forecasts by 9 signers,
so your own signing will not translate correctly. Present it as "live non-manual tracking", and show
translation quality on the test videos.

![live demo window on a PHOENIX-2014T test video (C5 seed 3 vs C0 seed 3)](docs/live_demo_screenshot.png)

## Training on free Google Colab (if you have no GPU)

Upload the `nmm-slt` folder **and** `data/cache`, `data/stats`, `data/text`, `data/subsets` (≈1 GB) to Google
Drive, then open `notebooks/colab_train.ipynb` in Colab (Runtime → Change runtime type → T4 GPU).
Checkpoints are saved to Drive every epoch; after a disconnect run the same cell again (it uses `--resume`).

## Folder layout

```
nmm-slt/
  nmslt/       all source code          configs/   c0-c10 + base.yaml
  scripts/     setup, smoke test, runs  tests/     unit tests
  notebooks/   Colab notebook           models/    holistic_landmarker.task (downloaded)
  datasets/    PHOENIX-2014-T frames    docs/      README images
  data/        raw/ cache/ stats/ text/ subsets/ samples/ gate/   (created, git-ignored)
  runs/        one folder per run: config.yaml, log.csv, meta.json, eval_dev/, eval_test/ (committed);
               best.pt, last.pt (not committed; best.pt of C0/C4/C5 in release v1.0)
  results/     training report (CSV), gate decision, tables, plots, demo figures, RESULTS_SUMMARY.md
  paper/term2_final/   final Term II paper (PDF, LaTeX, figures, NUMBER_SOURCES.md)
  DEMO_CHECKLIST.md   presentation-day commands and fallbacks
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | Expected: this code uses the new Tasks API; make sure you run *this* code, not an old tutorial |
| DataLoader errors on Windows | set `num_workers: 0` in `configs/base.yaml` |
| CUDA out of memory | `batch_size: 16` in `configs/base.yaml` (same for all configs) |
| Training very slow | you are on CPU: check `check_setup.py`, install the CUDA PyTorch build, or use Colab |
| `No train/dev/test frame folders found` | point `--frames_root` at the folder that contains `features/fullFrame-210x260px` |
| `... sentences have no cached landmarks` | some videos failed in extraction; rerun `extract.py` (skips finished ones), then `partition.py --overwrite` |
| PowerShell will not activate the venv | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `OpenBLAS ... Memory allocation failed` / `MemoryError` (8 GB RAM) | set `OPENBLAS_NUM_THREADS=1`, use `--workers 3` for extraction and `num_workers: 0` for training |
| Training stops overnight | the laptop went to sleep; set sleep to *Never* when plugged in, then rerun with `--resume` |

## What has been tested

Status on our laptop (Windows 11, Python 3.12, CPU only, 8 GB RAM):

| Part | Status |
|---|---|
| Unit tests (Procrustes, shapes, residual gate, overfit, metrics, bootstrap, vocab, report, gradient accumulation) | pass (15/15) |
| text → partition → train → resume → evaluate → stats → demo | pass end to end on synthetic data (`smoke_test.py`) |
| MediaPipe landmarks on PHOENIX-2014-T | all 8,257 videos (447,927 frames); detected in hands 73–81%, face 96%, pose 100% of frames |
| Data-quality gate (100 dev frames) | upper face and mouth pass (98%), hands 74% (motion blur); see `results/gate_decision.md`. The frames were labelled by an AI assistant; the team reviewed the images and confirmed the labels, but did not label them independently |
| Leakage check | pass: no video name in two splits |
| English line (opus-mt-de-en) | works; downloaded once (about 570 MB), then offline |
| `demo.py` and live demo window (real test video, landmarks, German + English) | work with a trained C0 checkpoint; rendered to MP4 with `--save ... --no_window` |
| Learning-rate tuning, core runs, test scores | done (lr 1e-3 chosen on dev); every run is recorded in `results/training_records.md` and `results/runs.csv` |
| Extra seeds C4 seeds 2–3 | done (29 Nov); each evaluated on test once; see `results/runs.csv` |
| English line offline | works with `HF_HUB_OFFLINE=1`; if the model is missing the demo shows German only with a clear message |
| Live demo window on this laptop | window opens (29 Nov); C4 vs C0 and C5 vs C0 rendered offline to `results/demo_backup/` |
| Webcam mode | tracking window opens with the laptop camera (29 Nov) |
| Reproduce Table 3 from committed files | `scripts/reproduce_table3.py` on a fresh copy of the repository: all six CSVs byte-identical |

## Which tracker task each step covers

| Tracker task | Command / file |
|---|---|
| T04 repo, T06 model code | this repository; `python -m pytest -q`; `python scripts/smoke_test.py` |
| T03 download, T08/T09 extraction | step 4, step 5 (`nmslt/extract.py`) |
| T07 scoring + gate scripts | `nmslt/metrics.py`, `nmslt/evaluate.py`, `nmslt/gate.py` |
| T10 gate | step 7 |
| T11/T13 Procrustes, cache, leakage | step 8 (`nmslt/partition.py`) |
| T12 text, vocab, subsets | step 6 (`nmslt/text.py`) |
| T14 fusion + tests | `nmslt/model.py`, `tests/test_pipeline.py` |
| T15 tune C0 | step 9, `--lr ... --tag ...` |
| T16 configs + stats | `configs/`, `nmslt/stats.py` |
| T17/T18/T20 runs | `scripts/run_core.sh` / `.ps1` |
| T21 demo | step 11, step 12 (`nmslt/live_demo.py`) |
| T23 test + tables | step 10 |

## Credits and licences

- **Dataset:** RWTH-PHOENIX-Weather-2014T, licensed **CC BY-NC-SA 3.0** (non-commercial research only). Data derived
  from it may only be shared under the same licence. The dataset, landmark files and caches (`datasets/`, `data/`)
  are not in this repository. The committed run outputs (`runs/*/eval_dev/`, `runs/*/eval_test/`, `dev_hyp.txt`)
  contain PHOENIX reference sentences and model outputs, and the release weights are trained on PHOENIX; both are
  shared under CC BY-NC-SA 3.0 with attribution to Camgoz et al. (2018).
- MediaPipe Holistic Landmarker: Google, Apache 2.0.
- sacreBLEU: Apache 2.0.
- opus-mt-de-en (English display line only): Apache 2.0.

## Citations

- N. C. Camgoz, S. Hadfield, O. Koller, H. Ney, R. Bowden. *Neural Sign Language Translation.* CVPR 2018.
  (RWTH-PHOENIX-Weather-2014T)
- C. Lugaresi et al. *MediaPipe: A Framework for Building Perception Pipelines.* arXiv:1906.08172, 2019.
- A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
- M. Post. *A Call for Clarity in Reporting BLEU Scores.* WMT 2018. (sacreBLEU)
- K. Papineni, S. Roukos, T. Ward, W.-J. Zhu. *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL 2002.
- M. Popović. *chrF: character n-gram F-score for automatic MT evaluation.* WMT 2015.
- P. Koehn. *Statistical Significance Tests for Machine Translation Evaluation.* EMNLP 2004. (paired bootstrap)
- J. Tiedemann, S. Thottingal. *OPUS-MT — Building open translation services for the World.* EAMT 2020.
