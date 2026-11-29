# Results summary — Team 06, Non-Manual Markers in Sign Language Translation

**Task.** Translate RWTH-PHOENIX-Weather-2014T sign language videos into German text, from MediaPipe landmarks only.
The baseline C0 uses only the hands and arms (stream M). The other configurations add non-manual cue streams: upper
face U (brows, eyes), mouth O and head pose H. C1–C3 add one cue each, C4 adds all three by concatenation, and C5 adds
all three through the proposed per-frame gated fusion. Scores are sacreBLEU BLEU-4 and chrF on the official dev
(519 sentences) and test (642 sentences) sets, decoded with beam 4. The checkpoint was chosen by greedy dev BLEU-4,
and test was decoded once per run after all choices were made. Source files: `summary.csv`, `runs.csv`,
`significance.csv`, `gate_stats.csv`, `subsets.csv`, `detection_table.csv`, `examples.md`, `fig_gates.png`.

## 1. Main result: non-manual cues help with simple concatenation, not with the proposed gates

| Config | Cues | Fusion | Seeds | Dev BLEU-4 | Dev chrF | Test BLEU-4 | Test chrF |
|---|---|---|---|---|---|---|---|
| C0 | M | – | 3 | 12.79 ± 0.80 | 35.35 ± 0.66 | 13.11 ± 0.34 | 35.80 ± 0.36 |
| C1 | M+U | gated | 1 | 13.25 | 35.82 | 12.43 | 35.39 |
| C2 | M+O | gated | 1 | 12.61 | 35.47 | 13.03 | 35.99 |
| C3 | M+H | gated | 1 | 12.74 | 35.36 | 13.12 | 35.82 |
| **C4** | M+U+O+H | concat | 3 | **14.03 ± 0.61** | **36.95 ± 0.51** | **14.56 ± 0.50** | **37.38 ± 0.39** |
| C5 | M+U+O+H | gated | 3 | 13.11 ± 0.60 | 35.21 ± 0.65 | 13.04 ± 0.32 | 35.31 ± 0.50 |

Mean ± sample standard deviation over seeds. Configs with one seed have no standard deviation.

- **C4 (all cues, simple concatenation) is significantly better than the hands-only baseline.** Averaged over 3
  seeds, C4 beats C0 on test by +1.46 BLEU-4 and +1.58 chrF. A paired bootstrap over 3 seeds (1000 resamples) gives
  p < 0.001 for both, because no resample out of 1000 reversed the sign. Each seed alone also beats the C0 run with
  the same seed: +0.89 (p = 0.120), +1.59 (p = 0.004) and +1.88 (p < 0.001) BLEU-4. All three C4 seeds score higher
  than all three C0 seeds on dev and on test (`runs.csv`). C4 seeds 2 and 3 were added after C4 seed 1's dev and
  test scores had been seen. No other choice (hyperparameters, checkpoints, demo videos) was made using test scores.
- **The proposed model C5 is not better than the baseline.** Averaged over 3 seeds, C5 trails C0 on test by
  0.07 BLEU-4 (p = 0.840) and 0.49 chrF (p = 0.112), so neither difference is significant.
- **C5 vs C4:** both use exactly the same four streams. The only difference is the fusion: concatenation (C4) helps,
  while the gated fusion (C5) ends up at baseline level.
- **The single-cue configs C1–C3 (gated, 1 seed each) are not significantly different from C0** (all p ≥ 0.06).
- **C0's seed spread** (12.72–13.35 test BLEU-4) shows that single-seed differences under 1 BLEU are not reliable,
  which is why the C4 and C5 conclusions rest on 3 seeds.

## 2. Why the gated model does not gain: the gates close

The gated model can scale each cue per frame with a gate g ∈ (0, 1). If all gates are 0 it is exactly the hands-only
model. The training logs show the gates falling to almost 0 within the first 3–8 epochs in every gated run, and the
best checkpoints keep them closed. The table below gives per-timestep statistics on test; dev is almost identical
(see `gate_stats.csv`).

| Run | Cue | Mean | Median | 95th pct | % timesteps > 0.1 |
|---|---|---|---|---|---|
| C1 seed 1 | U | 0.00081 | 0.00023 | 0.0033 | 0.00 |
| C2 seed 1 | O | 5.6e-07 | 7.8e-08 | 2.0e-06 | 0.00 |
| C3 seed 1 | H | 0.0041 | 0.00012 | 0.0116 | 0.81 |
| C5 seed 1 | U / O / H | 4.2e-07 / 0.0172 / 3.6e-07 | 2.3e-07 / 0.0115 / 2.0e-07 | 1.3e-06 / 0.0494 / 8.1e-07 | 0.00 / 0.87 / 0.00 |
| C5 seed 2 | U / O / H | 6.2e-07 / 9.9e-05 / 4.6e-09 | – | – | 0.00 / 0.00 / 0.00 |
| C5 seed 3 | U / O / H | 1.5e-05 / 3.2e-06 / 2.1e-06 | – | – | 0.00 / 0.00 / 0.00 |

- **No gate stays open.** The largest share of timesteps above 0.1 is 0.87%, for the C5 seed-1 mouth gate. It is
  the only cue whose mean gate is above 0.01 in any C5 run, and in the other two C5 seeds the mouth gate is closed too.
- **Gates do not open more on negation or numeral sentences** (`fig_gates.png` b). For C5 seed 1 the mean mouth gate
  is 0.0162 on the negation subset, 0.0170 on numerals and 0.0172 on all of test.
- **The gated models learned to ignore the cues; they did not use them selectively.** This is a negative finding
  for the proposed fusion.
- **The C4 result points to the gating, not the landmarks, as the main problem.** C4 receives the same face streams
  and gains significantly, so the face landmarks do carry useful information. The gates close within the first few
  epochs (training logs), before the cue encoders have learned anything useful. Once closed, the cue branch gets
  almost no gradient and cannot recover. This explanation fits the logs but was not tested directly (for example
  with a gate bias initialised open, or a minimum gate value). `scripts/synthetic_experiment.py` was meant to test
  the gate on synthetic data, but no saved result of it exists.

## 3. Subsets (test)

| Config | Negation (9 sentences) BLEU-4 / chrF | Numeral (97 sentences) BLEU-4 / chrF |
|---|---|---|
| C0 (3 seeds) | 2.93 ± 1.71 / 22.40 ± 2.37 | 23.05 ± 1.10 / 44.41 ± 1.43 |
| C4 (3 seeds) | 4.02 ± 2.07 / 24.09 ± 2.23 | 26.28 ± 0.35 / 47.68 ± 0.35 |
| C5 (3 seeds) | 3.80 ± 1.40 / 22.97 ± 2.46 | 23.54 ± 1.48 / 44.04 ± 1.12 |

- **Numerals:** on the 97 numeral sentences, each C4 seed is 2.6–4.1 BLEU-4 above the C0 run with the same seed, a
  larger gap than on the whole test set. Mouthing of numbers is a plausible reason, but this subset was not tested for significance.
- **The negation subset is too small to support conclusions:** 9 sentences, BLEU-4 below 6 for every model.
- **Negation words in the outputs** (out of 9 sentences): C0 produced one in 0, 0 and 0 sentences (seeds 1–3),
  C4 in 0, 1 and 0, and C5 in 2, 0 and 1. With 9 sentences this is anecdotal.

## 4. Landmark detection: low face detection does not explain the closed gates

| Split | Left hand | Right hand | Face | Pose |
|---|---|---|---|---|
| train | 75.9% | 81.0% | 96.2% | 100.0% |
| dev | 75.2% | 80.4% | 96.4% | 100.0% |
| test | 73.2% | 80.5% | 95.6% | 100.0% |

The face mesh, which is the source of U, O and H, is found in 95.6–96.4% of frames in every split. A visual check of
100 dev frames judged 98% of upper-face and mouth landmarks correct (`gate_decision.md`). So missing face detections
cannot explain gates near 0. The weak link is the hands, at 73–81%, and the hands feed every configuration including
C0. Low landmark precision could still limit how much the face cues can add: in 210×260-pixel frames the face is only
a few dozen pixels wide. By our estimate (not measured), brow raises and mouth shapes then move the landmarks by only a
pixel or two. However, C4 shows that enough signal is there to help, so landmark precision cannot be the whole reason
the gates close.

## 5. Qualitative examples
`examples.md` has 6 test sentences: 2 where C5 beats C0, 2 where C0 beats C5, and 2 with negation. Each shows the
German reference, both outputs and automatic English translations. The wins and losses mostly concern fixed opening
and closing phrases of the forecasts, such as "und nun die wettervorhersage …" and "schönen abend". The wins do not
come from non-manual content, which fits the closed gates.

## 6. Limitations
- **Low-resolution landmarks.** PHOENIX frames are 210×260 pixels, so face landmarks are coarse and noisy. Results
  may differ with high-resolution video or appearance features (CNN on face crops) instead of landmarks.
- **Landmark-only input.** No RGB appearance features are used, so absolute scores are well below published
  video-based systems on this dataset. The comparison between configurations is internally fair.
- **Single seed for C1–C3.** C0, C4 and C5 have 3 seeds each; C1–C3 have one seed, so their results are indicative
  only. C1–C3 use gated fusion, so whether single cues help with concatenation was not tested.
- **Gate cause not tested.** The explanation that the gates collapse early is drawn from the logs; no
  gate-initialisation experiment was run to confirm it.
- **Batch splitting on C5 seeds 2 and 3.** Because of RAM limits, batches of 32 were processed as 2 × 16 with summed
  gradients (from epoch 18 in seed 2, all epochs in seed 3). The update is mathematically the same as batch 32, with
  the same number of steps; a unit test checks this. Seed 2's best checkpoint (epoch 10) predates the change.
- **Padding leak in the encoder.** Padded frames leak into the last frames of shorter videos through the encoder's
  convolutions (`padding_check_dev.txt`), so a sentence's output depends on the other videos in its batch. Decoding
  dev one video at a time instead of in batches of 64 changes 48–62 % of individual outputs, but corpus BLEU-4 by
  at most 0.26 (C0, C4, C5 seed 1), and the C4 > C0 gap holds. All reported scores use the same fixed batches and are
  reproducible. The live demo decodes one video at a time, so its sentences can differ from `examples.md`. Fixing
  this needs retraining (future work).
- **Resumed runs are not bit-identical to an uninterrupted run.** C1 seed 1 and C5 seed 2 were resumed after
  interruptions, and the shuffle order restarts at resume.
- **Compute budget.** All runs were trained on one 8 GB CPU-only laptop (typically about 4–20 min per epoch). This limited the
  number of seeds and ruled out hyperparameter tuning beyond the C0 learning rate (tuned on dev).
- **Small subsets.** The negation subset has 9 test sentences and the numeral subset 97.
- **Gate check.** The 100-frame landmark check was not done by two independent people (`README.md`).
