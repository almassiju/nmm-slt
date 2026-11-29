# Training records

Generated 2026-11-19 12:34 from: runs. Rebuild with `python scripts/collect_records.py`.

## Summary

| run | status | epochs | train min | best dev BLEU-4 | dev BLEU-4 | dev chrF | test BLEU-4 | test chrF |
|---|---|---|---|---|---|---|---|---|
| c0_manual_seed1 | finished | 27 | 144.3 | 12.63 | 11.87 | 34.62 | 13.35 | 36.09 |
| c0_manual_seed1_lr1e-3 | finished | 27 | 129.8 | 12.63 | - | - | - | - |
| c0_manual_seed1_lr1e-4 | finished | 30 | 205.6 | 11.12 | - | - | - | - |
| c0_manual_seed1_lr5e-4 | finished | 27 | 937.5 | 11.95 | - | - | - | - |
| c0_manual_seed2 | finished | 24 | 119.7 | 12.79 | 13.19 | 35.52 | 12.72 | 35.40 |
| c0_manual_seed3 | finished | 30 | 1704.3 | 12.69 | 13.31 | 35.90 | 13.26 | 35.91 |
| c1_upperface_seed1 | finished | 22 | 755.0 | 12.43 | 13.25 | 35.82 | 12.43 | 35.39 |
| c2_mouth_seed1 | finished | 30 | 209.0 | 12.49 | 12.61 | 35.47 | 13.03 | 35.99 |
| c3_headpose_seed1 | finished | 21 | 1171.8 | 12.53 | 12.74 | 35.36 | 13.12 | 35.82 |
| c4_all_concat_seed1 | finished | 26 | 206.8 | 13.47 | 13.33 | 36.79 | 14.24 | 37.06 |
| c5_all_gated_seed1 | finished | 28 | 235.2 | 12.59 | 13.52 | 35.95 | 12.78 | 35.32 |
| c5_all_gated_seed2 | finished | 20 | 2176.8 | 13.01 | 13.38 | 34.96 | 12.94 | 34.81 |
| c5_all_gated_seed3 | finished | 27 | 524.8 | 12.46 | 12.43 | 34.73 | 13.39 | 35.81 |

## c0_manual_seed1

- **Folder:** `runs/c0_manual_seed1`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 9.37 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M'], fusion=none, seed=1, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes |
|---|---|---|---|---|---|
| 1 | 6.5009 | 2.86 | 14.05 | 2.22e-04 | 5.06 |
| 2 | 4.8383 | 6.63 | 24.55 | 4.44e-04 | 4.50 |
| 3 | 4.1962 | 9.00 | 26.90 | 6.66e-04 | 4.51 |
| 4 | 3.8506 | 8.75 | 27.40 | 8.88e-04 | 4.38 |
| 5 | 3.6158 | 9.67 | 29.52 | 9.49e-04 | 4.46 |
| 6 | 3.3693 | 10.39 | 30.78 | 8.66e-04 | 4.75 |
| 7 | 3.1305 | 11.64 | 31.49 | 8.02e-04 | 4.65 |
| 8 | 2.9085 | 11.49 | 33.74 | 7.50e-04 | 4.58 |
| 9 | 2.6990 | 11.60 | 34.35 | 7.07e-04 | 4.54 |
| 10 | 2.4991 | 11.71 | 34.27 | 6.71e-04 | 4.47 |
| 11 | 2.3021 | 11.70 | 33.40 | 6.40e-04 | 4.45 |
| 12 | 2.1282 | 11.57 | 34.15 | 6.13e-04 | 4.48 |
| 13 | 1.9801 | 11.92 | 34.81 | 5.89e-04 | 4.55 |
| 14 | 1.8465 | 11.69 | 34.35 | 5.67e-04 | 4.45 |
| 15 | 1.7500 | 12.08 | 35.35 | 5.48e-04 | 4.40 |
| 16 | 1.6735 | 11.35 | 34.54 | 5.31e-04 | 4.40 |
| 17 | 1.6134 | 12.63 | 35.05 | 5.15e-04 | 4.37 |
| 18 | 1.5678 | 11.70 | 34.99 | 5.00e-04 | 4.35 |
| 19 | 1.5308 | 11.58 | 34.67 | 4.87e-04 | 4.36 |
| 20 | 1.5012 | 11.85 | 34.44 | 4.75e-04 | 4.39 |
| 21 | 1.4784 | 11.89 | 34.71 | 4.63e-04 | 4.47 |
| 22 | 1.4580 | 11.44 | 34.80 | 4.52e-04 | 4.48 |
| 23 | 1.4385 | 11.78 | 34.90 | 4.43e-04 | 4.48 |
| 24 | 1.4200 | 11.61 | 34.60 | 4.33e-04 | 4.45 |
| 25 | 1.4023 | 12.31 | 34.99 | 4.24e-04 | 4.43 |
| 26 | 1.3902 | 12.32 | 35.22 | 4.16e-04 | 5.44 |
| 27 | 1.3784 | 12.03 | 35.28 | 4.08e-04 | 26.50 |

### Evaluation: dev (beam 4, n=519)

- BLEU-4 **11.87**, chrF **34.62**
- BLEU n-gram precisions: 32.70, 15.06, 8.99, 6.15; brevity penalty 0.924
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 4, n=642)

- BLEU-4 **13.35**, chrF **36.09**
- BLEU n-gram precisions: 33.84, 16.08, 9.71, 7.05; brevity penalty 0.960
- Subset negation (n=9): BLEU-4 2.99, chrF 20.30
- Subset numeral (n=97): BLEU-4 23.20, chrF 44.59
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## c0_manual_seed1_lr1e-3

- **Folder:** `runs/c0_manual_seed1_lr1e-3`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 9.37 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M'], fusion=none, seed=1, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes |
|---|---|---|---|---|---|
| 1 | 6.5009 | 2.86 | 14.05 | 2.22e-04 | 6.06 |
| 2 | 4.8383 | 6.63 | 24.55 | 4.44e-04 | 5.63 |
| 3 | 4.1962 | 9.00 | 26.90 | 6.66e-04 | 5.48 |
| 4 | 3.8506 | 8.75 | 27.40 | 8.88e-04 | 5.36 |
| 5 | 3.6158 | 9.67 | 29.52 | 9.49e-04 | 5.49 |
| 6 | 3.3693 | 10.39 | 30.78 | 8.66e-04 | 5.28 |
| 7 | 3.1305 | 11.64 | 31.49 | 8.02e-04 | 5.31 |
| 8 | 2.9085 | 11.49 | 33.74 | 7.50e-04 | 5.19 |
| 9 | 2.6990 | 11.60 | 34.35 | 7.07e-04 | 4.86 |
| 10 | 2.4991 | 11.71 | 34.27 | 6.71e-04 | 4.68 |
| 11 | 2.3021 | 11.70 | 33.40 | 6.40e-04 | 4.55 |
| 12 | 2.1282 | 11.57 | 34.15 | 6.13e-04 | 4.58 |
| 13 | 1.9801 | 11.92 | 34.81 | 5.89e-04 | 4.63 |
| 14 | 1.8465 | 11.69 | 34.35 | 5.67e-04 | 4.55 |
| 15 | 1.7500 | 12.08 | 35.35 | 5.48e-04 | 4.46 |
| 16 | 1.6735 | 11.35 | 34.54 | 5.31e-04 | 4.46 |
| 17 | 1.6134 | 12.63 | 35.05 | 5.15e-04 | 4.41 |
| 18 | 1.5678 | 11.70 | 34.99 | 5.00e-04 | 4.37 |
| 19 | 1.5308 | 11.58 | 34.67 | 4.87e-04 | 4.46 |
| 20 | 1.5012 | 11.85 | 34.44 | 4.75e-04 | 4.65 |
| 21 | 1.4784 | 11.89 | 34.71 | 4.63e-04 | 4.55 |
| 22 | 1.4580 | 11.44 | 34.80 | 4.52e-04 | 4.52 |
| 23 | 1.4385 | 11.78 | 34.90 | 4.43e-04 | 4.49 |
| 24 | 1.4200 | 11.61 | 34.60 | 4.33e-04 | 4.42 |
| 25 | 1.4023 | 12.31 | 34.99 | 4.24e-04 | 4.43 |
| 26 | 1.3902 | 12.32 | 35.22 | 4.16e-04 | 4.50 |
| 27 | 1.3784 | 12.03 | 35.28 | 4.08e-04 | 4.47 |

## c0_manual_seed1_lr1e-4

- **Folder:** `runs/c0_manual_seed1_lr1e-4`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 9.37 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M'], fusion=none, seed=1, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.0001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes |
|---|---|---|---|---|---|
| 1 | 7.4720 | 0.01 | 2.46 | 2.22e-05 | 6.30 |
| 2 | 6.2731 | 0.01 | 2.15 | 4.44e-05 | 7.18 |
| 3 | 5.5347 | 2.73 | 16.19 | 6.66e-05 | 16.82 |
| 4 | 4.9979 | 4.87 | 21.13 | 8.88e-05 | 8.59 |
| 5 | 4.6373 | 7.54 | 23.64 | 9.49e-05 | 10.73 |
| 6 | 4.3705 | 8.30 | 26.56 | 8.66e-05 | 10.72 |
| 7 | 4.1808 | 8.63 | 27.32 | 8.02e-05 | 9.04 |
| 8 | 4.0323 | 9.19 | 28.38 | 7.50e-05 | 9.52 |
| 9 | 3.9159 | 9.46 | 28.40 | 7.07e-05 | 6.61 |
| 10 | 3.8126 | 9.96 | 29.71 | 6.71e-05 | 6.85 |
| 11 | 3.7237 | 9.80 | 29.33 | 6.40e-05 | 6.55 |
| 12 | 3.6430 | 9.74 | 29.91 | 6.13e-05 | 6.15 |
| 13 | 3.5691 | 10.74 | 30.96 | 5.89e-05 | 5.61 |
| 14 | 3.4978 | 10.72 | 31.03 | 5.67e-05 | 5.70 |
| 15 | 3.4302 | 10.56 | 31.39 | 5.48e-05 | 5.48 |
| 16 | 3.3671 | 10.85 | 31.67 | 5.31e-05 | 5.45 |
| 17 | 3.3115 | 10.70 | 31.01 | 5.15e-05 | 5.42 |
| 18 | 3.2562 | 10.46 | 30.95 | 5.00e-05 | 5.71 |
| 19 | 3.2023 | 10.71 | 31.82 | 4.87e-05 | 6.22 |
| 20 | 3.1496 | 10.67 | 31.58 | 4.75e-05 | 5.64 |
| 21 | 3.1005 | 11.01 | 31.88 | 4.63e-05 | 5.54 |
| 22 | 3.0535 | 10.64 | 31.82 | 4.52e-05 | 5.59 |
| 23 | 3.0080 | 10.97 | 31.78 | 4.43e-05 | 5.59 |
| 24 | 2.9629 | 11.12 | 32.15 | 4.33e-05 | 5.62 |
| 25 | 2.9203 | 11.00 | 32.62 | 4.24e-05 | 5.47 |
| 26 | 2.8776 | 11.07 | 32.24 | 4.16e-05 | 5.47 |
| 27 | 2.8410 | 10.74 | 32.12 | 4.08e-05 | 5.43 |
| 28 | 2.8019 | 10.88 | 32.10 | 4.01e-05 | 5.52 |
| 29 | 2.7638 | 10.87 | 32.29 | 3.94e-05 | 5.54 |
| 30 | 2.7272 | 10.61 | 31.85 | 3.87e-05 | 5.52 |

## c0_manual_seed1_lr5e-4

- **Folder:** `runs/c0_manual_seed1_lr5e-4`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 9.37 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M'], fusion=none, seed=1, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.0005, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes |
|---|---|---|---|---|---|
| 1 | 6.8181 | 0.01 | 4.71 | 1.11e-04 | 8.14 |
| 2 | 5.2346 | 5.51 | 21.02 | 2.22e-04 | 5.15 |
| 3 | 4.4995 | 7.74 | 26.26 | 3.33e-04 | 12.59 |
| 4 | 4.0786 | 8.26 | 26.91 | 4.44e-04 | 5.43 |
| 5 | 3.7879 | 9.67 | 29.79 | 4.75e-04 | 5.07 |
| 6 | 3.5097 | 10.73 | 30.89 | 4.33e-04 | 4.86 |
| 7 | 3.2638 | 11.06 | 31.77 | 4.01e-04 | 4.81 |
| 8 | 3.0419 | 10.88 | 32.07 | 3.75e-04 | 779.81 |
| 9 | 2.8297 | 11.93 | 33.61 | 3.54e-04 | 8.04 |
| 10 | 2.6312 | 11.73 | 34.01 | 3.36e-04 | 5.67 |
| 11 | 2.4407 | 11.53 | 32.81 | 3.20e-04 | 6.76 |
| 12 | 2.2690 | 11.68 | 33.39 | 3.06e-04 | 5.76 |
| 13 | 2.1135 | 11.60 | 34.30 | 2.94e-04 | 5.41 |
| 14 | 1.9819 | 11.67 | 33.71 | 2.84e-04 | 5.43 |
| 15 | 1.8692 | 11.10 | 34.11 | 2.74e-04 | 5.42 |
| 16 | 1.7780 | 11.86 | 33.86 | 2.65e-04 | 5.42 |
| 17 | 1.7017 | 11.95 | 34.72 | 2.57e-04 | 5.41 |
| 18 | 1.6383 | 11.20 | 33.58 | 2.50e-04 | 5.41 |
| 19 | 1.5896 | 11.28 | 33.79 | 2.43e-04 | 5.66 |
| 20 | 1.5510 | 11.32 | 33.31 | 2.37e-04 | 7.46 |
| 21 | 1.5156 | 11.44 | 33.89 | 2.32e-04 | 5.96 |
| 22 | 1.4899 | 11.37 | 34.11 | 2.26e-04 | 5.97 |
| 23 | 1.4680 | 11.18 | 33.36 | 2.21e-04 | 6.04 |
| 24 | 1.4487 | 11.12 | 33.41 | 2.17e-04 | 5.58 |
| 25 | 1.4319 | 11.61 | 34.40 | 2.12e-04 | 5.40 |
| 26 | 1.4152 | 11.19 | 33.75 | 2.08e-04 | 5.44 |
| 27 | 1.4039 | 10.97 | 33.67 | 2.04e-04 | 5.41 |

## c0_manual_seed2

- **Folder:** `runs/c0_manual_seed2`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 9.37 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M'], fusion=none, seed=2, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes |
|---|---|---|---|---|---|
| 1 | 6.5227 | 2.68 | 13.97 | 2.22e-04 | 5.54 |
| 2 | 4.8616 | 6.11 | 25.14 | 4.44e-04 | 5.24 |
| 3 | 4.2010 | 8.21 | 25.93 | 6.66e-04 | 5.00 |
| 4 | 3.8516 | 8.89 | 26.80 | 8.88e-04 | 4.88 |
| 5 | 3.6173 | 9.41 | 29.10 | 9.49e-04 | 4.97 |
| 6 | 3.3711 | 10.55 | 30.56 | 8.66e-04 | 4.88 |
| 7 | 3.1320 | 10.61 | 31.28 | 8.02e-04 | 4.90 |
| 8 | 2.9145 | 11.52 | 32.80 | 7.50e-04 | 4.92 |
| 9 | 2.7053 | 11.81 | 33.59 | 7.07e-04 | 4.93 |
| 10 | 2.5030 | 12.65 | 35.05 | 6.71e-04 | 4.90 |
| 11 | 2.3123 | 11.68 | 34.65 | 6.40e-04 | 4.93 |
| 12 | 2.1349 | 12.21 | 35.32 | 6.13e-04 | 5.24 |
| 13 | 1.9805 | 12.58 | 35.18 | 5.89e-04 | 4.96 |
| 14 | 1.8524 | 12.79 | 34.99 | 5.67e-04 | 4.93 |
| 15 | 1.7489 | 11.95 | 35.75 | 5.48e-04 | 4.90 |
| 16 | 1.6747 | 12.14 | 34.97 | 5.31e-04 | 4.94 |
| 17 | 1.6129 | 12.56 | 35.46 | 5.15e-04 | 5.04 |
| 18 | 1.5703 | 11.53 | 34.09 | 5.00e-04 | 4.96 |
| 19 | 1.5311 | 12.08 | 34.89 | 4.87e-04 | 4.96 |
| 20 | 1.5023 | 12.29 | 34.87 | 4.75e-04 | 4.91 |
| 21 | 1.4783 | 12.10 | 34.71 | 4.63e-04 | 4.94 |
| 22 | 1.4577 | 12.64 | 35.09 | 4.52e-04 | 4.92 |
| 23 | 1.4399 | 11.94 | 35.10 | 4.43e-04 | 4.98 |
| 24 | 1.4234 | 12.09 | 34.99 | 4.33e-04 | 4.95 |

### Evaluation: dev (beam 4, n=519)

- BLEU-4 **13.19**, chrF **35.52**
- BLEU n-gram precisions: 34.73, 16.50, 10.11, 6.94; brevity penalty 0.931
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 4, n=642)

- BLEU-4 **12.72**, chrF **35.40**
- BLEU n-gram precisions: 33.07, 15.98, 9.47, 6.55; brevity penalty 0.945
- Subset negation (n=9): BLEU-4 4.61, chrF 24.97
- Subset numeral (n=97): BLEU-4 21.89, chrF 42.89
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## c0_manual_seed3

- **Folder:** `runs/c0_manual_seed3`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 9.37 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M'], fusion=none, seed=3, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes |
|---|---|---|---|---|---|
| 1 | 6.4756 | 2.77 | 15.01 | 2.22e-04 | 11.95 |
| 2 | 4.8377 | 7.79 | 24.76 | 4.44e-04 | 11.20 |
| 3 | 4.1859 | 7.82 | 25.59 | 6.66e-04 | 14.43 |
| 4 | 3.8465 | 9.16 | 28.79 | 8.88e-04 | 71.43 |
| 5 | 3.6151 | 9.79 | 29.97 | 9.49e-04 | 10.57 |
| 6 | 3.3640 | 10.16 | 30.90 | 8.66e-04 | 10.01 |
| 7 | 3.1335 | 11.00 | 31.95 | 8.02e-04 | 9.94 |
| 8 | 2.9096 | 11.45 | 32.49 | 7.50e-04 | 9.96 |
| 9 | 2.6998 | 10.80 | 32.72 | 7.07e-04 | 9.82 |
| 10 | 2.4976 | 12.11 | 35.21 | 6.71e-04 | 10.17 |
| 11 | 2.3036 | 11.97 | 34.21 | 6.40e-04 | 10.15 |
| 12 | 2.1324 | 11.77 | 35.11 | 6.13e-04 | 10.09 |
| 13 | 1.9782 | 11.30 | 35.17 | 5.89e-04 | 10.16 |
| 14 | 1.8503 | 10.71 | 33.92 | 5.67e-04 | 10.45 |
| 15 | 1.7458 | 11.91 | 35.45 | 5.48e-04 | 10.25 |
| 16 | 1.6734 | 11.18 | 34.14 | 5.31e-04 | 9.87 |
| 17 | 1.6109 | 11.46 | 34.69 | 5.15e-04 | 10.01 |
| 18 | 1.5689 | 12.36 | 35.65 | 5.00e-04 | 9.90 |
| 19 | 1.5298 | 12.11 | 35.59 | 4.87e-04 | 10.04 |
| 20 | 1.5016 | 11.90 | 35.70 | 4.75e-04 | 9.98 |
| 21 | 1.4761 | 12.69 | 35.30 | 4.63e-04 | 10.00 |
| 22 | 1.4562 | 11.63 | 34.81 | 4.52e-04 | 10.13 |
| 23 | 1.4373 | 12.58 | 35.42 | 4.43e-04 | 10.44 |
| 24 | 1.4187 | 12.35 | 34.91 | 4.33e-04 | 14.18 |
| 25 | 1.4059 | 11.81 | 35.03 | 4.24e-04 | 12.29 |
| 26 | 1.3906 | 12.30 | 35.23 | 4.16e-04 | 10.43 |
| 27 | 1.3752 | 11.85 | 35.35 | 4.08e-04 | 12.88 |
| 28 | 1.3621 | 12.34 | 35.73 | 4.01e-04 | 10.92 |
| 29 | 1.3529 | 12.16 | 34.94 | 3.94e-04 | 1329.19 |
| 30 | 1.3424 | 12.01 | 35.39 | 3.87e-04 | 13.49 |

### Evaluation: dev (beam 4, n=519)

- BLEU-4 **13.31**, chrF **35.90**
- BLEU n-gram precisions: 35.28, 16.66, 10.31, 7.27; brevity penalty 0.919
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 4, n=642)

- BLEU-4 **13.26**, chrF **35.91**
- BLEU n-gram precisions: 34.24, 16.51, 9.92, 7.21; brevity penalty 0.935
- Subset negation (n=9): BLEU-4 1.20, chrF 21.93
- Subset numeral (n=97): BLEU-4 24.07, chrF 45.74
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## c1_upperface_seed1

- **Folder:** `runs/c1_upperface_seed1`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 11.18 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M', 'U'], fusion=gated, seed=1, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes | gate_U |
|---|---|---|---|---|---|---|
| 1 | 6.4871 | 3.30 | 15.94 | 2.22e-04 | 9.74 | 0.435 |
| 2 | 4.8619 | 7.16 | 25.07 | 4.44e-04 | 12.52 | 0.120 |
| 3 | 4.2034 | 8.15 | 25.88 | 6.66e-04 | 12.74 | 0.124 |
| 4 | 3.8503 | 8.66 | 26.65 | 8.88e-04 | 27.69 | 0.054 |
| 5 | 3.6113 | 9.80 | 28.73 | 9.49e-04 | 562.07 | 0.002 |
| 6 | 3.3663 | 10.21 | 30.06 | 8.66e-04 | 7.46 | 0.011 |
| 7 | 3.1293 | 10.81 | 31.67 | 8.02e-04 | 7.89 | 0.005 |
| 8 | 2.9087 | 10.79 | 33.34 | 7.50e-04 | 7.76 | 0.000 |
| 9 | 2.7019 | 11.75 | 33.44 | 7.07e-04 | 8.43 | 0.000 |
| 10 | 2.4977 | 12.11 | 34.70 | 6.71e-04 | 7.70 | 0.000 |
| 11 | 2.3064 | 12.07 | 35.02 | 6.40e-04 | 7.70 | 0.000 |
| 12 | 2.1303 | 12.43 | 35.07 | 6.13e-04 | 8.91 | 0.001 |
| 13 | 1.9781 | 11.71 | 34.52 | 5.89e-04 | 8.63 | 0.001 |
| 14 | 1.8519 | 12.01 | 34.72 | 5.67e-04 | 8.47 | 0.000 |
| 15 | 1.7508 | 12.37 | 34.92 | 5.48e-04 | 7.74 | 0.000 |
| 16 | 1.6736 | 12.10 | 34.87 | 5.31e-04 | 6.72 | 0.000 |
| 17 | 1.6171 | 11.68 | 35.02 | 5.15e-04 | 6.91 | 0.000 |
| 18 | 1.5689 | 11.94 | 34.73 | 5.00e-04 | 6.86 | 0.000 |
| 19 | 1.5307 | 12.18 | 35.24 | 4.87e-04 | 7.44 | 0.000 |
| 20 | 1.5016 | 11.99 | 34.72 | 4.75e-04 | 7.17 | 0.000 |
| 21 | 1.4785 | 12.19 | 35.00 | 4.63e-04 | 7.42 | 0.000 |
| 22 | 1.4548 | 12.10 | 35.08 | 4.52e-04 | 7.00 | 0.000 |

### Evaluation: dev (beam 4, n=519)

- BLEU-4 **13.25**, chrF **35.82**
- BLEU n-gram precisions: 33.87, 15.91, 9.73, 6.81; brevity penalty 0.964
- Mean gates: U=0.001
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 4, n=642)

- BLEU-4 **12.43**, chrF **35.39**
- BLEU n-gram precisions: 31.69, 14.71, 8.75, 6.14; brevity penalty 0.989
- Mean gates: U=0.001
- Subset negation (n=9): BLEU-4 2.92, chrF 25.05
- Subset numeral (n=97): BLEU-4 22.25, chrF 44.39
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## c2_mouth_seed1

- **Folder:** `runs/c2_mouth_seed1`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 11.15 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M', 'O'], fusion=gated, seed=1, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes | gate_O |
|---|---|---|---|---|---|---|
| 1 | 6.4978 | 3.61 | 12.42 | 2.22e-04 | 7.63 | 0.341 |
| 2 | 4.8696 | 5.82 | 22.19 | 4.44e-04 | 7.16 | 0.209 |
| 3 | 4.2090 | 6.78 | 26.16 | 6.66e-04 | 6.82 | 0.144 |
| 4 | 3.8527 | 8.82 | 28.27 | 8.88e-04 | 7.04 | 0.066 |
| 5 | 3.6173 | 9.73 | 29.60 | 9.49e-04 | 7.03 | 0.083 |
| 6 | 3.3658 | 11.04 | 31.66 | 8.66e-04 | 7.34 | 0.006 |
| 7 | 3.1288 | 10.77 | 31.45 | 8.02e-04 | 7.16 | 0.000 |
| 8 | 2.9082 | 11.29 | 32.97 | 7.50e-04 | 6.98 | 0.000 |
| 9 | 2.6984 | 12.22 | 34.68 | 7.07e-04 | 7.02 | 0.000 |
| 10 | 2.4982 | 11.91 | 34.86 | 6.71e-04 | 6.89 | 0.000 |
| 11 | 2.3060 | 11.80 | 34.02 | 6.40e-04 | 7.38 | 0.000 |
| 12 | 2.1324 | 11.32 | 34.59 | 6.13e-04 | 7.06 | 0.000 |
| 13 | 1.9813 | 11.95 | 34.62 | 5.89e-04 | 6.59 | 0.000 |
| 14 | 1.8501 | 11.85 | 34.37 | 5.67e-04 | 6.13 | 0.000 |
| 15 | 1.7473 | 11.43 | 34.47 | 5.48e-04 | 6.64 | 0.000 |
| 16 | 1.6721 | 11.97 | 34.53 | 5.31e-04 | 6.88 | 0.000 |
| 17 | 1.6140 | 12.03 | 34.71 | 5.15e-04 | 6.82 | 0.000 |
| 18 | 1.5699 | 12.49 | 35.32 | 5.00e-04 | 6.84 | 0.000 |
| 19 | 1.5309 | 11.96 | 34.63 | 4.87e-04 | 7.13 | 0.000 |
| 20 | 1.5013 | 12.49 | 35.28 | 4.75e-04 | 6.83 | 0.000 |
| 21 | 1.4764 | 12.08 | 34.88 | 4.63e-04 | 6.87 | 0.000 |
| 22 | 1.4574 | 12.24 | 35.40 | 4.52e-04 | 7.08 | 0.000 |
| 23 | 1.4379 | 12.41 | 35.16 | 4.43e-04 | 7.06 | 0.000 |
| 24 | 1.4206 | 11.94 | 34.91 | 4.33e-04 | 7.37 | 0.000 |
| 25 | 1.4039 | 12.21 | 35.38 | 4.24e-04 | 6.85 | 0.000 |
| 26 | 1.3913 | 12.02 | 34.98 | 4.16e-04 | 6.89 | 0.000 |
| 27 | 1.3763 | 11.86 | 34.71 | 4.08e-04 | 6.75 | 0.000 |
| 28 | 1.3663 | 11.88 | 34.60 | 4.01e-04 | 6.77 | 0.000 |
| 29 | 1.3544 | 12.10 | 35.02 | 3.94e-04 | 6.92 | 0.000 |
| 30 | 1.3432 | 11.82 | 34.58 | 3.87e-04 | 7.09 | 0.000 |

### Evaluation: dev (beam 4, n=519)

- BLEU-4 **12.61**, chrF **35.47**
- BLEU n-gram precisions: 34.43, 16.04, 9.70, 6.77; brevity penalty 0.913
- Mean gates: O=0.000
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 4, n=642)

- BLEU-4 **13.03**, chrF **35.99**
- BLEU n-gram precisions: 34.16, 16.41, 9.77, 6.89; brevity penalty 0.935
- Mean gates: O=0.000
- Subset negation (n=9): BLEU-4 1.64, chrF 21.89
- Subset numeral (n=97): BLEU-4 21.69, chrF 43.93
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## c3_headpose_seed1

- **Folder:** `runs/c3_headpose_seed1`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 11.09 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M', 'H'], fusion=gated, seed=1, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes | gate_H |
|---|---|---|---|---|---|---|
| 1 | 6.4427 | 4.25 | 15.42 | 2.22e-04 | 7.36 | 0.214 |
| 2 | 4.8589 | 6.37 | 22.92 | 4.44e-04 | 8.44 | 0.115 |
| 3 | 4.1942 | 7.99 | 25.95 | 6.66e-04 | 8.69 | 0.022 |
| 4 | 3.8440 | 8.87 | 28.34 | 8.88e-04 | 76.62 | 0.002 |
| 5 | 3.6105 | 9.21 | 28.83 | 9.49e-04 | 10.45 | 0.008 |
| 6 | 3.3573 | 10.87 | 31.44 | 8.66e-04 | 9.14 | 0.000 |
| 7 | 3.1222 | 11.04 | 31.66 | 8.02e-04 | 8.60 | 0.000 |
| 8 | 2.8987 | 11.42 | 33.11 | 7.50e-04 | 7.64 | 0.001 |
| 9 | 2.6822 | 11.89 | 33.57 | 7.07e-04 | 7.48 | 0.001 |
| 10 | 2.4755 | 11.07 | 33.22 | 6.71e-04 | 24.55 | 0.004 |
| 11 | 2.2803 | 12.53 | 35.30 | 6.40e-04 | 7.74 | 0.003 |
| 12 | 2.1032 | 11.27 | 34.31 | 6.13e-04 | 10.77 | 0.002 |
| 13 | 1.9574 | 11.65 | 34.67 | 5.89e-04 | 234.98 | 0.001 |
| 14 | 1.8271 | 12.53 | 35.45 | 5.67e-04 | 15.66 | 0.001 |
| 15 | 1.7319 | 12.25 | 35.13 | 5.48e-04 | 80.92 | 0.000 |
| 16 | 1.6567 | 11.57 | 34.61 | 5.31e-04 | 12.77 | 0.000 |
| 17 | 1.6050 | 11.27 | 34.48 | 5.15e-04 | 15.65 | 0.010 |
| 18 | 1.5579 | 12.12 | 34.89 | 5.00e-04 | 12.57 | 0.000 |
| 19 | 1.5248 | 12.06 | 34.49 | 4.87e-04 | 291.78 | 0.000 |
| 20 | 1.4952 | 11.25 | 33.63 | 4.75e-04 | 314.01 | 0.000 |
| 21 | 1.4703 | 11.52 | 34.22 | 4.63e-04 | 5.93 | 0.000 |

### Evaluation: dev (beam 4, n=519)

- BLEU-4 **12.74**, chrF **35.36**
- BLEU n-gram precisions: 33.95, 15.84, 9.60, 6.48; brevity penalty 0.942
- Mean gates: H=0.006
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 4, n=642)

- BLEU-4 **13.12**, chrF **35.82**
- BLEU n-gram precisions: 33.58, 15.92, 9.76, 7.03; brevity penalty 0.948
- Mean gates: H=0.007
- Subset negation (n=9): BLEU-4 0.57, chrF 18.91
- Subset numeral (n=97): BLEU-4 22.30, chrF 43.95
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## c4_all_concat_seed1

- **Folder:** `runs/c4_all_concat_seed1`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 14.13 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M', 'U', 'O', 'H'], fusion=concat, seed=1, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes |
|---|---|---|---|---|---|
| 1 | 6.5592 | 3.40 | 13.99 | 2.22e-04 | 8.30 |
| 2 | 4.8520 | 6.07 | 25.10 | 4.44e-04 | 8.17 |
| 3 | 4.1872 | 8.13 | 26.64 | 6.66e-04 | 7.77 |
| 4 | 3.8422 | 7.44 | 26.29 | 8.88e-04 | 8.28 |
| 5 | 3.6122 | 10.14 | 30.55 | 9.49e-04 | 8.00 |
| 6 | 3.3786 | 10.32 | 31.22 | 8.66e-04 | 8.02 |
| 7 | 3.1599 | 10.95 | 30.82 | 8.02e-04 | 8.21 |
| 8 | 2.9574 | 11.56 | 33.96 | 7.50e-04 | 8.16 |
| 9 | 2.7751 | 11.98 | 34.58 | 7.07e-04 | 7.92 |
| 10 | 2.6036 | 12.13 | 34.46 | 6.71e-04 | 8.01 |
| 11 | 2.4354 | 12.33 | 35.25 | 6.40e-04 | 7.91 |
| 12 | 2.2861 | 12.78 | 36.07 | 6.13e-04 | 7.95 |
| 13 | 2.1426 | 12.41 | 35.82 | 5.89e-04 | 7.98 |
| 14 | 2.0159 | 12.67 | 36.38 | 5.67e-04 | 8.03 |
| 15 | 1.9054 | 12.61 | 36.27 | 5.48e-04 | 7.87 |
| 16 | 1.8110 | 13.47 | 36.82 | 5.31e-04 | 7.83 |
| 17 | 1.7340 | 13.31 | 37.13 | 5.15e-04 | 7.83 |
| 18 | 1.6722 | 12.83 | 36.82 | 5.00e-04 | 7.78 |
| 19 | 1.6206 | 12.91 | 36.33 | 4.87e-04 | 7.85 |
| 20 | 1.5809 | 12.12 | 35.81 | 4.75e-04 | 7.81 |
| 21 | 1.5457 | 13.11 | 36.84 | 4.63e-04 | 7.84 |
| 22 | 1.5175 | 12.96 | 36.65 | 4.52e-04 | 7.86 |
| 23 | 1.4957 | 13.12 | 36.58 | 4.43e-04 | 7.86 |
| 24 | 1.4750 | 12.65 | 36.35 | 4.33e-04 | 7.83 |
| 25 | 1.4560 | 13.07 | 36.91 | 4.24e-04 | 7.82 |
| 26 | 1.4397 | 12.61 | 36.23 | 4.16e-04 | 7.87 |

### Evaluation: dev (beam 4, n=519)

- BLEU-4 **13.33**, chrF **36.79**
- BLEU n-gram precisions: 35.11, 16.95, 10.01, 6.96; brevity penalty 0.934
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 4, n=642)

- BLEU-4 **14.24**, chrF **37.06**
- BLEU n-gram precisions: 36.10, 17.76, 10.63, 7.49; brevity penalty 0.947
- Subset negation (n=9): BLEU-4 1.78, chrF 22.24
- Subset numeral (n=97): BLEU-4 26.14, chrF 47.54
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## c5_all_gated_seed1

- **Folder:** `runs/c5_all_gated_seed1`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 14.66 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M', 'U', 'O', 'H'], fusion=gated, seed=1, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes | gate_U | gate_O | gate_H |
|---|---|---|---|---|---|---|---|---|
| 1 | 6.4571 | 3.09 | 13.69 | 2.22e-04 | 8.82 | 0.076 | 0.251 | 0.127 |
| 2 | 4.8387 | 6.36 | 24.66 | 4.44e-04 | 8.46 | 0.040 | 0.130 | 0.030 |
| 3 | 4.1845 | 8.24 | 26.15 | 6.66e-04 | 8.32 | 0.002 | 0.107 | 0.053 |
| 4 | 3.8367 | 9.13 | 27.90 | 8.88e-04 | 8.21 | 0.002 | 0.131 | 0.001 |
| 5 | 3.6026 | 9.06 | 28.22 | 9.49e-04 | 8.24 | 0.000 | 0.003 | 0.013 |
| 6 | 3.3593 | 10.87 | 30.90 | 8.66e-04 | 8.28 | 0.000 | 0.041 | 0.000 |
| 7 | 3.1220 | 11.54 | 32.68 | 8.02e-04 | 8.27 | 0.000 | 0.027 | 0.000 |
| 8 | 2.9000 | 11.20 | 32.98 | 7.50e-04 | 8.22 | 0.000 | 0.019 | 0.000 |
| 9 | 2.6898 | 11.84 | 33.59 | 7.07e-04 | 8.19 | 0.000 | 0.035 | 0.000 |
| 10 | 2.4866 | 11.82 | 34.04 | 6.71e-04 | 8.35 | 0.000 | 0.006 | 0.000 |
| 11 | 2.2975 | 11.78 | 33.56 | 6.40e-04 | 8.28 | 0.000 | 0.011 | 0.000 |
| 12 | 2.1230 | 12.40 | 34.62 | 6.13e-04 | 8.24 | 0.000 | 0.028 | 0.000 |
| 13 | 1.9701 | 11.92 | 34.24 | 5.89e-04 | 8.29 | 0.000 | 0.023 | 0.000 |
| 14 | 1.8430 | 12.32 | 34.71 | 5.67e-04 | 8.23 | 0.000 | 0.011 | 0.000 |
| 15 | 1.7479 | 11.85 | 34.75 | 5.48e-04 | 8.08 | 0.000 | 0.006 | 0.000 |
| 16 | 1.6691 | 11.26 | 34.00 | 5.31e-04 | 8.05 | 0.000 | 0.016 | 0.001 |
| 17 | 1.6110 | 11.66 | 34.87 | 5.15e-04 | 8.45 | 0.000 | 0.006 | 0.000 |
| 18 | 1.5683 | 12.59 | 35.36 | 5.00e-04 | 9.43 | 0.000 | 0.016 | 0.000 |
| 19 | 1.5330 | 11.65 | 34.21 | 4.87e-04 | 8.13 | 0.000 | 0.003 | 0.000 |
| 20 | 1.5011 | 11.87 | 34.68 | 4.75e-04 | 8.12 | 0.000 | 0.009 | 0.000 |
| 21 | 1.4753 | 11.92 | 34.56 | 4.63e-04 | 8.14 | 0.000 | 0.005 | 0.000 |
| 22 | 1.4556 | 11.98 | 34.87 | 4.52e-04 | 8.12 | 0.000 | 0.004 | 0.000 |
| 23 | 1.4360 | 11.94 | 34.40 | 4.43e-04 | 8.23 | 0.000 | 0.015 | 0.000 |
| 24 | 1.4202 | 11.57 | 35.22 | 4.33e-04 | 8.23 | 0.000 | 0.006 | 0.000 |
| 25 | 1.4066 | 12.21 | 35.06 | 4.24e-04 | 8.87 | 0.000 | 0.002 | 0.000 |
| 26 | 1.3910 | 12.29 | 34.90 | 4.16e-04 | 10.51 | 0.000 | 0.002 | 0.000 |
| 27 | 1.3793 | 12.12 | 35.00 | 4.08e-04 | 8.25 | 0.000 | 0.005 | 0.000 |
| 28 | 1.3646 | 12.22 | 34.82 | 4.01e-04 | 8.23 | 0.000 | 0.000 | 0.000 |

### Evaluation: dev (beam 4, n=519)

- BLEU-4 **13.52**, chrF **35.95**
- BLEU n-gram precisions: 35.35, 17.08, 10.40, 7.13; brevity penalty 0.930
- Mean gates: H=0.000, O=0.017, U=0.000
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 4, n=642)

- BLEU-4 **12.78**, chrF **35.32**
- BLEU n-gram precisions: 33.24, 15.46, 9.32, 6.72; brevity penalty 0.954
- Mean gates: H=0.000, O=0.019, U=0.000
- Subset negation (n=9): BLEU-4 2.19, chrF 25.80
- Subset numeral (n=97): BLEU-4 24.97, chrF 45.31
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## c5_all_gated_seed2

- **Folder:** `runs/c5_all_gated_seed2`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 14.66 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M', 'U', 'O', 'H'], fusion=gated, seed=2, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes | gate_U | gate_O | gate_H |
|---|---|---|---|---|---|---|---|---|
| 1 | 6.4533 | 2.89 | 15.83 | 2.22e-04 | 8.77 | 0.099 | 0.099 | 0.073 |
| 2 | 4.8637 | 6.40 | 25.37 | 4.44e-04 | 8.86 | 0.118 | 0.098 | 0.049 |
| 3 | 4.2226 | 8.04 | 26.03 | 6.66e-04 | 8.41 | 0.012 | 0.101 | 0.102 |
| 4 | 3.8732 | 9.49 | 27.78 | 8.88e-04 | 8.32 | 0.052 | 0.023 | 0.018 |
| 5 | 3.6352 | 9.01 | 28.00 | 9.49e-04 | 8.54 | 0.000 | 0.000 | 0.000 |
| 6 | 3.3825 | 10.63 | 31.49 | 8.66e-04 | 8.21 | 0.000 | 0.000 | 0.000 |
| 7 | 3.1437 | 10.57 | 31.57 | 8.02e-04 | 8.31 | 0.000 | 0.001 | 0.000 |
| 8 | 2.9202 | 11.72 | 32.91 | 7.50e-04 | 8.37 | 0.000 | 0.001 | 0.000 |
| 9 | 2.7120 | 11.89 | 33.84 | 7.07e-04 | 8.32 | 0.000 | 0.000 | 0.000 |
| 10 | 2.5088 | 13.01 | 34.33 | 6.71e-04 | 8.45 | 0.000 | 0.000 | 0.000 |
| 11 | 2.3207 | 11.82 | 34.25 | 6.40e-04 | 8.38 | 0.000 | 0.000 | 0.000 |
| 12 | 2.1372 | 11.62 | 34.67 | 6.13e-04 | 8.38 | 0.000 | 0.000 | 0.000 |
| 13 | 1.9825 | 11.84 | 34.82 | 5.89e-04 | 1673.55 | 0.000 | 0.000 | 0.000 |
| 14 | 1.8556 | 11.68 | 34.37 | 5.67e-04 | 8.77 | 0.000 | 0.000 | 0.000 |
| 15 | 1.7533 | 11.42 | 33.80 | 5.48e-04 | 8.46 | 0.000 | 0.000 | 0.000 |
| 16 | 1.6758 | 11.73 | 34.83 | 5.31e-04 | 8.40 | 0.000 | 0.000 | 0.000 |
| 17 | 1.6169 | 12.20 | 35.07 | 5.15e-04 | 7.85 | 0.000 | 0.000 | 0.000 |
| 18 | 1.5690 | 11.71 | 34.30 | 5.00e-04 | 7.90 | 0.000 | 0.000 | 0.000 |
| 19 | 1.5309 | 11.79 | 34.79 | 4.87e-04 | 341.09 | 0.000 | 0.000 | 0.000 |
| 20 | 1.5044 | 11.41 | 35.00 | 4.75e-04 | 19.46 | 0.000 | 0.000 | 0.000 |

### Evaluation: dev (beam 4, n=519)

- BLEU-4 **13.38**, chrF **34.96**
- BLEU n-gram precisions: 35.26, 16.89, 10.58, 7.49; brevity penalty 0.908
- Mean gates: H=0.000, O=0.000, U=0.000
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 4, n=642)

- BLEU-4 **12.94**, chrF **34.81**
- BLEU n-gram precisions: 34.39, 15.96, 9.71, 7.08; brevity penalty 0.928
- Mean gates: H=0.000, O=0.000, U=0.000
- Subset negation (n=9): BLEU-4 4.54, chrF 21.34
- Subset numeral (n=97): BLEU-4 22.01, chrF 43.18
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## c5_all_gated_seed3

- **Folder:** `runs/c5_all_gated_seed3`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 14.66 M parameters, 7096 train / 519 dev videos
- **Settings:** streams=['M', 'U', 'O', 'H'], fusion=gated, seed=3, d_model=256, heads=4, ff_dim=1024, encoder_layers={'M': 4, 'other': 1}, temporal_layers=2, decoder_layers=3, dropout=0.1, cue_dropout=0.2, lr=0.001, warmup_steps=1000, weight_decay=0.01, label_smoothing=0.1, batch_size=32, max_epochs=30, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes | gate_U | gate_O | gate_H |
|---|---|---|---|---|---|---|---|---|
| 1 | 6.4739 | 3.36 | 14.26 | 2.22e-04 | 19.96 | 0.087 | 0.100 | 0.219 |
| 2 | 4.8571 | 7.46 | 23.21 | 4.44e-04 | 17.63 | 0.060 | 0.070 | 0.137 |
| 3 | 4.2089 | 7.19 | 25.50 | 6.66e-04 | 18.30 | 0.002 | 0.002 | 0.052 |
| 4 | 3.8599 | 9.25 | 28.10 | 8.88e-04 | 18.86 | 0.000 | 0.007 | 0.000 |
| 5 | 3.6236 | 9.68 | 29.40 | 9.49e-04 | 20.17 | 0.000 | 0.000 | 0.000 |
| 6 | 3.3776 | 10.52 | 30.76 | 8.66e-04 | 18.50 | 0.000 | 0.000 | 0.000 |
| 7 | 3.1419 | 10.85 | 31.21 | 8.02e-04 | 18.39 | 0.000 | 0.000 | 0.000 |
| 8 | 2.9245 | 11.16 | 31.86 | 7.50e-04 | 19.07 | 0.000 | 0.000 | 0.000 |
| 9 | 2.7167 | 11.31 | 33.06 | 7.07e-04 | 18.96 | 0.001 | 0.000 | 0.000 |
| 10 | 2.5143 | 11.76 | 33.90 | 6.71e-04 | 19.09 | 0.000 | 0.000 | 0.000 |
| 11 | 2.3198 | 12.39 | 34.57 | 6.40e-04 | 35.57 | 0.000 | 0.000 | 0.000 |
| 12 | 2.1426 | 11.56 | 33.58 | 6.13e-04 | 26.06 | 0.000 | 0.000 | 0.000 |
| 13 | 1.9889 | 11.15 | 33.85 | 5.89e-04 | 17.70 | 0.000 | 0.000 | 0.000 |
| 14 | 1.8622 | 11.96 | 34.57 | 5.67e-04 | 17.80 | 0.000 | 0.000 | 0.000 |
| 15 | 1.7605 | 11.98 | 35.38 | 5.48e-04 | 17.46 | 0.000 | 0.000 | 0.000 |
| 16 | 1.6821 | 12.05 | 34.35 | 5.31e-04 | 17.62 | 0.000 | 0.000 | 0.000 |
| 17 | 1.6190 | 12.46 | 34.81 | 5.15e-04 | 17.91 | 0.000 | 0.000 | 0.000 |
| 18 | 1.5762 | 12.03 | 34.75 | 5.00e-04 | 17.71 | 0.000 | 0.000 | 0.000 |
| 19 | 1.5371 | 11.99 | 34.82 | 4.87e-04 | 17.74 | 0.000 | 0.000 | 0.000 |
| 20 | 1.5077 | 11.91 | 34.76 | 4.75e-04 | 17.83 | 0.000 | 0.000 | 0.000 |
| 21 | 1.4822 | 12.38 | 35.05 | 4.63e-04 | 18.37 | 0.000 | 0.000 | 0.000 |
| 22 | 1.4600 | 12.46 | 35.25 | 4.52e-04 | 18.47 | 0.000 | 0.000 | 0.000 |
| 23 | 1.4422 | 12.10 | 34.48 | 4.43e-04 | 18.60 | 0.000 | 0.000 | 0.000 |
| 24 | 1.4255 | 11.89 | 35.11 | 4.33e-04 | 19.03 | 0.000 | 0.000 | 0.000 |
| 25 | 1.4071 | 12.21 | 35.09 | 4.24e-04 | 18.91 | 0.000 | 0.000 | 0.000 |
| 26 | 1.3946 | 12.43 | 35.26 | 4.16e-04 | 19.62 | 0.000 | 0.000 | 0.000 |
| 27 | 1.3791 | 12.32 | 35.32 | 4.08e-04 | 19.51 | 0.000 | 0.000 | 0.000 |

### Evaluation: dev (beam 4, n=519)

- BLEU-4 **12.43**, chrF **34.73**
- BLEU n-gram precisions: 33.42, 15.82, 9.52, 6.72; brevity penalty 0.916
- Mean gates: H=0.000, O=0.000, U=0.000
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 4, n=642)

- BLEU-4 **13.39**, chrF **35.81**
- BLEU n-gram precisions: 33.97, 16.32, 9.77, 7.08; brevity penalty 0.957
- Mean gates: H=0.000, O=0.000, U=0.000
- Subset negation (n=9): BLEU-4 4.67, chrF 21.76
- Subset numeral (n=97): BLEU-4 23.65, chrF 43.64
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`
