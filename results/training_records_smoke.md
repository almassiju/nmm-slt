# Training records

Generated 2026-11-09 21:11 from: runs_synth. Rebuild with `python scripts/collect_records.py`.

## Summary

| run | status | epochs | train min | best dev BLEU-4 | dev BLEU-4 | dev chrF | test BLEU-4 | test chrF |
|---|---|---|---|---|---|---|---|---|
| smoke_c0_seed1 | finished | 3 | 0.1 | 0.11 | 0.07 | 6.68 | 0.09 | 7.97 |
| smoke_c5_seed1 | finished | 4 | 0.3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## smoke_c0_seed1

- **Folder:** `runs_synth/smoke_c0_seed1`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 0.18 M parameters, 300 train / 40 dev videos
- **Settings:** streams=['M'], fusion=none, seed=1, d_model=64, heads=4, ff_dim=128, encoder_layers={'M': 1, 'other': 1}, temporal_layers=1, decoder_layers=1, dropout=0.1, cue_dropout=0.2, lr=0.0005, warmup_steps=20, weight_decay=0.01, label_smoothing=0.1, batch_size=16, max_epochs=3, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes |
|---|---|---|---|---|---|
| 1 | 4.4627 | 0.11 | 0.67 | 4.75e-04 | 0.10 |
| 2 | 3.0144 | 0.00 | 0.00 | 3.63e-04 | 0.02 |
| 3 | 2.8488 | 0.00 | 0.00 | 2.96e-04 | 0.01 |

### Evaluation: dev (beam 2, n=40)

- BLEU-4 **0.07**, chrF **6.68**
- BLEU n-gram precisions: 0.85, 0.06, 0.03, 0.02; brevity penalty 1.000
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 2, n=40)

- BLEU-4 **0.09**, chrF **7.97**
- BLEU n-gram precisions: 1.10, 0.07, 0.04, 0.02; brevity penalty 1.000
- Subset negation (n=9): BLEU-4 0.00, chrF 5.47
- Subset numeral (n=9): BLEU-4 0.34, chrF 7.76
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## smoke_c5_seed1

- **Folder:** `runs_synth/smoke_c5_seed1`
- **Status:** finished
- **Environment:** torch 2.15.0+cpu, device cpu, 0.49 M parameters, 300 train / 40 dev videos
- **Settings:** streams=['M', 'U', 'O', 'H'], fusion=gated, seed=1, d_model=64, heads=4, ff_dim=128, encoder_layers={'M': 1, 'other': 1}, temporal_layers=1, decoder_layers=1, dropout=0.1, cue_dropout=0.2, lr=0.0005, warmup_steps=20, weight_decay=0.01, label_smoothing=0.1, batch_size=16, max_epochs=3, patience=10, beam_size=4

### Per-epoch log

| epoch | train_loss | dev_bleu4 | dev_chrf | lr | minutes | gate_U | gate_O | gate_H |
|---|---|---|---|---|---|---|---|---|
| 1 | 4.5571 | 0.00 | 0.00 | 4.75e-04 | 0.05 | 0.911 | 0.570 | 0.838 |
| 2 | 2.9841 | 0.00 | 0.00 | 3.63e-04 | 0.05 | 0.991 | 0.972 | 0.982 |
| 3 | 2.8549 | 0.00 | 0.00 | 2.96e-04 | 0.04 | 0.995 | 0.987 | 0.990 |
| 4 | 2.8416 | 0.00 | 0.00 | 2.56e-04 | 0.12 | 0.996 | 0.990 | 0.992 |

### Evaluation: dev (beam 2, n=40)

- BLEU-4 **0.00**, chrF **0.00**
- BLEU n-gram precisions: 0.00, 0.00, 0.00, 0.00; brevity penalty 0.000
- Mean gates: H=0.838, O=0.570, U=0.911
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

### Evaluation: test (beam 2, n=40)

- BLEU-4 **0.00**, chrF **0.00**
- BLEU n-gram precisions: 0.00, 0.00, 0.00, 0.00; brevity penalty 0.000
- Mean gates: H=0.842, O=0.557, U=0.909
- Subset negation (n=9): BLEU-4 0.00, chrF 0.00
- Subset numeral (n=9): BLEU-4 0.00, chrF 0.00
- Signatures: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` / `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`
