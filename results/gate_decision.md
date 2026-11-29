# Gate decision (dev)

Face detected in 96.4% of frames (rule: >= 90%).

| Cue | Frames checked | Correct | Decision |
| --- | --- | --- | --- |
| Upper face (U) | 100 | 98% | PASS |
| Mouth (O) | 100 | 98% | PASS |
| Hands (M) | 100 | 74% | FAIL |
| Head pose (H) | from face mesh | rate 96.4% | PASS |

If a cue fails: re-run extract.py on dev with --upsample 2 --overwrite and repeat the gate once.
If it still fails, drop that cue and state it in the paper.
