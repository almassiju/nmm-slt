# Demo checklist — presentation day

For the person running the demo. Everything runs **offline** on the team laptop (Windows, CPU only).
Total demo time: about 8–10 minutes. All numbers below come from files in `results/`; the source is named
next to each one. They match Table 3 of the paper (`paper/term2_final/F459_TermII_Team_06.pdf`).

---

## A. Day before (about 20 min)

1. Plug in the laptop and set sleep to **Never** (Settings → System → Power).
2. Open PowerShell in `E:\nmm-slt` and run:
   ```powershell
   .venv\Scripts\Activate.ps1
   python scripts\check_setup.py          # every line [ok], ends with ALL GOOD
   python -m pytest -q                    # 15 passed
   ```
3. Check that the six backup videos exist and play: `results\demo_backup\c4_*.mp4` and `c5_*.mp4` (section D).
4. Do one full rehearsal of section C. (Checked on 29 Nov: the live window and the webcam window both open.)

## B. On the day, 10 minutes before

```powershell
cd E:\nmm-slt
.venv\Scripts\Activate.ps1
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"   # never try the internet
$env:OPENBLAS_NUM_THREADS = "1"
```
- Close Chrome, Teams and other heavy programs. The laptop has 8 GB of RAM.
- Open in advance (each in its own window):
  - `paper\term2_final\F459_TermII_Team_06.pdf` (Table 3, Figures 2 and 3)
  - `results\fig_gates.png`
  - the backup videos folder `results\demo_backup\`
- `HF_HOME` is already set to `E:\nmm-slt\.hf-cache` for this Windows user, where the English model
  (Helsinki-NLP/opus-mt-de-en) is cached. The MediaPipe model is `models\holistic_landmarker.task`.

## C. Running order

| # | Show | How | Say (key message) |
|---|---|---|---|
| 1 | **Pipeline** | Paper, Figure 1 | Video → MediaPipe landmarks → hands stream M + face cues U (upper face), O (mouth), H (head pose) → encoders → fusion (concatenation C4, or the proposed per-frame gates C5) → German sentence. |
| 2 | **Main demo: C4 vs C0** | Command 1 below | Real test video with landmarks. Orange = hands, purple = upper face, pink = mouth, teal = head. At the end: reference, hands-only baseline (C0) and C4, the best model. Green = word matches the reference. The English line is an *automatic* translation for the audience; all scores are on German. |
| 3 | **Results table** | Paper, Table 3 | Test BLEU-4, 3 seeds each (`results/summary.csv`): C0 13.11 ± 0.34, **C4 14.56 ± 0.50**, C5 13.04 ± 0.32. C4 − C0 = +1.46 BLEU-4, 95 % interval +0.75 to +2.16 (`results/ci_95.csv`), p < 0.001 (`results/significance.csv`); also +1.58 chrF and +2.15 ROUGE-L. |
| 4 | **Gated model C5** | Command 2 below | Same four streams as C4, but fused by the proposed gates. The bars on the right are the gates, frame by frame: they stay near zero. C5 is not better than C0 (−0.07 BLEU-4, p = 0.840). |
| 5 | **Why: the gates close** | `results\fig_gates.png`, paper Figure 3b | No gate is above 0.1 on more than 0.87 % of test timesteps (`results/gate_stats.csv`); in training they fall to almost zero within 5 epochs. C4 shows the face landmarks carry useful signal (face detected in about 96 % of frames, `results/detection_table.csv`), so the gating design is the problem, not the data. |
| 6 | **Webcam mode** | Command 3 below | Live tracking of brows, mouth and head as meters. Say clearly that the model only knows weather-forecast signing by 9 PHOENIX signers, so we show tracking, not translation. |

### Commands

**1. Main demo: C4 vs C0** (real video):
```powershell
python -m nmslt.live_demo --run runs/c4_all_concat_seed1 --compare runs/c0_manual_seed1 --videos results/demo_backup/picks.txt --frames_root datasets/PHOENIX-2014-T-release-v3
```

**2. Gated model C5 vs C0** (gate bars):
```powershell
python -m nmslt.live_demo --run runs/c5_all_gated_seed1 --compare runs/c0_manual_seed1 --videos results/demo_backup/picks.txt --frames_root datasets/PHOENIX-2014-T-release-v3
```
- Keys: `SPACE` pause, `N` next, `R` replay, `S` screenshot, `Q` quit.
- Leave out `--frames_root` to show the skeleton view (the model sees only landmarks, never pixels).
- Seed 1 is used for every model, as in Table 5 of the paper. It is a fixed choice, not picked on test.

**3. Webcam** (keep a neutral face for the first 2 seconds: calibration):
```powershell
python -m nmslt.live_demo --webcam
```

**Note on demo sentences.** The demo translates one video at a time, while the scores and Table 5 of the paper come
from batches of 64 videos. Because of a padding effect in the encoder (`results/padding_check_dev.txt`, paper
Limitations (v)), some demo sentences differ from the paper. Video 1 is the paper's Table 5 sentence: in the paper C4
outputs "… den sechsten dezember", in the one-at-a-time demo "… den siebten dezember". If asked, say: "the reported
scores use fixed batches; one-at-a-time decoding changes individual sentences but corpus BLEU-4 by at most 0.26 on dev."

### The three demo videos (`results/demo_backup/picks.txt`)

Demo outputs below are from the one-at-a-time renders of 29 Nov (seed 1 models).

| Video | Reference | C0 | C4 | C5 |
|---|---|---|---|---|
| `04December_2009_Friday_tagesschau-833` (paper Table 5) | und nun die wettervorhersage für morgen samstag den fünften dezember | wrong sentence | right except the date (*siebten*) | wrong sentence |
| `07April_2010_Wednesday_heute-1630` (negation "nicht mehr") | in den nächsten tagen wird das dann nicht mehr der fall sein … kühler … zum wochenende hin | repeats "wechselhaft" | close paraphrase, negation missing | close paraphrase, negation missing |
| `19April_2010_Monday_heute-782` | jetzt wünsche ich ihnen noch einen schönen abend | exact | exact | wrong ("liebe zuschauer guten abend") |

## D. If something fails

| Problem | What to do |
|---|---|
| Live window does not open, crashes or is slow | Play the backup MP4s in `results\demo_backup\` with the normal video player: `c4_*.mp4` (C4 vs C0) for step 2, `c5_*.mp4` (C5 vs C0, gate bars) for step 4. Same content, pre-rendered offline. |
| `[english] could not load ...` message | Fine: the demo continues with German only. Say the English line is optional. |
| Window freezes on the first video | Wait 20–30 s: the first run loads the models. Then press `N`. |
| Webcam not found | Try `--camera 1`. If it still fails, skip step 6. |
| `MemoryError` or very slow | Close other programs, run again; if it still fails, use the backup MP4s. |
| `No module named ...` | The venv is not active: run `.venv\Scripts\Activate.ps1` again. |
| Frames folder not found | Leave out `--frames_root`: the demo then shows the skeleton view, which still works. |
| Everything fails | Show `docs\live_demo_screenshot.png`, `results\fig_gates.png` and Table 3 in the paper. |

## E. Re-render the backup videos (only if they are missing)

About 1–2 minutes per video on CPU. Video names are in `results/demo_backup/picks.txt`.
```powershell
foreach ($v in Get-Content results\demo_backup\picks.txt) {
  python -m nmslt.live_demo --run runs/c4_all_concat_seed1 --compare runs/c0_manual_seed1 `
    --video $v --frames_root datasets/PHOENIX-2014-T-release-v3 --save results/demo_backup/c4_$v.mp4 --no_window
  python -m nmslt.live_demo --run runs/c5_all_gated_seed1 --compare runs/c0_manual_seed1 `
    --video $v --frames_root datasets/PHOENIX-2014-T-release-v3 --save results/demo_backup/c5_$v.mp4 --no_window
}
```
