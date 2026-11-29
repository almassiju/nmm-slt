"""Stage 3: data-quality gate (go/no-go per cue).

1) Report detection rates per split from data/raw/<split>/*.npz
2) Draw the detected points on up to N sample frames (saved by extract.py) so two people
   can check them by eye, and write a checklist CSV to fill in
3) After the checklist is filled in (y/n), --decide applies the rule and writes
   results/gate_decision.md

  python -m nmslt.gate --split dev --sample 100          # steps 1 + 2
  python -m nmslt.gate --split dev --decide              # step 3, after filling the CSV

Rule (proposed setting, change with --min_rate / --min_ok):
  a face cue passes if the face is detected in >= 90% of frames AND >= 90% of checked
  frames have the points in the right place.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

from .landmarks import MOUTH, UPPER_FACE
from .theme import bgr

COLS = ["left_hand", "right_hand", "face", "pose"]


def detection_rates(raw_dir: Path) -> tuple[np.ndarray, int, int]:
    tot, n, nv = np.zeros(4), 0, 0
    for f in sorted(raw_dir.glob("*.npz")):
        m = np.load(f)["mask"]
        tot += m.sum(0)
        n += len(m)
        nv += 1
    return (tot / max(n, 1)), n, nv


def draw(img: np.ndarray, raw: dict, t: int, scale: int = 3) -> np.ndarray:
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def pts(arr, idx, color, r=2):
        for i in idx:
            x, y = arr[i, 0] * scale, arr[i, 1] * scale
            cv2.circle(img, (int(x), int(y)), r, color, -1, lineType=cv2.LINE_AA)

    m = raw["mask"][t]
    if m[2]:
        pts(raw["face"][t], UPPER_FACE, bgr("U"), 2)   # purple: brows/eyes
        pts(raw["face"][t], MOUTH, bgr("O"), 2)        # pink: lips
    if m[0]:
        pts(raw["lh"][t], range(21), bgr("M"), 3)
    if m[1]:
        pts(raw["rh"][t], range(21), bgr("M"), 3)
    if m[3]:
        pts(raw["pose"][t], [11, 12, 13, 14, 15, 16], bgr("H"), 4)
    return img


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--sample", type=int, default=100)
    ap.add_argument("--decide", action="store_true")
    ap.add_argument("--min_rate", type=float, default=0.90)
    ap.add_argument("--min_ok", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    data = Path(args.data)
    gate_dir = data / "gate" / args.split
    gate_dir.mkdir(parents=True, exist_ok=True)
    checklist = gate_dir / "checklist.csv"

    rates, nframes, nvid = detection_rates(data / "raw" / args.split)
    print(f"{args.split}: {nvid} videos, {nframes} frames")
    for c, r in zip(COLS, rates):
        print(f"  {c:11s} detected in {100*r:5.1f}% of frames")
    with open(gate_dir / "detection_rates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "videos", "frames"] + COLS)
        w.writerow([args.split, nvid, nframes] + [f"{r:.4f}" for r in rates])

    if not args.decide:
        samples = sorted((data / "samples" / args.split).glob("*.jpg"))
        random.Random(args.seed).shuffle(samples)
        samples = samples[: args.sample]
        rows = []
        for p in samples:
            name, t = p.stem.rsplit("__t", 1)
            raw = dict(np.load(data / "raw" / args.split / f"{name}.npz"))
            out = draw(cv2.imread(str(p)), raw, int(t))
            op = gate_dir / f"{p.stem}.png"
            cv2.imwrite(str(op), out)
            rows.append([op.name, "", "", "", ""])
        with open(checklist, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "brows_eyes_ok(y/n)", "lips_ok(y/n)", "hands_ok(y/n)", "comment"])
            w.writerows(rows)
        print(f"\n{len(rows)} annotated frames in {gate_dir}")
        print("Purple = brows/eyes (U), pink = lips (O), orange = hands, teal = arms.")
        print(f"Open each image, fill {checklist} with y/n, then run with --decide.")
        if len(rows) < args.sample:
            print(f"[note] only {len(rows)} sample frames exist; lower --sample_every in extract.py for more.")
        return

    # decision
    ok = {"U": [], "O": [], "M": []}
    with open(checklist, newline="") as f:
        for r in csv.DictReader(f):
            for key, col in (("U", "brows_eyes_ok(y/n)"), ("O", "lips_ok(y/n)"), ("M", "hands_ok(y/n)")):
                v = (r.get(col) or "").strip().lower()
                if v in ("y", "n"):
                    ok[key].append(v == "y")
    face_rate = rates[2]
    lines = [f"# Gate decision ({args.split})", "",
             f"Face detected in {100*face_rate:.1f}% of frames (rule: >= {100*args.min_rate:.0f}%).", ""]
    lines.append("| Cue | Frames checked | Correct | Decision |")
    lines.append("| --- | --- | --- | --- |")
    decisions = {}
    for key, label in (("U", "Upper face"), ("O", "Mouth"), ("M", "Hands")):
        n = len(ok[key])
        frac = (sum(ok[key]) / n) if n else float("nan")
        rate_ok = True if key == "M" else face_rate >= args.min_rate
        passed = n > 0 and frac >= args.min_ok and rate_ok
        decisions[key] = passed
        lines.append(f"| {label} ({key}) | {n} | {100*frac:.0f}% | {'PASS' if passed else 'FAIL'} |")
    h_pass = face_rate >= args.min_rate
    lines.append(f"| Head pose (H) | from face mesh | rate {100*face_rate:.1f}% | {'PASS' if h_pass else 'FAIL'} |")
    lines += ["", "If a cue fails: re-run extract.py on dev with --upsample 2 --overwrite and repeat the gate once.",
              "If it still fails, drop that cue and state it in the paper."]
    out = Path("results") / "gate_decision.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
