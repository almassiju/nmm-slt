"""Create a tiny SYNTHETIC dataset in the exact format extract.py produces.

Use it to check that the whole pipeline runs on your machine in a few minutes, before the
real 39 GB dataset is downloaded. Numbers it produces mean nothing about sign language.

Design: each German word is "signed" by a word-specific right-hand movement; the word
"nicht" is additionally marked by raised eyebrows and a headshake, so the face streams
carry information the hands do not.

  python scripts/make_synthetic.py --out data_synth --n_train 300 --n_dev 40 --n_test 40
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

WORDS = ["morgen", "regen", "sonne", "im", "norden", "sueden", "wind", "schnee", "warm", "kalt",
         "zehn", "grad", "wolken", "am", "tag"]
NEG = "nicht"


def base_face(rng):
    """A plausible 478-point face cloud (ellipsoid) around the origin, pixel scale ~25 px."""
    u = rng.uniform(0, 2 * np.pi, 478)
    v = rng.uniform(-1, 1, 478)
    r = np.sqrt(1 - v ** 2)
    return np.stack([18 * r * np.cos(u), 25 * v, 10 * r * np.sin(u)], 1).astype(np.float32)


def make_video(sentence, rng, face0, word_code):
    frames_per_word = 8
    T = frames_per_word * len(sentence) + 6
    W, H = 210, 260
    pose = np.zeros((T, 33, 3), np.float32)
    lh = np.zeros((T, 21, 3), np.float32)
    rh = np.zeros((T, 21, 3), np.float32)
    face = np.zeros((T, 478, 3), np.float32)
    mask = np.ones((T, 4), np.uint8)
    sx, sy = W / 2 + rng.normal(0, 3), 190 + rng.normal(0, 3)
    sw = 70 + rng.normal(0, 3)
    pose[:, 11, :2] = [sx + sw / 2, sy]
    pose[:, 12, :2] = [sx - sw / 2, sy]
    pose[:, 13, :2] = [sx + sw / 2 + 10, sy + 40]
    pose[:, 14, :2] = [sx - sw / 2 - 10, sy + 40]
    hand_shape = rng.normal(0, 6, (21, 3)).astype(np.float32)
    neg_frames = np.zeros(T, bool)
    for wi, w in enumerate(sentence):
        a, b = wi * frames_per_word + 3, (wi + 1) * frames_per_word + 3
        f, ph, amp = word_code[w]
        t = np.arange(b - a)
        cx = sx - 20 + amp * np.cos(f * t + ph)
        cy = sy - 40 + amp * np.sin(f * t + 2 * ph)
        rh[a:b] = hand_shape + np.stack([cx, cy, np.zeros_like(cx)], 1)[:, None, :]
        if w == NEG:
            neg_frames[a:b] = True
    rh[:3] = rh[3]
    rh[-3:] = rh[-4]
    lh[:] = hand_shape + np.array([sx + 25, sy + 20, 0])
    pose[:, 15, :2] = rh[:, 0, :2]
    pose[:, 16, :2] = lh[:, 0, :2]
    yaw = np.where(neg_frames, 0.35 * np.sin(np.arange(T) * 1.5), 0.0) + rng.normal(0, 0.02, T)
    for t in range(T):
        c, s = np.cos(yaw[t]), np.sin(yaw[t])
        Rm = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
        f = face0.copy()
        if neg_frames[t]:
            f[[46, 52, 53, 55, 63, 65, 66, 70, 105, 107, 276, 282, 283, 285, 293, 295, 296, 300, 334, 336], 1] -= 4
        face[t] = f @ Rm.T + np.array([sx, sy - 75, 0])
    noise = lambda x: x + rng.normal(0, 0.5, x.shape).astype(np.float32)
    return {"pose": noise(pose), "face": noise(face), "lh": noise(lh), "rh": noise(rh), "mask": mask,
            "frame_idx": np.arange(0, 2 * T, 2, dtype=np.int32), "img_wh": np.array([W, H], np.int32)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--n_dev", type=int, default=40)
    ap.add_argument("--n_test", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    word_code = {w: (rng.uniform(0.3, 1.2), rng.uniform(0, 3), rng.uniform(8, 25)) for w in WORDS}
    word_code[NEG] = word_code["morgen"]  # same hands as "morgen": only the face tells them apart
    face0 = base_face(rng)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    for split, n in (("train", args.n_train), ("dev", args.n_dev), ("test", args.n_test)):
        (out / "raw" / split).mkdir(parents=True, exist_ok=True)
        rows = ["name|video|start|end|speaker|orth|translation"]
        for i in range(n):
            sent = list(rng.choice(WORDS, rng.integers(3, 6)))
            if rng.random() < 0.4:
                sent.insert(int(rng.integers(1, len(sent))), NEG)
            name = f"synth_{split}_{i:04d}"
            np.savez_compressed(out / "raw" / split / f"{name}.npz", **make_video(sent, rng, face0, word_code))
            rows.append(f"{name}|{split}/{name}/1/*.png|-1|-1|Signer01|SYNTH|{' '.join(sent)}")
        (out / "annotations" / f"PHOENIX-2014-T.{split}.corpus.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"{split}: {n} synthetic videos")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
