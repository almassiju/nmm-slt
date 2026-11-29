"""Stage 4: normalise landmarks and split them into the cue streams.

For every raw file written by extract.py:
  1. normalise to the signer: origin = shoulder midpoint, unit = shoulder width
  2. fit a rigid (similarity) Procrustes alignment of the face mesh to the TRAIN mean face
     -> head pose H = yaw, pitch, roll + translation
     -> face points mapped back into the head frame, so a headshake no longer looks like
        eyebrow or mouth movement
  3. write the streams used by the model to data/cache/<split>/<video>.npz:
       M (T,48,3)  manual: left hand 21, right hand 21, arms 6
       U (T,60,3)  upper face (brows, eyelids, irises), head frame, minus mean face
       O (T,40,3)  lips, head frame, minus mean face
       H (T,6)     yaw, pitch, roll (rad), translation x, y, z
       F (T,100,3) the same 100 face points WITHOUT head-pose removal (control, config C9)
       mask (T,4)  [left_hand, right_hand, face, pose]
  4. write data/stats/mean_face.npy and data/stats/stream_stats.npz (TRAIN only)
  5. leakage check: no video name in two splits

  python -m nmslt.partition --data data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .landmarks import MOUTH, POSE_ARM, POSE_L_SHOULDER, POSE_R_SHOULDER, UPPER_FACE

FACE_SEL = UPPER_FACE + MOUTH  # 100 points


# normalisation
def _fill(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid rows by nearest valid row (forward, then backward)."""
    out = values.copy()
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return out
    pos = np.searchsorted(idx, np.arange(len(values)))
    left = idx[np.clip(pos - 1, 0, len(idx) - 1)]
    right = idx[np.clip(pos, 0, len(idx) - 1)]
    choose = np.where(np.abs(np.arange(len(values)) - left) <= np.abs(right - np.arange(len(values))), left, right)
    out[~valid] = values[choose[~valid]]
    return out


def signer_frame(pose: np.ndarray, mask_pose: np.ndarray, img_wh=(210, 260)) -> tuple[np.ndarray, float]:
    """Per-frame origin (shoulder midpoint) and one per-video scale (median shoulder width)."""
    T = len(pose)
    ls, rs = pose[:, POSE_L_SHOULDER, :2], pose[:, POSE_R_SHOULDER, :2]
    valid = mask_pose.astype(bool)
    if valid.sum() == 0:
        w, h = img_wh
        return np.tile(np.array([w / 2, h * 0.75, 0.0], np.float32), (T, 1)), float(w) / 2.5
    centre = np.zeros((T, 3), np.float32)
    centre[:, :2] = (ls + rs) / 2
    centre = _fill(centre, valid)
    width = np.linalg.norm(ls - rs, axis=1)
    scale = float(np.median(width[valid]))
    return centre, max(scale, 1e-3)


def normalise(raw: dict) -> dict:
    mask = raw["mask"].astype(bool)
    centre, scale = signer_frame(raw["pose"], mask[:, 3], tuple(raw.get("img_wh", (210, 260))))
    out = {}
    for k, col in (("lh", 0), ("rh", 1), ("face", 2), ("pose", 3)):
        x = (raw[k] - centre[:, None, :]) / scale
        x[~mask[:, col]] = 0.0
        out[k] = x.astype(np.float32)
    out["mask"] = raw["mask"].astype(np.uint8)
    return out


# Procrustes
def centre_unit(x: np.ndarray) -> np.ndarray:
    """Centre a (N,3) or (T,N,3) point set and scale it to unit RMS distance."""
    c = x - x.mean(axis=-2, keepdims=True)
    rms = np.sqrt((c ** 2).sum(-1).mean(-1, keepdims=True))[..., None]
    return c / np.maximum(rms, 1e-8)


def procrustes(X: np.ndarray, mu: np.ndarray):
    """Similarity alignment of each frame's face X[t] (N,3) to the mean face mu (N,3, centred).

    Finds R (rotation), s (scale), t (translation) with X[t] ~= s * mu @ R.T + t.
    Returns R (T,3,3), s (T,), t (T,3).
    """
    t = X.mean(axis=1)
    Xc = X - t[:, None, :]
    C = np.einsum("ni,tnj->tij", mu, Xc)            # sum_n mu_n x_n^T
    U, S, Vt = np.linalg.svd(C)
    V = np.transpose(Vt, (0, 2, 1))
    d = np.sign(np.linalg.det(V @ np.transpose(U, (0, 2, 1))))
    D = np.tile(np.eye(3), (len(X), 1, 1))
    D[:, 2, 2] = d
    R = V @ D @ np.transpose(U, (0, 2, 1))
    s = np.einsum("ti,tii->t", S, D) / (mu ** 2).sum()
    return R, s, t


def to_head_frame(P: np.ndarray, R: np.ndarray, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Inverse transform: p' = R^T (p - t) / s  (row-vector form: (p - t) @ R / s)."""
    return np.einsum("tnj,tjk->tnk", P - t[:, None, :], R) / s[:, None, None]


def head_pose_features(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    eul = Rotation.from_matrix(R).as_euler("yxz")   # yaw (y), pitch (x), roll (z)
    return np.concatenate([eul, t], axis=1).astype(np.float32)


def compute_mean_face(files: list[Path], max_frames: int = 50000, seed: int = 0) -> np.ndarray:
    """Generalised Procrustes mean of TRAIN faces (2 refinement passes on a frame sample)."""
    rng = np.random.default_rng(seed)
    faces = []
    for f in files:
        n = normalise(dict(np.load(f)))
        ok = n["mask"][:, 2].astype(bool)
        if ok.any():
            sel = np.where(ok)[0]
            sel = sel[:: max(1, len(sel) // 10)]   # ~10 frames per video
            faces.append(n["face"][sel])
    if not faces:
        raise RuntimeError("No detected faces in the training files; check extraction.")
    F = np.concatenate(faces)
    if len(F) > max_frames:
        F = F[rng.choice(len(F), max_frames, replace=False)]
    F = centre_unit(F)
    mu = centre_unit(F.mean(0))
    for _ in range(2):
        R, s, t = procrustes(F, mu)
        aligned = to_head_frame(F, R, s, t)
        mu = centre_unit(aligned.mean(0))
    return mu.astype(np.float32)


# streams
def make_streams(raw: dict, mu: np.ndarray) -> dict:
    n = normalise(raw)
    T = len(n["mask"])
    face_ok = n["mask"][:, 2].astype(bool)
    M = np.concatenate([n["lh"], n["rh"], n["pose"][:, POSE_ARM]], axis=1)          # (T,48,3)
    U = np.zeros((T, len(UPPER_FACE), 3), np.float32)
    O = np.zeros((T, len(MOUTH), 3), np.float32)
    H = np.zeros((T, 6), np.float32)
    F = np.zeros((T, len(FACE_SEL), 3), np.float32)
    if face_ok.any():
        X = n["face"][face_ok]
        R, s, t = procrustes(X, mu)
        head = to_head_frame(X, R, s, t)
        U[face_ok] = head[:, UPPER_FACE] - mu[UPPER_FACE]
        O[face_ok] = head[:, MOUTH] - mu[MOUTH]
        H[face_ok] = head_pose_features(R, t)
        F[face_ok] = X[:, FACE_SEL]
    return {"M": M.astype(np.float32), "U": U, "O": O, "H": H, "F": F, "mask": n["mask"]}


STREAM_MASK_COL = {"U": 2, "O": 2, "H": 2, "F": 2}


def flat(x: np.ndarray) -> np.ndarray:
    return x.reshape(len(x), -1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    data = Path(args.data)
    raw_files = {s: sorted((data / "raw" / s).glob("*.npz")) for s in ("train", "dev", "test")}
    for s, fs in raw_files.items():
        print(f"{s}: {len(fs)} raw files")
    if not raw_files["train"]:
        raise SystemExit("No raw training files. Run nmslt.extract first.")

    # leakage check (test T-04)
    names = {s: {f.stem for f in fs} for s, fs in raw_files.items()}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        both = names[a] & names[b]
        if both:
            raise SystemExit(f"LEAKAGE: {len(both)} videos in both {a} and {b}, e.g. {sorted(both)[:3]}")
    print("leakage check passed: no video name appears in two splits")

    stats_dir = data / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    mu = compute_mean_face(raw_files["train"])                       # TRAIN only
    np.save(stats_dir / "mean_face.npy", mu)
    print("mean face computed from train only")

    sums: dict[str, list] = {}
    det = {s: np.zeros(4) for s in raw_files}
    nfr = {s: 0 for s in raw_files}
    for split, files in raw_files.items():
        out_dir = data / "cache" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(files):
            raw = dict(np.load(f))
            st = make_streams(raw, mu)
            det[split] += st["mask"].sum(0)
            nfr[split] += len(st["mask"])
            target = out_dir / f.name
            if args.overwrite or not target.exists():
                np.savez_compressed(target, **{k: (v.astype(np.float16) if k != "mask" else v)
                                               for k, v in st.items()})
            if split == "train":                                         # TRAIN-only statistics
                for k in ("M", "U", "O", "H", "F"):
                    x = flat(st[k]).astype(np.float64)
                    if k in STREAM_MASK_COL:
                        x = x[st["mask"][:, 2].astype(bool)]
                    if len(x):
                        acc = sums.setdefault(k, [0, 0.0, 0.0])
                        acc[0] += len(x)
                        acc[1] = acc[1] + x.sum(0)
                        acc[2] = acc[2] + (x ** 2).sum(0)
            if (i + 1) % 500 == 0:
                print(f"  {split}: {i+1}/{len(files)}", flush=True)

    stats = {}
    for k, (n, s1, s2) in sums.items():
        mean = s1 / n
        std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0)) + 1e-6
        stats[f"{k}_mean"], stats[f"{k}_std"] = mean.astype(np.float32), std.astype(np.float32)
    np.savez(stats_dir / "stream_stats.npz", **stats)

    print("\nDetection rate per split (fraction of kept frames):")
    print(f"{'split':6s} {'L-hand':>7s} {'R-hand':>7s} {'face':>7s} {'pose':>7s}")
    for s in raw_files:
        if nfr[s]:
            r = det[s] / nfr[s]
            print(f"{s:6s} {r[0]:7.3f} {r[1]:7.3f} {r[2]:7.3f} {r[3]:7.3f}")
    print(f"\ncached streams written to {data/'cache'}; stats in {stats_dir}")


if __name__ == "__main__":
    main()
