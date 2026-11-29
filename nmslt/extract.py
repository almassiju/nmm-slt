"""Stage 1: run the MediaPipe Holistic Landmarker on every PHOENIX-2014-T video.

Two input modes:
  --frames_root DIR  : the archive is already unpacked (fast, parallel with --workers)
  --archive FILE     : read frames straight from phoenix-2014-T.v3.tar.gz without unpacking
                       (single process; needs no extra disk space)

Output, one file per video:  data/raw/<split>/<video>.npz
  pose  (T,33,3)  face (T,478,3)  lh (T,21,3)  rh (T,21,3)  float32, pixel units of the
  ORIGINAL frame (x*W, y*H, z*W), zero where not detected
  mask  (T,4) uint8 [left_hand, right_hand, face, pose]
  frame_idx (T,) index of each kept frame in the original video
Sample frames for the quality gate are written to data/samples/<split>/.
Annotation CSVs found in the archive are copied to data/annotations/.

Examples
  python -m nmslt.extract --model models/holistic_landmarker.task --frames_root D:/PHOENIX-2014-T --workers 4
  python -m nmslt.extract --model models/holistic_landmarker.task --archive D:/phoenix-2014-T.v3.tar.gz --splits dev
"""
from __future__ import annotations

import argparse
import multiprocessing as mp_
import os
import re
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np

from .landmarks import N_FACE, N_HAND, N_POSE

SPLITS = ("train", "dev", "test")
_FRAME_RE = re.compile(r"/(train|dev|test)/([^/]+)/(?:.*/)?([^/]+\.png)$")


# landmarker
def make_landmarker(model_path: str, mode: str = "video"):
    """Create a MediaPipe Tasks HolisticLandmarker (the legacy mp.solutions API is gone)."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
    opts = vision.HolisticLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=running,
        min_face_detection_confidence=0.3,
        min_face_landmarks_confidence=0.3,
        min_pose_detection_confidence=0.3,
        min_pose_landmarks_confidence=0.3,
        min_hand_landmarks_confidence=0.3,
    )
    return vision.HolisticLandmarker.create_from_options(opts)


def _to_array(lms, n: int, w: int, h: int) -> tuple[np.ndarray, int]:
    """Landmark list -> (n,3) array in pixel units; second value = 1 if detected."""
    if lms and isinstance(lms[0], (list, tuple)):  # some versions nest one level
        lms = lms[0]
    if not lms or len(lms) < n:
        return np.zeros((n, 3), np.float32), 0
    arr = np.array([[p.x * w, p.y * h, p.z * w] for p in lms[:n]], dtype=np.float32)
    return arr, 1


def process_frames(frames_bgr: list[np.ndarray], model_path: str, stride: int = 2,
                   upsample: float = 1.0, mode: str = "video", fps: float = 25.0) -> dict:
    """Run the landmarker on one video's frames (already decoded, BGR)."""
    import mediapipe as mp

    keep = list(range(0, len(frames_bgr), stride))
    T = len(keep)
    out = {
        "pose": np.zeros((T, N_POSE, 3), np.float32),
        "face": np.zeros((T, N_FACE, 3), np.float32),
        "lh": np.zeros((T, N_HAND, 3), np.float32),
        "rh": np.zeros((T, N_HAND, 3), np.float32),
        "mask": np.zeros((T, 4), np.uint8),
        "frame_idx": np.array(keep, np.int32),
    }
    if T == 0:
        return out
    h0, w0 = frames_bgr[0].shape[:2]
    with make_landmarker(model_path, mode) as lm:
        for t, i in enumerate(keep):
            img = frames_bgr[i]
            if upsample and upsample != 1.0:
                img = cv2.resize(img, None, fx=upsample, fy=upsample, interpolation=cv2.INTER_CUBIC)
            rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            mimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            if mode == "video":
                r = lm.detect_for_video(mimg, int(round(i * 1000.0 / fps)))  # strictly increasing
            else:
                r = lm.detect(mimg)
            # coordinates in ORIGINAL pixel units (normalised coords * original size)
            out["lh"][t], out["mask"][t, 0] = _to_array(r.left_hand_landmarks, N_HAND, w0, h0)
            out["rh"][t], out["mask"][t, 1] = _to_array(r.right_hand_landmarks, N_HAND, w0, h0)
            out["face"][t], out["mask"][t, 2] = _to_array(r.face_landmarks, N_FACE, w0, h0)
            out["pose"][t], out["mask"][t, 3] = _to_array(r.pose_landmarks, N_POSE, w0, h0)
    out["img_wh"] = np.array([w0, h0], np.int32)
    return out


def save_video(out: dict, out_dir: Path, split: str, name: str, frames_bgr, sample_every: int,
               video_index: int) -> None:
    d = out_dir / "raw" / split
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{name}.npz", **out)
    # keep one frame of every `sample_every`-th video for the visual quality check
    if sample_every > 0 and video_index % sample_every == 0 and len(out["frame_idx"]):
        t = len(out["frame_idx"]) // 2
        fi = int(out["frame_idx"][t])
        sd = out_dir / "samples" / split
        sd.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sd / f"{name}__t{t}.jpg"), frames_bgr[fi])


# folder mode
def find_split_dirs(frames_root: Path, max_depth: int = 5) -> dict[str, Path]:
    """Locate the train/dev/test frame folders (inside .../fullFrame-210x260px/) quickly,
    without walking into the ~1 million frame files."""
    frames_root = Path(frames_root)
    if all((frames_root / s).is_dir() for s in SPLITS):
        return {s: frames_root / s for s in SPLITS}
    base_depth = len(frames_root.parts)
    for dirpath, dirnames, _ in os.walk(frames_root):
        p = Path(dirpath)
        if "fullFrame" in p.name and any((p / s).is_dir() for s in SPLITS):
            return {s: p / s for s in SPLITS if (p / s).is_dir()}
        # never descend into split folders or too deep
        dirnames[:] = [d for d in dirnames if d not in SPLITS] if len(p.parts) - base_depth < max_depth else []
    raise FileNotFoundError(f"No .../fullFrame-210x260px/{{train,dev,test}} folders found under {frames_root}")


def list_videos(split_dir: Path) -> list[tuple[str, list[Path]]]:
    vids = []
    for vd in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        frames = sorted(vd.rglob("*.png"), key=_frame_key)
        if frames:
            vids.append((vd.name, frames))
    return vids


def _frame_key(p) -> tuple:
    s = str(p)
    nums = re.findall(r"\d+", Path(s).name)
    return (int(nums[-1]) if nums else 0, s)


def _worker(job):
    split, name, frame_paths, idx, args = job
    out_dir = Path(args["out"])
    target = out_dir / "raw" / split / f"{name}.npz"
    if target.exists() and not args["overwrite"]:
        return name, "skip", 0
    frames = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in frame_paths]
    frames = [f for f in frames if f is not None]
    t0 = time.time()
    out = process_frames(frames, args["model"], args["stride"], args["upsample"], args["mode"])
    save_video(out, out_dir, split, name, frames, args["sample_every"], idx)
    return name, "ok", (len(out["frame_idx"]), time.time() - t0)


def run_folder_mode(args) -> None:
    split_dirs = find_split_dirs(Path(args.frames_root))
    jobs = []
    for split in args.splits:
        if split not in split_dirs:
            print(f"[warn] split {split} not found", file=sys.stderr)
            continue
        vids = list_videos(split_dirs[split])
        if args.max_videos:
            vids = vids[: args.max_videos]
        print(f"{split}: {len(vids)} videos in {split_dirs[split]}")
        for i, (name, frames) in enumerate(vids):
            jobs.append((split, name, frames, i, vars(args)))
    _run_jobs(jobs, args.workers)


def _run_jobs(jobs, workers: int) -> None:
    t0, n_frames, done = time.time(), 0, 0
    if workers > 1:
        ctx = mp_.get_context("spawn")
        with ctx.Pool(workers) as pool:
            for name, status, info in pool.imap_unordered(_worker, jobs, chunksize=1):
                done, n_frames = _report(done, n_frames, len(jobs), status, info, t0)
    else:
        for job in jobs:
            name, status, info = _worker(job)
            done, n_frames = _report(done, n_frames, len(jobs), status, info, t0)
    el = time.time() - t0
    print(f"finished {done} videos, {n_frames} frames in {el/60:.1f} min "
          f"({n_frames/max(el,1e-6):.1f} frames/s overall)")


def _report(done, n_frames, total, status, info, t0):
    done += 1
    if status == "ok":
        n_frames += info[0]
    if done % 25 == 0 or done == total:
        el = time.time() - t0
        print(f"  {done}/{total} videos, {n_frames/max(el,1e-6):.1f} frames/s, "
              f"ETA {(total-done)*el/max(done,1)/60:.1f} min", flush=True)
    return done, n_frames


# archive mode
def run_archive_mode(args) -> None:
    """Stream the .tar.gz once; process each video as soon as all its frames are read."""
    out_dir = Path(args.out)
    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    cur_key, cur_frames, counts = None, [], {s: 0 for s in SPLITS}
    t0, n_frames, done_names = time.time(), 0, set()

    def flush():
        nonlocal n_frames
        if cur_key is None or not cur_frames:
            return
        split, name = cur_key
        if split not in args.splits or (args.max_videos and counts[split] >= args.max_videos):
            return
        if (split, name) in done_names:
            print(f"[warn] {split}/{name} appears twice in the archive; second part ignored")
            return
        done_names.add((split, name))
        target = out_dir / "raw" / split / f"{name}.npz"
        idx = counts[split]
        counts[split] += 1
        if target.exists() and not args.overwrite:
            return
        cur_frames.sort(key=lambda x: _frame_key(x[0]))
        frames = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for _, b in cur_frames]
        out = process_frames(frames, args.model, args.stride, args.upsample, args.mode)
        save_video(out, out_dir, split, name, frames, args.sample_every, idx)
        n_frames += len(out["frame_idx"])
        if sum(counts.values()) % 25 == 0:
            el = time.time() - t0
            print(f"  {counts} videos, {n_frames/max(el,1e-6):.1f} frames/s", flush=True)

    with tarfile.open(args.archive, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            if m.name.endswith(".corpus.csv"):
                data = tar.extractfile(m).read()
                (ann_dir / Path(m.name).name).write_bytes(data)
                print(f"saved annotation {Path(m.name).name}")
                continue
            mt = _FRAME_RE.search("/" + m.name)
            if not mt or "fullFrame" not in m.name:
                continue
            key = (mt.group(1), mt.group(2))
            if key != cur_key:
                flush()
                cur_key, cur_frames = key, []
            if key[0] in args.splits:
                cur_frames.append((m.name, tar.extractfile(m).read()))
        flush()
    print(f"done: {counts} videos, {n_frames} frames in {(time.time()-t0)/60:.1f} min")


# main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames_root", help="folder of the unpacked PHOENIX-2014-T release")
    src.add_argument("--archive", help="phoenix-2014-T.v3.tar.gz, read without unpacking")
    ap.add_argument("--model", default="models/holistic_landmarker.task")
    ap.add_argument("--out", default="data")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    ap.add_argument("--stride", type=int, default=2, help="keep every k-th frame (2 = 12.5 fps)")
    ap.add_argument("--upsample", type=float, default=1.0, help="2 = enlarge frames 2x before detection")
    ap.add_argument("--mode", choices=["video", "image"], default="video")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--max_videos", type=int, default=0, help="per split; 0 = all (use 3 for a smoke test)")
    ap.add_argument("--sample_every", type=int, default=5, help="save 1 frame of every k-th video for gate.py")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    if not Path(args.model).exists():
        sys.exit(f"Model file not found: {args.model}\nDownload holistic_landmarker.task first "
                 "(see README, step 3).")
    if args.frames_root:
        run_folder_mode(args)
    else:
        run_archive_mode(args)


if __name__ == "__main__":
    main()
