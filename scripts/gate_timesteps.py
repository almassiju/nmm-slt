"""Per-timestep gate values of the gated runs (analysis only; no training, no decoding).

eval_<split>/gates.json stores one MEAN gate per video. For timestep statistics (median, 95th
percentile, share of timesteps above a threshold) this script re-runs only the ENCODER of each
gated run's best.pt in eval mode and saves every gate value at every valid (non-padded) encoder
timestep. Translations and scores are not touched.

  python scripts/gate_timesteps.py                       # all gated runs, dev and test
  python scripts/gate_timesteps.py --runs runs/c5_all_gated_seed1 --splits test

Writes results/gate_timesteps/<run>_<split>.npz with, per cue c:
  c            float32 array, all gate values (valid timesteps, all videos concatenated)
  c_video_idx  int32 array, index into `names` for every value
  names        video names in dataset order
A sanity check compares each video's mean with eval_<split>/gates.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nmslt.data import SignDataset, collate  # noqa: E402
from nmslt.evaluate import load_model  # noqa: E402
from nmslt.train import to_device  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None, help="run folders (default: every gated run with DONE)")
    ap.add_argument("--splits", nargs="*", default=["dev", "test"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/gate_timesteps")
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args(argv)

    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = torch.device("cpu")
    runs = [Path(r) for r in args.runs] if args.runs else sorted(
        p for p in (ROOT / "runs").iterdir()
        if (p / "DONE").exists() and (p / "eval_test" / "gates.json").exists())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for run in runs:
        model, cfg, vocab = load_model(run, args.data, device)
        for split in args.splits:
            dst = out / f"{run.name}_{split}.npz"
            if dst.exists():
                print(f"skip {dst} (exists)")
                continue
            ds = SignDataset(args.data, split, cfg["streams"], vocab, cfg["max_frames"])
            dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=partial(collate, pad_id=vocab.pad), num_workers=0)
            names, vals, vidx = [], {}, {}
            with torch.no_grad():
                for batch in dl:
                    batch = to_device(batch, device)
                    _, pad, gates = model.encode(batch["streams"], batch["lengths"])
                    valid = ~pad
                    for b, n in enumerate(batch["names"]):
                        i = len(names) + b
                        for c, g in gates.items():
                            v = g[b, :, 0][valid[b]].float().numpy()
                            vals.setdefault(c, []).append(v)
                            vidx.setdefault(c, []).append(np.full(len(v), i, dtype=np.int32))
                    names += batch["names"]
            arrays = {"names": np.array(names)}
            for c in vals:
                arrays[c] = np.concatenate(vals[c]).astype(np.float32)
                arrays[f"{c}_video_idx"] = np.concatenate(vidx[c])
            np.savez_compressed(dst, **arrays)

            ref = json.loads((run / f"eval_{split}" / "gates.json").read_text(encoding="utf-8"))
            worst = 0.0
            for c in vals:
                per_video = np.bincount(arrays[f"{c}_video_idx"], weights=arrays[c], minlength=len(names)) / \
                    np.maximum(np.bincount(arrays[f"{c}_video_idx"], minlength=len(names)), 1)
                worst = max(worst, max(abs(per_video[i] - ref[n][c]) for i, n in enumerate(names)))
            print(f"{run.name} [{split}] {len(names)} videos, "
                  f"{len(arrays[next(iter(vals))])} timesteps; max |video mean - gates.json| = {worst:.2e}",
                  flush=True)


if __name__ == "__main__":
    main()
