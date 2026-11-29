"""Dataset and batching for the cached landmark streams."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .text import Vocab, tokenize

# which detection-mask column switches each stream (or each part of M) on/off
FACE_STREAMS = {"U", "O", "H", "F"}


def stream_dim(name: str) -> int:
    """Input feature size per frame: positions + velocities."""
    return {"M": 48 * 3, "U": 60 * 3, "O": 40 * 3, "H": 6, "F": 100 * 3}[name] * 2


def load_stream_stats(data_dir, streams):
    st = np.load(Path(data_dir) / "stats" / "stream_stats.npz")
    return ({k: st[f"{k}_mean"].astype(np.float32) for k in streams},
            {k: st[f"{k}_std"].astype(np.float32) for k in streams})


def make_features(raw: dict, streams: list[str], mean: dict, std: dict) -> dict[str, np.ndarray]:
    """Standardise each cached stream (TRAIN statistics) and append frame-to-frame velocities.
    Undetected parts are set to 0 after standardisation."""
    mask = raw["mask"].astype(bool)
    T = len(mask)
    out = {}
    for k in streams:
        x = raw[k].reshape(T, -1).astype(np.float32)
        x = (x - mean[k]) / std[k]
        if k in FACE_STREAMS:
            valid = mask[:, 2]
            x[~valid] = 0.0
            vel_ok = valid & np.roll(valid, 1)
        else:  # M: left hand 0:63, right hand 63:126, arms 126:144
            x[~mask[:, 0], 0:63] = 0.0
            x[~mask[:, 1], 63:126] = 0.0
            x[~mask[:, 3], 126:144] = 0.0
            vel_ok = np.ones(T, bool)
        vel = np.zeros_like(x)
        vel[1:] = x[1:] - x[:-1]
        vel[~vel_ok] = 0.0
        vel[0] = 0.0
        out[k] = np.concatenate([x, vel], axis=1)
    return out


def read_tsv(path: Path) -> list[tuple[str, str]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                name, sent = line.split("\t", 1)
                rows.append((name, sent))
    return rows


class SignDataset(Dataset):
    def __init__(self, data_dir: str | Path, split: str, streams: list[str], vocab: Vocab,
                 max_frames: int = 400, max_items: int = 0, preload: bool = False):
        self.dir = Path(data_dir)
        self.split, self.streams, self.vocab, self.max_frames = split, list(streams), vocab, max_frames
        self.mean, self.std = load_stream_stats(self.dir, self.streams)
        rows = read_tsv(self.dir / "text" / f"{split}.tsv")
        cache = self.dir / "cache" / split
        self.items = [(n, s) for n, s in rows if (cache / f"{n}.npz").exists()]
        missing = len(rows) - len(self.items)
        if missing:
            print(f"[{split}] {missing} sentences have no cached landmarks and are skipped")
        if max_items:
            self.items = self.items[:max_items]
        self._cache = {}
        if preload:
            for i in range(len(self.items)):
                self._cache[i] = self._load(i)

    def __len__(self) -> int:
        return len(self.items)

    def _load(self, i: int) -> dict:
        name, _ = self.items[i]
        z = np.load(self.dir / "cache" / self.split / f"{name}.npz")
        return {k: z[k] for k in self.streams + ["mask"]}

    def features(self, raw: dict) -> dict[str, np.ndarray]:
        return make_features(raw, self.streams, self.mean, self.std)

    def __getitem__(self, i: int) -> dict:
        raw = self._cache.get(i) or self._load(i)
        feats = self.features(raw)
        T = len(raw["mask"])
        if T > self.max_frames:  # uniform temporal subsampling of very long videos
            idx = np.linspace(0, T - 1, self.max_frames).round().astype(int)
            feats = {k: v[idx] for k, v in feats.items()}
            T = self.max_frames
        name, sent = self.items[i]
        return {
            "name": name,
            "ref": sent,
            "len": T,
            "streams": {k: torch.from_numpy(v) for k, v in feats.items()},
            "tgt": torch.tensor(self.vocab.encode(tokenize(sent)), dtype=torch.long),
        }


def collate(batch: list[dict], pad_id: int) -> dict:
    B = len(batch)
    T = max(b["len"] for b in batch)
    L = max(len(b["tgt"]) for b in batch)
    streams = {}
    for k in batch[0]["streams"]:
        D = batch[0]["streams"][k].shape[1]
        x = torch.zeros(B, T, D)
        for i, b in enumerate(batch):
            x[i, : b["len"]] = b["streams"][k]
        streams[k] = x
    tgt = torch.full((B, L), pad_id, dtype=torch.long)
    for i, b in enumerate(batch):
        tgt[i, : len(b["tgt"])] = b["tgt"]
    return {
        "streams": streams,
        "lengths": torch.tensor([b["len"] for b in batch], dtype=torch.long),
        "tgt": tgt,
        "names": [b["name"] for b in batch],
        "refs": [b["ref"] for b in batch],
    }
