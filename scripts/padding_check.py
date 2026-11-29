"""Diagnostic (dev only, writes nothing in the project): decode dev with batch size 1 and compare with
runs/<run>/eval_dev/hyp.txt, which evaluate.py produced with batch size 64 (eval_batch_size)."""
import sys
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os  # noqa: E402
os.chdir(ROOT)

from nmslt.data import SignDataset, collate  # noqa: E402
from nmslt.evaluate import load_model  # noqa: E402
from nmslt.metrics import corpus_scores  # noqa: E402
from nmslt.text import detokenize  # noqa: E402
from nmslt.train import to_device  # noqa: E402

for run in sys.argv[1:]:
    d = ROOT / "runs" / run
    model, cfg, vocab = load_model(d, "data", torch.device("cpu"))
    ds = SignDataset("data", "dev", cfg["streams"], vocab, cfg["max_frames"])
    dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=partial(collate, pad_id=vocab.pad))
    hyps, names, refs = [], [], []
    with torch.no_grad():
        for b in dl:
            b = to_device(b, torch.device("cpu"))
            seqs, _, _ = model.beam_search(b["streams"], b["lengths"], vocab.bos, vocab.eos,
                                           cfg.get("beam_size", 4), cfg["max_out_len"])
            hyps += [detokenize(vocab.decode(s)) for s in seqs]
            names += b["names"]
            refs += b["refs"]
    ref_names = (d / "eval_dev" / "names.txt").read_text(encoding="utf-8").splitlines()
    ref_hyps = dict(zip(ref_names, (d / "eval_dev" / "hyp.txt").read_text(encoding="utf-8").splitlines()))
    changed = sum(h != ref_hyps[n] for n, h in zip(names, hyps))
    s1 = corpus_scores(hyps, refs)
    s64 = corpus_scores([ref_hyps[n] for n in names], refs)
    print(f"{run}: dev sentences with a different output = {changed}/{len(names)} "
          f"({100 * changed / len(names):.1f}%); dev BLEU-4 batch64 {s64['bleu']:.2f} vs batch1 {s1['bleu']:.2f}; "
          f"chrF {s64['chrf']:.2f} vs {s1['chrf']:.2f}", flush=True)
