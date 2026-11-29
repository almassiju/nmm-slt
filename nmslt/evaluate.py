"""Stage 6: translate a split with the best checkpoint (beam search) and score it.

  python -m nmslt.evaluate --run runs/c5_all_gated_seed1 --split dev
  python -m nmslt.evaluate --run runs/c5_all_gated_seed1 --split test     # ONCE, at the end

Writes runs/<run>/eval_<split>/:
  hyp.txt, ref.txt, names.txt   one sentence per line, same order
  scores.json                   BLEU-4, chrF, sacreBLEU signatures, subset scores (test), gate means
  gates.json                    per-video mean gate value per cue (gated runs only)
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import SignDataset, collate, stream_dim
from .metrics import corpus_scores
from .model import SLTModel
from .text import Vocab, detokenize
from .train import to_device
from .utils import get_device, write_json


def load_model(run_dir: Path, data_dir: str, device):
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    vocab = Vocab.load(Path(data_dir) / "text" / "vocab.json")
    model = SLTModel(cfg, {s: stream_dim(s) for s in cfg["streams"]}, len(vocab), vocab.pad).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, vocab


def read_subset(path: Path) -> set[str]:
    return {l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()} if path.exists() else set()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--beam", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    run_dir = Path(args.run)
    device = get_device(args.device)
    model, cfg, vocab = load_model(run_dir, args.data, device)
    beam = args.beam or cfg.get("beam_size", 4)
    ds = SignDataset(args.data, args.split, cfg["streams"], vocab, cfg["max_frames"])
    dl = DataLoader(ds, batch_size=cfg["eval_batch_size"], shuffle=False,
                    collate_fn=partial(collate, pad_id=vocab.pad), num_workers=cfg["num_workers"])
    hyps, refs, names, per_video_gates = [], [], [], {}
    for batch in dl:
        batch = to_device(batch, device)
        if beam > 1:
            seqs, gates, pad = model.beam_search(batch["streams"], batch["lengths"], vocab.bos, vocab.eos,
                                                 beam, cfg["max_out_len"])
        else:
            ys, gates, pad = model.greedy(batch["streams"], batch["lengths"], vocab.bos, vocab.eos,
                                          cfg["max_out_len"])
            seqs = ys.tolist()
        hyps += [detokenize(vocab.decode(s)) for s in seqs]
        refs += batch["refs"]
        names += batch["names"]
        valid = (~pad).float()
        for c, g in gates.items():
            m = (g.squeeze(-1) * valid).sum(1) / valid.sum(1)
            for n, v in zip(batch["names"], m.tolist()):
                per_video_gates.setdefault(n, {})[c] = v

    out = run_dir / f"eval_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    for fname, lines in (("hyp.txt", hyps), ("ref.txt", refs), ("names.txt", names)):
        (out / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = {"run": run_dir.name, "split": args.split, "beam": beam, **corpus_scores(hyps, refs)}
    if per_video_gates:
        cues = sorted({c for v in per_video_gates.values() for c in v})
        res["gate_mean"] = {c: sum(v[c] for v in per_video_gates.values()) / len(per_video_gates) for c in cues}
        write_json(per_video_gates, out / "gates.json")
    if args.split == "test":
        for sub in ("negation", "numeral"):
            keep = read_subset(Path(args.data) / "subsets" / f"{sub}.txt")
            idx = [i for i, n in enumerate(names) if n in keep]
            if idx:
                sc = corpus_scores([hyps[i] for i in idx], [refs[i] for i in idx])
                res[f"subset_{sub}"] = {"n": len(idx), "bleu": sc["bleu"], "chrf": sc["chrf"]}
                if per_video_gates:
                    res[f"subset_{sub}"]["gate_mean"] = {
                        c: sum(per_video_gates[names[i]][c] for i in idx) / len(idx) for c in res["gate_mean"]}
    write_json(res, out / "scores.json")
    print(f"{run_dir.name} [{args.split}] BLEU-4 {res['bleu']:.2f}  chrF {res['chrf']:.2f}  (n={res['n']}, beam={beam})")
    print(f"  {res['bleu_sig']}\n  {res['chrf_sig']}")
    for k in ("subset_negation", "subset_numeral"):
        if k in res:
            print(f"  {k}: n={res[k]['n']} BLEU-4 {res[k]['bleu']:.2f} chrF {res[k]['chrf']:.2f}")
    if "gate_mean" in res:
        print("  mean gates: " + ", ".join(f"{c}={v:.3f}" for c, v in res["gate_mean"].items()))


if __name__ == "__main__":
    from .report import tracked
    tracked(main, "evaluation")
