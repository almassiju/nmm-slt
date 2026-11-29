"""Stage 5: train one configuration with one seed.

  python -m nmslt.train --config configs/c0.yaml --seed 1
  python -m nmslt.train --config configs/c5.yaml --seed 1 --resume      # continue after a disconnect

Each run writes runs/<name>_seed<seed>/:
  config.yaml   the full merged config        meta.json  versions, device, parameter count
  log.csv       one row per epoch             last.pt    checkpoint every epoch (for --resume)
  best.pt       best dev BLEU-4 so far        dev_hyp.txt latest dev translations
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .data import SignDataset, collate, stream_dim
from .metrics import corpus_scores
from .model import SLTModel, count_parameters
from .text import Vocab, detokenize
from .utils import Timer, get_device, git_commit, load_config, read_json, set_seed, write_json


def build_loaders(cfg: dict, vocab: Vocab, data_dir: str):
    mk = partial(collate, pad_id=vocab.pad)
    tr = SignDataset(data_dir, "train", cfg["streams"], vocab, cfg["max_frames"], cfg.get("max_items", 0))
    dv = SignDataset(data_dir, "dev", cfg["streams"], vocab, cfg["max_frames"], cfg.get("max_items", 0))
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    tl = DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True, collate_fn=mk,
                    num_workers=cfg["num_workers"], generator=g, drop_last=False,
                    persistent_workers=cfg["num_workers"] > 0)
    dl = DataLoader(dv, batch_size=cfg["eval_batch_size"], shuffle=False, collate_fn=mk,
                    num_workers=cfg["num_workers"])
    return tl, dl


def to_device(batch: dict, device) -> dict:
    batch = dict(batch)
    batch["streams"] = {k: v.to(device, non_blocking=True) for k, v in batch["streams"].items()}
    batch["lengths"] = batch["lengths"].to(device)
    batch["tgt"] = batch["tgt"].to(device)
    return batch


def split_batch(batch: dict, parts: int) -> list[dict]:
    """Split a batch into `parts` smaller batches (same videos, same order). Used for gradient
    accumulation when RAM is short. The parts keep the padded length of the whole batch: the model's
    output depends slightly on the amount of padding, so trimming would change the update."""
    B = batch["lengths"].size(0)
    return [{"streams": {k: v[idx] for k, v in batch["streams"].items()},
             "lengths": batch["lengths"][idx], "tgt": batch["tgt"][idx]}
            for idx in torch.arange(B).chunk(parts)]


def lr_lambda(step: int, warmup: int) -> float:
    step = max(step, 1)
    return min(step / warmup, math.sqrt(warmup / step))   # linear warm-up, inverse-sqrt decay


@torch.no_grad()
def evaluate_greedy(model, loader, vocab, device, max_len) -> tuple[dict, list[str], list[str], dict]:
    model.eval()
    hyps, refs, gate_sum = [], [], {}
    n_frames = 0
    for batch in loader:
        batch = to_device(batch, device)
        ys, gates, pad = model.greedy(batch["streams"], batch["lengths"], vocab.bos, vocab.eos, max_len)
        hyps += [detokenize(vocab.decode(y)) for y in ys.tolist()]
        refs += batch["refs"]
        valid = (~pad).float()
        n_frames += valid.sum().item()
        for c, g in gates.items():
            gate_sum[c] = gate_sum.get(c, 0.0) + (g.squeeze(-1) * valid).sum().item()
    scores = corpus_scores(hyps, refs)
    gate_mean = {c: v / max(n_frames, 1) for c, v in gate_sum.items()}
    return scores, hyps, refs, gate_mean


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default="data")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lr", type=float, default=None, help="override learning rate (for tuning C0 on dev)")
    ap.add_argument("--max_epochs", type=int, default=None)
    ap.add_argument("--tag", default="", help="extra suffix for the run folder, e.g. lr1e-4")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cfg["seed"] = args.seed
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.max_epochs is not None:
        cfg["max_epochs"] = args.max_epochs
    run_name = f"{cfg['name']}_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    run_dir = Path(args.runs) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "last.pt").exists() and not args.resume:
        sys.exit(f"{run_dir} already has a checkpoint. Use --resume to continue, or delete the folder.")

    set_seed(args.seed)
    device = get_device(args.device)
    vocab = Vocab.load(Path(args.data) / "text" / "vocab.json")
    tl, dl = build_loaders(cfg, vocab, args.data)
    dims = {s: stream_dim(s) for s in cfg["streams"]}
    model = SLTModel(cfg, dims, len(vocab), vocab.pad).to(device)
    n_params = count_parameters(model)
    print(f"run {run_name} | device {device} | {n_params/1e6:.2f} M parameters | "
          f"train {len(tl.dataset)} / dev {len(dl.dataset)} videos")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, partial(lr_lambda, warmup=cfg["warmup_steps"]))
    crit = nn.CrossEntropyLoss(ignore_index=vocab.pad, label_smoothing=cfg["label_smoothing"])
    # accum_steps > 1: each batch is processed in that many parts and the gradients are added up.
    # The summed loss is divided by the token count of the WHOLE batch, so every update equals the
    # full-batch update (up to rounding and dropout randomness) while needing less memory.
    accum = int(cfg.get("accum_steps", 1))
    crit_sum = nn.CrossEntropyLoss(ignore_index=vocab.pad, label_smoothing=cfg["label_smoothing"],
                                   reduction="sum")
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best, bad_epochs = 1, -1.0, 0
    if args.resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad_epochs = ck["epoch"] + 1, ck["best"], ck["bad_epochs"]
        torch.set_rng_state(ck["rng_cpu"])
        np.random.set_state(ck["rng_np"])
        if torch.cuda.is_available() and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        print(f"resumed from epoch {ck['epoch']} (best dev BLEU {best:.2f})")
        if accum != int(ck["cfg"].get("accum_steps", 1)) and (run_dir / "meta.json").exists():
            meta = read_json(run_dir / "meta.json")
            meta.setdefault("accum_steps_changes", []).append(
                {"from_epoch": start_epoch, "accum_steps": accum,
                 "reason": "split each batch to fit in RAM; same update, less memory"})
            write_json(meta, run_dir / "meta.json")
            print(f"accum_steps {accum} from epoch {start_epoch} (recorded in meta.json)")
    else:
        with open(run_dir / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        from .report import code_version, make_run_id
        write_json({"run_id": make_run_id(run_name, time.time()), "code_version": code_version(),
                    "git_commit": git_commit(), "torch": torch.__version__, "device": str(device),
                    "parameters": n_params, "train_videos": len(tl.dataset),
                    "dev_videos": len(dl.dataset)}, run_dir / "meta.json")

    log_path = run_dir / "log.csv"
    gate_cols = [f"gate_{c}" for c in cfg["streams"] if c != "M" and cfg["fusion"] == "gated"]
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "dev_bleu4", "dev_chrf", "lr", "minutes"] + gate_cols)

    for epoch in range(start_epoch, cfg["max_epochs"] + 1):
        timer = Timer()
        model.train()
        tot, n_tok = 0.0, 0
        for step, batch in enumerate(tl):
            batch = to_device(batch, device)
            if accum == 1:
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits, _, _ = model(batch)
                    gold = batch["tgt"][:, 1:]
                    loss = crit(logits.reshape(-1, logits.size(-1)).float(), gold.reshape(-1))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
            else:
                gold = batch["tgt"][:, 1:]
                n_tok_batch = max(int((gold != vocab.pad).sum()), 1)
                opt.zero_grad(set_to_none=True)
                loss_val = 0.0
                for part in split_batch(batch, accum):
                    with torch.autocast(device_type=device.type, enabled=use_amp):
                        logits, _, _ = model(part)
                        g = part["tgt"][:, 1:]
                        part_loss = crit_sum(logits.reshape(-1, logits.size(-1)).float(),
                                             g.reshape(-1)) / n_tok_batch
                    scaler.scale(part_loss).backward()
                    loss_val += part_loss.item()
                    del logits, part_loss
                loss = torch.tensor(loss_val)
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            k = (gold != vocab.pad).sum().item()
            tot += loss.item() * k
            n_tok += k
        train_loss = tot / max(n_tok, 1)

        scores, hyps, _, gate_mean = evaluate_greedy(model, dl, vocab, device, cfg["max_out_len"])
        improved = scores["bleu"] > best
        if improved:
            best, bad_epochs = scores["bleu"], 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "dev": scores},
                       run_dir / "best.pt")
            (run_dir / "dev_hyp.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
        else:
            bad_epochs += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "bad_epochs": bad_epochs,
                    "cfg": cfg, "rng_cpu": torch.get_rng_state(), "rng_np": np.random.get_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                   run_dir / "last.pt")
        mins = timer.minutes()
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{scores['bleu']:.2f}", f"{scores['chrf']:.2f}",
                                    f"{sched.get_last_lr()[0]:.2e}", f"{mins:.2f}"] +
                                   [f"{gate_mean.get(c[5:], float('nan')):.3f}" for c in gate_cols])
        gstr = " ".join(f"{c}={v:.2f}" for c, v in gate_mean.items())
        print(f"epoch {epoch:3d} | loss {train_loss:.3f} | dev BLEU-4 {scores['bleu']:5.2f} "
              f"chrF {scores['chrf']:5.2f} {'*' if improved else ' '} | {mins:.1f} min {gstr}", flush=True)
        if bad_epochs >= cfg["patience"]:
            print(f"early stop: no dev improvement for {cfg['patience']} epochs")
            break
    print(f"best dev BLEU-4 {best:.2f}; checkpoint {run_dir/'best.pt'}")
    (run_dir / "DONE").write_text(f"{best:.4f}\n")


if __name__ == "__main__":
    from .report import tracked
    tracked(main, "training")
