"""Stage 8: translate held-out videos and plot the cue gates.

Translates one (or a few) test videos with a trained run, prints the output next to the
reference (and next to the manual-only baseline if --compare is given), and saves a figure:
  top    : the signer's landmarks at 5 moments (drawn from the extracted points)
  bottom : the gate value of each non-manual cue over time (how much the model used it)

  python -m nmslt.demo --run runs/c5_all_gated_seed1 --compare runs/c0_manual_seed1 --random 3
  python -m nmslt.demo --run runs/c5_all_gated_seed1 --video <video_name> --show
"""
from __future__ import annotations

import argparse
import random
from functools import partial
from pathlib import Path

import numpy as np

from .data import SignDataset, collate
from .evaluate import load_model
from .landmarks import MOUTH, UPPER_FACE
from .theme import HEX
from .text import detokenize
from .train import to_device
from .utils import get_device

ARM_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def translate(model, vocab, cfg, batch, device, beam):
    batch = to_device(batch, device)
    seqs, gates, pad = model.beam_search(batch["streams"], batch["lengths"], vocab.bos, vocab.eos, beam,
                                         cfg["max_out_len"])
    return detokenize(vocab.decode(seqs[0])), {c: g[0, :, 0].cpu().numpy() for c, g in gates.items()}, pad[0].cpu().numpy()


def draw_skeleton(ax, raw, t):
    ax.set_facecolor(HEX["panel"])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    m = raw["mask"][t]
    if m[3]:
        p = raw["pose"][t]
        for a, b in ARM_EDGES:
            ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=HEX["arm"], lw=1.8)
    for k, col, c in (("lh", 0, HEX["M"]), ("rh", 1, HEX["M"])):
        if m[col]:
            h = raw[k][t]
            for a, b in HAND_EDGES:
                ax.plot([h[a, 0], h[b, 0]], [h[a, 1], h[b, 1]], color=c, lw=1.4)
    if m[2]:
        f = raw["face"][t]
        ax.scatter(f[:, 0], f[:, 1], s=0.3, c=HEX["face_dots"])
        ax.scatter(f[UPPER_FACE, 0], f[UPPER_FACE, 1], s=2, c=HEX["U"])
        ax.scatter(f[MOUTH, 0], f[MOUTH, 1], s=2, c=HEX["O"])
    w, h = raw.get("img_wh", np.array([210, 260]))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--compare", default=None, help="optional baseline run, e.g. runs/c0_manual_seed1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--video", default=None)
    ap.add_argument("--random", type=int, default=1, help="number of random videos if --video not given")
    ap.add_argument("--data", default="data")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--out", default="results/demo")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_english", dest="english", action="store_false",
                    help="do not add the automatic English translation")
    args = ap.parse_args(argv)
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .theme import apply_matplotlib
    apply_matplotlib(dark=True)  # demo figures are for slides; use dark=False for a paper version
    device = get_device("auto")
    model, cfg, vocab = load_model(Path(args.run), args.data, device)
    base = load_model(Path(args.compare), args.data, device) if args.compare else None
    ds = SignDataset(args.data, args.split, cfg["streams"], vocab, cfg["max_frames"])
    names = [n for n, _ in ds.items]
    if args.video:
        picks = [names.index(args.video)]
    else:
        picks = random.Random(args.seed).sample(range(len(ds)), min(args.random, len(ds)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    col = partial(collate, pad_id=vocab.pad)
    tr = None
    if args.english:
        from .english import get_translator
        tr = get_translator()

    for i in picks:
        item = ds[i]
        hyp, gates, pad = translate(model, vocab, cfg, col([item]), device, args.beam)
        print("=" * 80)
        print(f"video     : {item['name']}")
        print(f"reference : {item['ref']}")
        print(f"{Path(args.run).name:10s}: {hyp}")
        bhyp = None
        if base:
            bmodel, bcfg, bvocab = base
            bds = SignDataset(args.data, args.split, bcfg["streams"], bvocab, bcfg["max_frames"])
            bhyp, _, _ = translate(bmodel, bvocab, bcfg, col([bds[i]]), device, args.beam)
            print(f"{Path(args.compare).name:10s}: {bhyp}")
        en = {}
        if tr is not None:
            en = {"ref": tr.one(item["ref"]), "hyp": tr.one(hyp), "bhyp": tr.one(bhyp) if bhyp else None}
            print(f"EN reference : {en['ref']}\nEN {Path(args.run).name}: {en['hyp']}" +
                  (f"\nEN {Path(args.compare).name}: {en['bhyp']}" if en["bhyp"] else ""))
        if gates:
            print("mean gate : " + ", ".join(f"{c}={g[~pad].mean():.2f}" for c, g in gates.items()))

        raw_path = Path(args.data) / "raw" / args.split / f"{item['name']}.npz"
        fig = plt.figure(figsize=(11, 4.8))
        if raw_path.exists():
            raw = dict(np.load(raw_path))
            T = len(raw["mask"])
            for j, t in enumerate(np.linspace(0, T - 1, 5).round().astype(int)):
                draw_skeleton(fig.add_subplot(2, 5, j + 1), raw, t)
        axg = fig.add_subplot(2, 1, 2)
        if gates:
            for c, g in gates.items():
                axg.plot(g[~pad], color=HEX.get(c), label={"U": "upper face", "O": "mouth", "H": "head pose", "F": "face (no head removal)"}.get(c, c))
            axg.set_ylim(0, 1)
            axg.set_ylabel("gate value")
            axg.set_xlabel("time (encoder steps, 0.16 s each)")
            axg.legend(loc="upper right", fontsize=8)
        else:
            axg.text(0.5, 0.5, "no gates (non-gated configuration)", ha="center", transform=axg.transAxes)
            axg.set_axis_off()
        rows = [("REFERENCE", item["ref"], "ref"), (Path(args.run).name, hyp, "hyp")]
        if bhyp is not None:
            rows.append((Path(args.compare).name, bhyp, "bhyp"))
        lines = []
        for label, german, key in rows:
            lines.append(f"{label}: {german}")
            if en.get(key):
                lines.append(f"      EN (automatic): {en[key]}")
        fig.suptitle("\n".join(lines), fontsize=9, ha="left", x=0.02)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.035 * len(lines)))
        p = out / f"{item['name']}.png"
        fig.savefig(p, dpi=150)
        print(f"figure    : {p}")
        if args.show:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
