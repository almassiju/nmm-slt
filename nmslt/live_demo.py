"""Live demo window (dark theme): real test videos, translations, and cue gates moving in time.

TRANSLATION MODE (main demo): plays held-out PHOENIX test videos with the landmarks drawn on
the signer, the gate bars of the proposed gated model moving frame by frame (in our runs they
stay near zero), then the reference, the hands-only baseline and the --run model's translation
(matching words in green).

  python -m nmslt.live_demo --run runs/c5_all_gated_seed1 --compare runs/c0_manual_seed1 ^
         --frames_root D:/datasets/PHOENIX-2014-T-release-v3 --random 5
  python -m nmslt.live_demo --run ... --videos my_picks.txt           # your pre-chosen videos
  python -m nmslt.live_demo --run ... --random 3 --save results/demo/live_demo.mp4 --no_window

Without --frames_root the signer is drawn as a skeleton from the landmarks (still works).
Keys: SPACE pause/resume, N next video, R replay, S screenshot, Q or ESC quit.

WEBCAM MODE: live MediaPipe tracking of your face and hands with eyebrow, mouth and head-pose
meters (keep a neutral face for the first 2 seconds: calibration). With --run it can also
translate: press SPACE, sign one sentence, press SPACE again. The clip goes through exactly the
same pipeline as the test videos. EXPERIMENTAL: the model only knows German Sign Language
weather forecasts by 9 PHOENIX signers, so other signing will not translate correctly.

  python -m nmslt.live_demo --webcam                                         # tracking only
  python -m nmslt.live_demo --webcam --run runs/c5_all_gated_seed1           # + record & translate
"""
from __future__ import annotations

import argparse
import random
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .landmarks import LEFT_EYE, LEFT_EYEBROW, MOUTH, RIGHT_EYE, RIGHT_EYEBROW, UPPER_FACE
from .theme import CUE_LABEL, bgr, font_path, rgb

W, H = 1280, 720
ARM_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


# drawing helpers
class Fonts:
    def __init__(self):
        self.cache = {}

    def __call__(self, size: int, bold: bool = False):
        k = (size, bold)
        if k not in self.cache:
            try:
                self.cache[k] = ImageFont.truetype(font_path(bold), size)
            except OSError:
                self.cache[k] = ImageFont.load_default()
        return self.cache[k]


FONT = Fonts()


def text(d: ImageDraw.ImageDraw, xy, s: str, size=16, color="text", bold=False, anchor="la"):
    d.text(xy, s, font=FONT(size, bold), fill=rgb(color), anchor=anchor)


def wrap(s: str, size: int, width: int, bold=False) -> list[str]:
    f = FONT(size, bold)
    lines, cur = [], ""
    for w in s.split():
        t = (cur + " " + w).strip()
        if f.getlength(t) <= width:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def aligned_matches(words: list[str], ref: list[str]) -> list[bool]:
    """True for each output word that lines up with the reference (difflib word alignment)."""
    import difflib

    ok = [False] * len(words)
    for a, _, n in difflib.SequenceMatcher(a=words, b=ref, autojunk=False).get_matching_blocks():
        for i in range(a, a + n):
            ok[i] = True
    return ok


def words_line(d, x, y, words: list[str], ref: list[str], size=19, width=640) -> int:
    """Draw words: green where they align with the reference, red where they do not. Returns new y."""
    f = FONT(size)
    cx, cy = x, y
    ok = aligned_matches(words, ref)
    for w, good in zip(words or ["(empty)"], ok or [False]):
        wl = f.getlength(w + " ")
        if cx + wl > x + width:
            cx, cy = x, cy + size + 8
        col = "muted" if not words else ("good" if good else "bad")
        d.text((cx, cy), w, font=f, fill=rgb(col))
        if words and not good:  # underline wrong words: colour is not the only signal
            uy = cy + size + 2
            d.line([(cx, uy), (cx + f.getlength(w), uy)], fill=rgb("bad"), width=2)
        cx += wl
    return cy + size + 10


def section_label(d, xy, s: str, size=13, color="muted", spacing=1.0):
    """Uppercase section label with 1 px letter spacing."""
    f = FONT(size, True)
    x, y = xy
    for ch in s.upper():
        d.text((x, y), ch, font=f, fill=rgb(color))
        x += f.getlength(ch) + spacing


def card(d, box, title=None):
    x0, y0, x1, y1 = box
    # soft shadow (0 8px 24px), drawn as two widening layers on the page background
    d.rounded_rectangle((x0 - 2, y0 + 4, x1 + 2, y1 + 10), radius=20, fill=rgb("shadow"))
    d.rounded_rectangle((x0, y0 + 2, x1, y1 + 6), radius=18, fill=rgb("header"))
    d.rounded_rectangle(box, radius=16, fill=rgb("panel"), outline=rgb("card_edge"), width=1)
    if title:
        section_label(d, (x0 + 18, y0 + 15), title)


def overlay_landmarks(img: np.ndarray, raw: dict, t: int, s: float) -> None:
    """Draw theme-coloured landmarks on a BGR image scaled by s (in place)."""
    m = raw["mask"][t]
    lw = max(1, int(round(s)))
    if m[3]:
        p = raw["pose"][t]
        for a, b in ARM_EDGES:
            cv2.line(img, tuple((p[a, :2] * s).astype(int)), tuple((p[b, :2] * s).astype(int)), bgr("arm"), lw + 1, cv2.LINE_AA)
    for k, col in (("lh", 0), ("rh", 1)):
        if m[col]:
            h = raw[k][t]
            for a, b in HAND_EDGES:
                cv2.line(img, tuple((h[a, :2] * s).astype(int)), tuple((h[b, :2] * s).astype(int)), bgr("M"), lw, cv2.LINE_AA)
            for q in h:
                cv2.circle(img, tuple((q[:2] * s).astype(int)), lw + 1, bgr("M"), -1, cv2.LINE_AA)
    if m[2]:
        f = raw["face"][t]
        for i in UPPER_FACE:
            cv2.circle(img, tuple((f[i, :2] * s).astype(int)), lw, bgr("U"), -1, cv2.LINE_AA)
        for i in MOUTH:
            cv2.circle(img, tuple((f[i, :2] * s).astype(int)), lw, bgr("O"), -1, cv2.LINE_AA)
        nose = f[1, :2] * s
        cv2.circle(img, tuple(nose.astype(int)), lw + 2, bgr("H"), -1, cv2.LINE_AA)


def skeleton_frame(raw: dict, t: int, wh=(210, 260), s=2.0) -> np.ndarray:
    img = np.zeros((int(wh[1] * s), int(wh[0] * s), 3), np.uint8)
    img[:] = bgr("panel")
    overlay_landmarks(img, raw, t, s)
    return img


def paste(canvas: Image.Image, bgr_img: np.ndarray, xy) -> None:
    canvas.paste(Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)), xy)


def header(d, subtitle: str):
    d.rectangle((0, 0, W, 64), fill=rgb("header"))
    d.line([(0, 64), (W, 64)], fill=rgb("line"), width=1)
    text(d, (24, 12), "Non-Manual Markers in Sign Language Translation", 28, "text", bold=True)
    text(d, (W - 24, 23), subtitle, 15, "muted", anchor="ra")
    d.rounded_rectangle((24, 54, 160, 58), radius=2, fill=rgb("accent"))


def legend(d, y, keys: str):
    x = 24
    for c in ("M", "U", "O", "H"):
        d.ellipse((x, y + 3, x + 12, y + 15), fill=rgb(c))
        text(d, (x + 18, y), CUE_LABEL[c], 14, "muted")
        x += 30 + FONT(14).getlength(CUE_LABEL[c])
    text(d, (W - 24, y), keys, 14, "muted", anchor="ra")


# translation mode
def prepare(args):
    from .data import SignDataset, collate
    from .evaluate import load_model
    from .utils import get_device

    device = get_device("auto")
    model, cfg, vocab = load_model(Path(args.run), args.data, device)
    base = load_model(Path(args.compare), args.data, device) if args.compare else None
    ds = SignDataset(args.data, args.split, cfg["streams"], vocab, cfg["max_frames"])
    bds = SignDataset(args.data, args.split, base[1]["streams"], base[2], base[1]["max_frames"]) if base else None
    names = [n for n, _ in ds.items]
    if args.videos:
        wanted = [l.strip() for l in Path(args.videos).read_text(encoding="utf-8").splitlines() if l.strip()]
        picks = [names.index(n) for n in wanted if n in names]
    elif args.video:
        picks = [names.index(v) for v in args.video]
    else:
        picks = random.Random(args.seed).sample(range(len(ds)), min(args.random, len(ds)))
    col = partial(collate, pad_id=vocab.pad)

    def run(m, c, v, item):
        from .train import to_device
        from .text import detokenize
        b = to_device(col([item]), device)
        seqs, gates, pad = m.beam_search(b["streams"], b["lengths"], v.bos, v.eos, args.beam, c["max_out_len"])
        valid = ~pad[0].cpu().numpy()
        return detokenize(v.decode(seqs[0])), {k: g[0, :, 0].cpu().numpy()[valid] for k, g in gates.items()}

    split_dir = None
    if args.frames_root:
        from .extract import find_split_dirs
        split_dir = find_split_dirs(Path(args.frames_root)).get(args.split)
    videos = []
    print("translating selected videos ...")
    for i in picks:
        item = ds[i]
        hyp, gates = run(model, cfg, vocab, item)
        bhyp = run(base[0], base[1], base[2], bds[i])[0] if base else None
        raw = dict(np.load(Path(args.data) / "raw" / args.split / f"{item['name']}.npz"))
        frames = None
        if split_dir is not None and (split_dir / item["name"]).is_dir():
            from .extract import _frame_key
            fps = sorted((split_dir / item["name"]).rglob("*.png"), key=_frame_key)
            frames = [fps[j] for j in raw["frame_idx"] if j < len(fps)]
        videos.append({"name": item["name"], "ref": item["ref"], "hyp": hyp, "bhyp": bhyp,
                       "gates": gates, "streams": list(cfg["streams"]), "raw": raw, "frames": frames})
        print(f"  {item['name']}\n    REF {item['ref']}\n    OUT {hyp}" + (f"\n    C0  {bhyp}" if bhyp else ""))
    if args.english:
        from .english import get_translator
        tr = get_translator()
        if tr is not None:
            print("adding English (automatic translation, display only) ...")
            for v in videos:
                v["ref_en"], v["hyp_en"] = tr.one(v["ref"]), tr.one(v["hyp"])
                v["bhyp_en"] = tr.one(v["bhyp"]) if v["bhyp"] is not None else None
                print(f"  {v['name']}\n    REF(en) {v['ref_en']}\n    OUT(en) {v['hyp_en']}")
    base_label = model_label(base[1], Path(args.compare).name) if base else None
    return videos, model_label(cfg, Path(args.run).name), base_label


def model_label(cfg: dict, run_name: str) -> str:
    """Panel heading from the run's own config, e.g. 'Hands + upper face + mouth + head pose, gated'."""
    names = {"M": "Hands", "U": "upper face", "O": "mouth", "H": "head pose", "F": "face (no head removal)"}
    parts = [names.get(s, s) for s in cfg["streams"]]
    parts[0] = parts[0][0].upper() + parts[0][1:]
    label = " + ".join(parts) + (" only" if len(parts) == 1 else ", " + cfg["fusion"])
    label += f"  ({run_name})"
    if cfg["fusion"] == "gated" and set(cfg["streams"]) == {"M", "U", "O", "H"}:
        label += "  - proposed"
    return label


def render_translation(v, t: int, finished: bool, run_name: str, base_name: str | None, paused: bool) -> np.ndarray:
    canvas = Image.new("RGB", (W, H), rgb("bg"))
    d = ImageDraw.Draw(canvas)
    header(d, "BITS F459 Computer Vision  ·  Team 06")
    raw, T = v["raw"], len(v["raw"]["mask"])
    # left: video with landmarks
    s = 2.0
    if v["frames"]:
        img = cv2.imread(str(v["frames"][min(t, len(v["frames"]) - 1)]))
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        overlay_landmarks(img, raw, t, s)
    else:
        wh = tuple(int(x) for x in raw.get("img_wh", (210, 260)))
        img = skeleton_frame(raw, t, wh, s)
    card(d, (16, 76, 16 + img.shape[1] + 16, 76 + img.shape[0] + 70))
    paste(canvas, img, (24, 84))
    py = 84 + img.shape[0] + 14
    d.rounded_rectangle((24, py, 24 + img.shape[1], py + 8), radius=4, fill=rgb("line"))
    d.rounded_rectangle((24, py, 24 + int(img.shape[1] * (t + 1) / T), py + 8), radius=4, fill=rgb("accent"))
    text(d, (24, py + 18), f"{v['name']}", 13, "muted")
    text(d, (24 + img.shape[1], py + 18), ("PAUSED  " if paused else "") + f"frame {t+1}/{T} · 12.5 fps", 13,
         "accent" if paused else "muted", anchor="ra")
    x0 = 16 + img.shape[1] + 32
    cw = W - x0 - 16
    # right top: gate bars
    gates = v["gates"]
    card(d, (x0, 76, x0 + cw, 300), "HOW MUCH THE MODEL USES EACH FACE CUE (gate value, live)" if gates
         else "FACE CUES IN THIS MODEL")
    if gates:
        n_steps = len(next(iter(gates.values())))
        k = min(int(t * n_steps / max(T, 1)), n_steps - 1)
        y = 112
        for c in ("U", "O", "H", "F"):
            if c not in gates:
                continue
            g = float(gates[c][k])
            d.ellipse((x0 + 18, y + 4, x0 + 30, y + 16), fill=rgb(c))
            text(d, (x0 + 38, y), CUE_LABEL[c], 16, "text")
            bx, bw = x0 + 190, cw - 280
            d.rounded_rectangle((bx, y + 5, bx + bw, y + 15), radius=5, fill=rgb("line"))
            d.rounded_rectangle((bx, y + 5, bx + max(10, int(bw * g)), y + 15), radius=5, fill=rgb(c))
            text(d, (x0 + cw - 18, y), f"{g:.2f}", 16, "text", anchor="ra")
            y += 34
        # mini timeline of the gates so far
        gx, gy, gw, gh = x0 + 18, 230, cw - 36, 56
        d.rounded_rectangle((gx, gy, gx + gw, gy + gh), radius=8, fill=rgb("bg"), outline=rgb("border"))
        for c, g in gates.items():
            pts = [(gx + gw * j / max(n_steps - 1, 1), gy + gh - gh * float(g[j])) for j in range(k + 1)]
            if len(pts) > 1:
                d.line(pts, fill=rgb(c), width=2)
        d.line([(gx + gw * k / max(n_steps - 1, 1), gy), (gx + gw * k / max(n_steps - 1, 1), gy + gh)],
               fill=rgb("muted"), width=1)
    elif any(c in v.get("streams", ()) for c in ("U", "O", "H", "F")):
        y = 112
        for c in ("U", "O", "H", "F"):
            if c in v["streams"]:
                d.ellipse((x0 + 18, y + 4, x0 + 30, y + 16), fill=rgb(c))
                text(d, (x0 + 38, y), CUE_LABEL[c], 16, "text")
                text(d, (x0 + cw - 18, y), "always used", 16, "muted", anchor="ra")
                y += 34
        text(d, (x0 + 18, 230), "Concatenation: every face cue is joined to the hands at every frame (no gates).",
             15, "muted")
    else:
        text(d, (x0 + 18, 140), "This configuration has no gates (hands only or concatenation).", 15, "muted")
    # right bottom: translations
    has_en = "ref_en" in v
    card(d, (x0, 316, x0 + cw, H - 52), "TRANSLATION  (German model output" + (" + English" if has_en else "") + ")")
    ref_words = v["ref"].lower().split()

    def translations(d, fs: int) -> int:
        es = fs - 1

        def english(y, key):
            if has_en and v.get(key):
                for line in wrap("EN: " + v[key], es, cw - 36)[:2]:
                    text(d, (x0 + 18, y), line, es, "en")
                    y += es + 5
            return y

        y = 354
        text(d, (x0 + 18, y), "Reference", 14, "muted", bold=True)
        y += 20
        for line in wrap(v["ref"], fs, cw - 36)[:2]:
            text(d, (x0 + 18, y), line, fs, "text")
            y += fs + 7
        y = english(y, "ref_en") + 8
        if not finished:
            text(d, (x0 + 18, y), "translating" + "." * (1 + (t // 4) % 3), fs, "muted")
            return y
        if v["bhyp"] is not None:
            text(d, (x0 + 18, y), base_name, 14, "muted", bold=True)
            y = words_line(d, x0 + 18, y + 20, v["bhyp"].split(), ref_words, fs, cw - 36) - 4
            y = english(y, "bhyp_en") + 8
        text(d, (x0 + 18, y), run_name, 14, "accent", bold=True)
        y = words_line(d, x0 + 18, y + 20, v["hyp"].split(), ref_words, fs, cw - 36) - 4
        return english(y, "hyp_en")

    # largest font size whose text still ends above the footer note
    for fs in (19, 17, 16, 15, 14, 13):
        if translations(ImageDraw.Draw(canvas.copy()), fs) <= H - 86:
            break
    translations(d, fs)
    note = "green/red = German word matches the reference or not"
    if has_en:
        note += "   ·   EN = automatic translation (opus-mt-de-en)"
    text(d, (x0 + 18, H - 82), note, 13, "muted")
    legend(d, H - 34, "SPACE pause · N next · R replay · S screenshot · Q quit")
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def translation_mode(args) -> None:
    videos, run_name, base_name = prepare(args)
    if not videos:
        raise SystemExit("No videos selected.")
    writer = None
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    show = not args.no_window
    if show:
        cv2.namedWindow("Team 06 live demo", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Team 06 live demo", W, H)
    delay = 1.0 / args.fps
    vi = 0
    while vi < len(videos):
        v = videos[vi]
        T = len(v["raw"]["mask"])
        paused, hold_frames = False, int(args.hold * args.fps)
        total = T + hold_frames
        step = 0
        while step < total:
            t0 = time.time()
            finished = step >= T - 1
            frame = render_translation(v, min(step, T - 1), finished, run_name, base_name, paused)
            if writer is not None and not paused:
                writer.write(frame)
            if show:
                cv2.imshow("Team 06 live demo", frame)
                key = cv2.waitKey(max(1, int((delay - (time.time() - t0)) * 1000))) & 0xFF
                if key in (ord("q"), 27):
                    vi = len(videos)
                    break
                if key == ord(" "):
                    paused = not paused
                elif key == ord("n"):
                    break
                elif key == ord("r"):
                    step = 0
                    continue
                elif key == ord("s"):
                    p = Path("results/demo") / f"screenshot_{v['name']}_{step}.png"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(p), frame)
                    print(f"saved {p}")
                if cv2.getWindowProperty("Team 06 live demo", cv2.WND_PROP_VISIBLE) < 1:
                    vi = len(videos)
                    break
            if not paused:
                step += 1
        if vi >= len(videos):
            break
        vi += 1
    if writer is not None:
        writer.release()
        print(f"saved video {args.save}")
    if show:
        cv2.destroyAllWindows()


# webcam mode
def face_measures(face: np.ndarray, mu: np.ndarray) -> dict:
    """Eyebrow raise, mouth opening and head angles from one 478-point face (pixel units)."""
    from scipy.spatial.transform import Rotation

    from .partition import procrustes, to_head_frame

    R, s, t = procrustes(face[None], mu)
    head = to_head_frame(face[None], R, s, t)[0]
    brow_y = head[LEFT_EYEBROW + RIGHT_EYEBROW, 1].mean()
    eye_y = head[LEFT_EYE + RIGHT_EYE, 1].mean()
    yaw, pitch, roll = np.degrees(Rotation.from_matrix(R[0]).as_euler("yxz"))
    return {"brow_gap": float(eye_y - brow_y), "mouth_gap": float(np.linalg.norm(head[13] - head[14])),
            "yaw": float(yaw), "pitch": float(pitch), "roll": float(roll)}


class LiveTranslator:
    """Runs a recorded webcam clip through the SAME pipeline as the test videos:
    landmarks -> normalise + Procrustes (TRAIN mean face) -> standardise -> model (beam search)."""

    def __init__(self, run_dir: str, data_dir: str, beam: int = 4):
        from .data import load_stream_stats
        from .evaluate import load_model
        from .utils import get_device

        self.device = get_device("auto")
        self.model, self.cfg, self.vocab = load_model(Path(run_dir), data_dir, self.device)
        self.mu = np.load(Path(data_dir) / "stats" / "mean_face.npy")
        self.mean, self.std = load_stream_stats(data_dir, self.cfg["streams"])
        self.beam = beam

    def __call__(self, frames: list[dict], img_wh) -> tuple[str, dict]:
        import torch

        from .data import make_features
        from .partition import make_streams
        from .text import detokenize

        raw = {k: np.stack([f[k] for f in frames]) for k in ("pose", "face", "lh", "rh", "mask")}
        raw["img_wh"] = np.array(img_wh)
        feats = make_features(make_streams(raw, self.mu), self.cfg["streams"], self.mean, self.std)
        streams = {k: torch.from_numpy(v)[None].to(self.device) for k, v in feats.items()}
        lengths = torch.tensor([len(frames)], device=self.device)
        with torch.no_grad():
            seqs, gates, pad = self.model.beam_search(streams, lengths, self.vocab.bos, self.vocab.eos,
                                                      self.beam, self.cfg["max_out_len"])
        g = {c: float(v[0, :, 0][~pad[0]].mean()) for c, v in gates.items()}
        return detokenize(self.vocab.decode(seqs[0])), g


def webcam_mode(args) -> None:
    import mediapipe as mp

    from .extract import _to_array, make_landmarker
    from .partition import centre_unit

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam (try --camera 1).")
    lm = make_landmarker(args.model, "video")
    calib, mu, base = [], None, None
    t_start = time.time()
    translator = LiveTranslator(args.run, args.data, args.beam) if args.run else None
    recording, clip, last_keep, result, rec_start = False, [], -1.0, None, 0.0
    cv2.namedWindow("Team 06 live tracking", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Team 06 live tracking", W, H)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h0, w0 = frame.shape[:2]
        rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img),
                                int((time.time() - t_start) * 1000))
        raw = {"mask": np.zeros((1, 4), np.uint8)}
        for k, n, col, src in (("lh", 21, 0, r.left_hand_landmarks), ("rh", 21, 1, r.right_hand_landmarks),
                               ("face", 478, 2, r.face_landmarks), ("pose", 33, 3, r.pose_landmarks)):
            arr, ok_ = _to_array(src, n, w0, h0)
            raw[k] = arr[None]
            raw["mask"][0, col] = ok_
        now = time.time()
        if recording and now - last_keep >= 0.08:          # ~12.5 fps, same as training (stride 2 of 25 fps)
            clip.append({k: v[0].copy() for k, v in raw.items()})
            last_keep = now
        meas = None
        if raw["mask"][0, 2]:
            face = raw["face"][0]
            if mu is None:
                calib.append(centre_unit(face))
                if len(calib) >= 40:
                    mu = centre_unit(np.mean(calib, axis=0))
                    base = face_measures(face, mu)
            else:
                meas = face_measures(face, mu)
        s = min(620 / h0, 720 / w0)
        view = cv2.resize(frame, None, fx=s, fy=s)
        overlay_landmarks(view, raw, 0, s)
        canvas = Image.new("RGB", (W, H), rgb("bg"))
        d = ImageDraw.Draw(canvas)
        header(d, "LIVE CAMERA  ·  experimental" if translator else "LIVE TRACKING ONLY  ·  not translation")
        if recording:
            d.ellipse((40, 96, 58, 114), fill=rgb("bad"))
            text(d, (66, 94), f"REC {now - rec_start:4.1f} s  ({len(clip)} frames)  - SPACE to stop", 16, "text", bold=True)
        paste(canvas, view, (24, 80))
        x0, cw = 24 + view.shape[1] + 24, W - (24 + view.shape[1] + 24) - 16
        card(d, (x0, 76, x0 + cw, H - 52), "NON-MANUAL CUES, LIVE")
        y = 116
        if mu is None:
            text(d, (x0 + 18, y), "Calibrating: keep a neutral face ...", 17, "accent")
            text(d, (x0 + 18, y + 30), f"{len(calib)}/40 frames", 15, "muted")
        elif meas is None:
            text(d, (x0 + 18, y), "No face detected", 17, "bad")
        else:
            rows = [("U", "Eyebrow raise", (meas["brow_gap"] - base["brow_gap"]) / max(base["brow_gap"], 1e-6) * 4, False),
                    ("O", "Mouth opening", meas["mouth_gap"] / 0.25, False),
                    ("H", f"Head yaw  {meas['yaw']:+.0f}°", meas["yaw"] / 40, True),
                    ("H", f"Head pitch {meas['pitch']:+.0f}°", meas["pitch"] / 30, True),
                    ("H", f"Head roll  {meas['roll']:+.0f}°", meas["roll"] / 30, True)]
            for c, label, val, centred in rows:
                text(d, (x0 + 18, y), label, 16, "text")
                bx, bw = x0 + 18, cw - 36
                d.rounded_rectangle((bx, y + 28, bx + bw, y + 38), radius=5, fill=rgb("line"))
                v = float(np.clip(val, -1, 1)) if centred else float(np.clip(val, 0, 1))
                if centred:
                    mid = bx + bw // 2
                    a, b = sorted((mid, mid + int(v * bw / 2)))
                    d.rounded_rectangle((a, y + 28, max(b, a + 6), y + 38), radius=5, fill=rgb(c))
                    d.line([(mid, y + 22), (mid, y + 44)], fill=rgb("muted"), width=1)
                else:
                    d.rounded_rectangle((bx, y + 28, bx + max(10, int(bw * v)), y + 38), radius=5, fill=rgb(c))
                y += 64
        hands = ("left " if raw["mask"][0, 0] else "") + ("right" if raw["mask"][0, 1] else "")
        text(d, (x0 + 18, H - 230), f"Hands detected: {hands or 'none'}", 15, "M")
        if translator:
            if result:
                text(d, (x0 + 18, H - 200), "Model output (German):", 14, "accent", bold=True)
                yy = H - 178
                for line in wrap(result[0] or "(empty)", 18, cw - 36)[:3]:
                    text(d, (x0 + 18, yy), line, 18, "text")
                    yy += 24
                text(d, (x0 + 18, yy + 2), "gates: " + "  ".join(f"{CUE_LABEL[c]} {v:.2f}" for c, v in result[1].items()),
                     13, "muted")
            else:
                text(d, (x0 + 18, H - 200), "SPACE: record a signed sentence, SPACE again: translate", 14, "muted")
            text(d, (x0 + 18, H - 94), "Trained only on German Sign Language weather forecasts:", 13, "muted")
            text(d, (x0 + 18, H - 76), "other signing will not translate correctly.", 13, "muted")
        else:
            text(d, (x0 + 18, H - 94), "The translation model is trained on German Sign", 13, "muted")
            text(d, (x0 + 18, H - 76), "Language weather forecasts; it is shown on test videos.", 13, "muted")
        legend(d, H - 34, ("SPACE record/translate · " if translator else "") + "C recalibrate · Q quit")
        out = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
        cv2.imshow("Team 06 live tracking", out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty("Team 06 live tracking", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("c"):
            calib, mu, base = [], None, None
        if key == ord(" ") and translator:
            if not recording:
                recording, clip, result, rec_start, last_keep = True, [], None, time.time(), -1.0
            else:
                recording = False
                if len(clip) >= 8:
                    result = translator(clip, (w0, h0))
                    if args.english:
                        from .english import get_translator
                        tr = get_translator()
                        if tr is not None and result[0]:
                            result = (result[0] + "   |   EN: " + tr.one(result[0]), result[1])
                    print(f"[camera] {len(clip)} frames -> {result[0]}  gates {result[1]}")
                else:
                    result = ("(clip too short - record at least 1 second)", {})
    cap.release()
    lm.close()
    cv2.destroyAllWindows()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="trained run, e.g. runs/c5_all_gated_seed1")
    ap.add_argument("--compare", default=None, help="baseline run, e.g. runs/c0_manual_seed1")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames_root", default=None, help="unpacked PHOENIX folder, to show the real video")
    ap.add_argument("--video", nargs="+", default=None)
    ap.add_argument("--videos", default=None, help="text file with one video name per line")
    ap.add_argument("--random", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--hold", type=float, default=6.0, help="seconds to keep the result on screen")
    ap.add_argument("--save", default=None, help="also write an .mp4 (backup if the live run fails)")
    ap.add_argument("--no_window", action="store_true", help="render to --save only (no display)")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default="models/holistic_landmarker.task")
    ap.add_argument("--no_english", dest="english", action="store_false",
                    help="do not add the automatic English translation under the German output")
    args = ap.parse_args(argv)
    if args.webcam:
        webcam_mode(args)
    else:
        if not args.run:
            ap.error("--run is required (or use --webcam)")
        if args.no_window and not args.save:
            ap.error("--no_window needs --save")
        translation_mode(args)


if __name__ == "__main__":
    main()
