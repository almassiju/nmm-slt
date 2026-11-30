"""Training report: one master CSV with every run, its checks and an overall verdict.

  python -m nmslt.report                  # update the report files in results/
  python -m nmslt.report --recheck_data   # also re-scan data/cache for the data-quality checks

Writes (Excel-ready CSV, UTF-8):
  results/master_training_report.csv   one row per training run: settings, metrics, checks, verdict
  results/metric_checks.csv            every metric and check per run with expected range and status
  results/data_quality_checks.csv      checks on the processed dataset
  results/training_errors.csv          every error and interruption (append-only)
  results/metric_dictionary.csv        meaning of every column, metric and status
  results/training_summary.txt         the same in plain sentences

It reads only files the pipeline already writes (runs/*/config.yaml, meta.json, log.csv, DONE,
eval_*/scores.json, data/), so it can run at any time, also while a run is training.
train.py and evaluate.py call it when they finish or fail. Rows are never deleted: a run whose
folder disappears keeps its last row. Thresholds: configs/report_thresholds.yaml.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from .data import stream_dim
from .utils import ROOT, load_config

RESULTS = ROOT / "results"
MASTER = RESULTS / "master_training_report.csv"
CHECKS = RESULTS / "metric_checks.csv"
DQ_FILE = RESULTS / "data_quality_checks.csv"
ERRORS = RESULTS / "training_errors.csv"
DICTIONARY = RESULTS / "metric_dictionary.csv"
SUMMARY = RESULTS / "training_summary.txt"
CACHE = RESULTS / ".report_cache.json"
THRESHOLDS = ROOT / "configs" / "report_thresholds.yaml"
SPLITS = ("train", "dev", "test")
CODE_FILES = ("nmslt/data.py", "nmslt/model.py", "nmslt/train.py", "nmslt/partition.py", "nmslt/text.py")

PASS, FAIL, WARN, NA, INCOMPLETE, NOT_EVAL = "PASS", "FAIL", "WARNING", "NOT APPLICABLE", "INCOMPLETE", "NOT EVALUATED"
SEVERITY = {FAIL: 3, WARN: 2, PASS: 1, NA: 0, NOT_EVAL: 0}
DATASET = "RWTH-PHOENIX-Weather-2014T (German Sign Language weather forecasts)"
DATASET_VERSION = "v3 (phoenix-2014-T.v3.tar.gz), official train/dev/test split"
DATASET_PATH = "datasets/PHOENIX-2014-T-release-v3"
CUE_NAMES = {"M": "hands and arms", "U": "upper face", "O": "mouth", "H": "head pose", "F": "face without head-pose removal"}

ERROR_COLUMNS = ["Error ID", "Date and Time", "Training Run ID", "Run Folder", "Stage", "Error Type",
                 "Error Message", "Where It Occurred", "Possible Reason", "Suggested Solution",
                 "Resolved (Yes/No)", "Resolution Details", "Effect on the Run"]
CHECK_COLUMNS = ["Training Run ID", "Run Folder", "Check ID", "Check Group", "Metric or Check", "Actual Result",
                 "Unit", "Expected Minimum", "Expected Maximum", "Within Expected Range (Yes/No)", "Status",
                 "Critical (Yes/No)", "Explanation", "Recommended Correction"]
DQ_COLUMNS = ["Check ID", "Check Name", "Category", "Actual Finding", "Expected Condition", "Status",
              "Critical (Yes/No)", "Explanation", "Recommended Correction", "Checked At"]


# helpers
def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def local_time(ts: float | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else NOT_EVAL


def num(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return NOT_EVAL
    return f"{x:.{nd}f}"


def worst(statuses) -> str:
    statuses = [s for s in statuses if s in SEVERITY]
    return max(statuses, key=lambda s: SEVERITY[s]) if statuses else NOT_EVAL


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    """Write via a temporary file; if Excel has the file open, keep the old one and say so."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(rows)
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(2)
    print(f"[report] {path.name} is open in another program (Excel?); new version left in {tmp.name}",
          file=sys.stderr)


def code_version() -> str:
    h = hashlib.sha1()
    for f in CODE_FILES:
        p = ROOT / f
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:10]


def make_run_id(run_name: str, started: float) -> str:
    return f"{run_name}@{datetime.fromtimestamp(started):%Y%m%d-%H%M}"


def check(group, cid, name, actual, unit="", lo=None, hi=None, status=PASS, critical=False,
          explanation="", correction="") -> dict:
    within = "-"
    if lo is not None or hi is not None:
        try:
            v = float(actual)
            within = "Yes" if (lo is None or v >= lo) and (hi is None or v <= hi) else "No"
        except (TypeError, ValueError):
            within = "-"
    return {"Check ID": cid, "Check Group": group, "Metric or Check": name, "Actual Result": actual, "Unit": unit,
            "Expected Minimum": "-" if lo is None else lo, "Expected Maximum": "-" if hi is None else hi,
            "Within Expected Range (Yes/No)": within, "Status": status, "Critical (Yes/No)": "Yes" if critical else "No",
            "Explanation": explanation, "Recommended Correction": correction or "-"}


def range_check(group, cid, name, value, lo, hi, margin, unit, what) -> dict:
    """PASS inside [lo, hi]; WARNING slightly below lo or above hi (suspicious); FAIL far below lo."""
    if value is None:
        return check(group, cid, name, NOT_EVAL, unit, lo, hi, NOT_EVAL, explanation=f"{what} not available yet.")
    v = round(float(value), 2)
    if lo is None:
        st, ex, fix = (NA, f"No expected minimum configured for {name}; value recorded without a range check.",
                       "Set a minimum in configs/report_thresholds.yaml if you have a reference value.")
        if hi is not None and v > hi:
            st, ex, fix = WARN, f"{v} is above {hi}: suspiciously high.", "Check for train/test leakage and the scoring."
        return check(group, cid, name, f"{v:.2f}", unit, lo, hi, st, explanation=ex, correction=fix)
    if hi is not None and v > hi:
        return check(group, cid, name, f"{v:.2f}", unit, lo, hi, WARN,
                     explanation=f"{v} is above the expected maximum {hi}: suspiciously high for this task.",
                     correction="Check for train/test leakage and that references and hypotheses are not mixed up.")
    if v >= lo:
        return check(group, cid, name, f"{v:.2f}", unit, lo, hi, PASS,
                     explanation=f"{v} is within the expected range {lo}-{hi}.")
    gap = lo - v
    st = WARN if gap <= margin else FAIL
    return check(group, cid, name, f"{v:.2f}", unit, lo, hi, st,
                 explanation=f"{v} is {gap:.2f} below the expected minimum {lo}" +
                             (" (slightly below target)." if st == WARN else "."),
                 correction="Train longer, tune the learning rate on dev, or check the input features.")


# data quality
def data_fingerprint(data: Path) -> str:
    parts = []
    for split in SPLITS:
        d = data / "cache" / split
        if d.is_dir():
            n, size, latest = 0, 0, 0.0
            for e in os.scandir(d):
                st = e.stat()
                n, size, latest = n + 1, size + st.st_size, max(latest, st.st_mtime)
            parts.append(f"{split}:{n}:{size}:{int(latest)}")
    for f in ("text/train.tsv", "text/dev.tsv", "text/test.tsv", "gate/dev/checklist.csv", "stats/stream_stats.npz"):
        p = data / f
        parts.append(f"{f}:{int(p.stat().st_mtime) if p.exists() else 0}")
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def read_text(data: Path, split: str) -> list[tuple[str, str]]:
    p = data / "text" / f"{split}.tsv"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        name, _, sent = line.partition("\t")
        rows.append((name, sent))
    return rows


def data_quality_checks(data: Path, th: dict) -> list[dict]:
    dq = th["data_quality"]
    rows = []

    def add(cid, name, cat, actual, expected, status, critical, explanation, correction="-"):
        rows.append({"Check ID": cid, "Check Name": name, "Category": cat, "Actual Finding": actual,
                     "Expected Condition": expected, "Status": status, "Critical (Yes/No)": "Yes" if critical else "No",
                     "Explanation": explanation, "Recommended Correction": correction, "Checked At": now_str()})

    text = {s: read_text(data, s) for s in SPLITS}
    counts = {s: len(text[s]) for s in SPLITS}
    exp = dq["expected_videos"]
    ok = all(counts[s] == exp[s] for s in SPLITS)
    add("DQ-01", "Number of videos per split", "Completeness",
        " / ".join(f"{s} {counts[s]}" for s in SPLITS), " / ".join(f"{s} {exp[s]}" for s in SPLITS),
        PASS if ok else FAIL, False,
        "Matches the official PHOENIX-2014-T split." if ok else "Differs from the official split sizes.",
        "-" if ok else "Re-run nmslt.text on the original corpus files.")

    empty = sum(1 for s in SPLITS for _, t in text[s] if not t.strip())
    add("DQ-02", "Missing target sentences (labels)", "Label validation", f"{empty} empty sentences",
        "0 empty sentences", PASS if empty == 0 else FAIL, True,
        "Every video has a German target sentence." if empty == 0 else "Some videos have no target sentence.",
        "-" if empty == 0 else "Check the corpus CSV files and re-run nmslt.text.")

    dup = {s: len(text[s]) - len({n for n, _ in text[s]}) for s in SPLITS}
    nd = sum(dup.values())
    add("DQ-03", "Duplicate records (same video twice in a split)", "Duplicates",
        " / ".join(f"{s} {dup[s]}" for s in SPLITS), "0 in every split", PASS if nd == 0 else FAIL, True,
        "No video appears twice." if nd == 0 else "Duplicate video names would be counted twice in training or scoring.",
        "-" if nd == 0 else "Remove duplicate rows from data/text/<split>.tsv and re-run nmslt.text.")

    names = {s: {n for n, _ in text[s]} for s in SPLITS}
    overlap = {f"{a}-{b}": len(names[a] & names[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    no = sum(overlap.values())
    add("DQ-04", "Train/dev/test overlap (data leakage, same video in two splits)", "Leakage",
        ", ".join(f"{k} {v}" for k, v in overlap.items()), "0 shared videos", PASS if no == 0 else FAIL, True,
        "No video is in two splits, so dev/test scores are on unseen videos." if no == 0
        else "Shared videos make dev/test scores too optimistic.",
        "-" if no == 0 else "Rebuild the splits from the official corpus files.")

    train_sents = {t for _, t in text["train"]}
    rep = sum(1 for _, t in text["test"] if t in train_sents)
    share = rep / max(counts["test"], 1)
    add("DQ-05", "Test sentences that also occur word for word in train", "Leakage",
        f"{rep} of {counts['test']} ({100 * share:.1f}%)", f"at most {100 * dq['max_repeated_sentence_share']:.0f}%",
        PASS if share <= dq["max_repeated_sentence_share"] else WARN, False,
        "Repeated phrases are normal in weather forecasts; the videos themselves are different." if share <= dq["max_repeated_sentence_share"]
        else "Many test sentences were seen in training; scores may partly reflect memorised sentences.",
        "-" if share <= dq["max_repeated_sentence_share"] else "Report this share next to the test scores.")

    vocab = set()
    for _, t in text["train"]:
        vocab.update(t.split())
    oov_parts, oov_max = [], 0.0
    for s in ("dev", "test"):
        toks = [w for _, t in text[s] for w in t.split()]
        o = sum(1 for w in toks if w not in vocab) / max(len(toks), 1)
        oov_max = max(oov_max, o)
        oov_parts.append(f"{s} {100 * o:.2f}%")
    add("DQ-06", "Unknown words in dev/test references (not in the training vocabulary)", "Label validation",
        ", ".join(oov_parts), f"at most {100 * dq['max_oov_share']:.0f}% of words",
        PASS if oov_max <= dq["max_oov_share"] else WARN, False,
        "The model can only output words seen in training; these words can never be produced.",
        "-" if oov_max <= dq["max_oov_share"] else "Consider sub-word units (e.g. BPE) for the target text.")

    add("DQ-07", "Class imbalance", "Class balance", "not applicable", "-", NA, False,
        "This is sentence translation, not classification: there are no classes to balance. "
        "Word frequencies are handled by the training loss.", "-")

    missing, nan, inf, bad_types, short, out, total = 0, 0, 0, set(), 0, 0, 0
    det = {s: np.zeros(4) for s in SPLITS}
    nframes = {s: 0 for s in SPLITS}
    for s in SPLITS:
        d = data / "cache" / s
        for name, _ in text[s]:
            p = d / f"{name}.npz"
            if not p.exists():
                missing += 1
                continue
            with np.load(p) as z:
                mask = z["mask"]
                T = len(mask)
                nframes[s] += T
                det[s] += mask.sum(0)
                short += T < dq["min_frames"]
                for k in z.files:
                    a = z[k]
                    if k == "mask":
                        if a.dtype != np.uint8:
                            bad_types.add(f"mask:{a.dtype}")
                        continue
                    if a.dtype not in (np.float16, np.float32):
                        bad_types.add(f"{k}:{a.dtype}")
                    a32 = a.astype(np.float32)
                    nan += int(np.isnan(a32).sum())
                    inf += int(np.isinf(a32).sum())
                    out += int((np.abs(a32[np.isfinite(a32)]) > dq["outlier_abs_value"]).sum())
                    total += a32.size
    add("DQ-08", "Videos without extracted landmarks", "Completeness", f"{missing} of {sum(counts.values())}",
        "0", PASS if missing == 0 else (WARN if missing <= 0.01 * sum(counts.values()) else FAIL), False,
        "Every sentence has its landmark file." if missing == 0 else "These videos are skipped in training and scoring.",
        "-" if missing == 0 else "Re-run nmslt.extract (skips finished videos), then nmslt.partition --overwrite.")
    add("DQ-09", "Missing values (NaN) in landmark features", "Invalid values", f"{nan} of {total:,} values",
        "0", PASS if nan == 0 else FAIL, True,
        "No NaN values." if nan == 0 else "NaN values make the training loss NaN.",
        "-" if nan == 0 else "Re-run nmslt.partition --overwrite and check the raw files.")
    add("DQ-10", "Infinite values in landmark features", "Invalid values", f"{inf} of {total:,} values",
        "0", PASS if inf == 0 else FAIL, True,
        "No infinite values (also none from the float16 storage)." if inf == 0 else "Infinite values break training.",
        "-" if inf == 0 else "Store the cache as float32 or clip values in nmslt.partition.")
    add("DQ-11", "Data types of stored features", "Data types",
        "all float16/float32, mask uint8" if not bad_types else ", ".join(sorted(bad_types)),
        "features float16 or float32, mask uint8", PASS if not bad_types else FAIL, True,
        "Types are as written by nmslt.partition." if not bad_types else "Unexpected data types.",
        "-" if not bad_types else "Re-run nmslt.partition --overwrite.")
    add("DQ-12", "Very short videos", "Invalid values", f"{short} videos under {dq['min_frames']} frames",
        "0", PASS if short == 0 else WARN, False,
        "All videos are long enough to encode." if short == 0 else "Very short videos give the model almost no input.",
        "-" if short == 0 else "Inspect these videos; drop them if extraction failed.")
    oshare = out / max(total, 1)
    add("DQ-13", "Outliers in landmark features", "Outliers",
        f"{out:,} values ({100 * oshare:.4f}%) beyond {dq['outlier_abs_value']} shoulder widths",
        f"at most {100 * dq['outlier_max_share']:.2f}% of values", PASS if oshare <= dq["outlier_max_share"] else WARN,
        False, "Values are in signer-normalised units, so large values mean a wrong detection or normalisation.",
        "-" if oshare <= dq["outlier_max_share"] else "Look at the affected videos; check shoulder detection.")

    labels = ["left hand", "right hand", "face", "pose"]
    rates = {s: det[s] / max(nframes[s], 1) for s in SPLITS}
    for j, (cid, lab) in enumerate(zip(("DQ-14", "DQ-15", "DQ-16", "DQ-17"), labels)):
        low = min(rates[s][j] for s in SPLITS)
        ok = low >= dq["min_detection_rate"]
        is_hand = j < 2
        st = PASS if ok else (WARN if is_hand else FAIL)
        add(cid, f"Detection rate: {lab}", "Missing values (landmarks)",
            " / ".join(f"{s} {100 * rates[s][j]:.1f}%" for s in SPLITS),
            f"at least {100 * dq['min_detection_rate']:.0f}% of frames in every split", st, False,
            "Detected often enough." if ok else
            ("Below the gate rule. Hands are the baseline input of every configuration, so the project continued "
             "and the limitation is reported (misses are mostly motion blur)." if is_hand
             else "Below the gate rule; cues that depend on it are unreliable."),
            "-" if ok else ("Mention the hand detection rate as a limitation; --upsample does not fix motion blur."
                            if is_hand else "Re-extract with --upsample 2 or drop the dependent cues."))

    gate = ROOT / "results" / "gate_decision.md"
    cl = data / "gate" / "dev" / "checklist.csv"
    if gate.exists():
        txt = gate.read_text(encoding="utf-8")
        dec = {}
        for line in txt.splitlines():
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 4 and cells[3] in ("PASS", "FAIL"):
                dec[cells[0]] = f"{cells[2]} {cells[3]}"
        failed = [k for k, v in dec.items() if v.endswith("FAIL")]
        cl_txt = cl.read_text(encoding="utf-8") if cl.exists() else ""
        by_ai = "checked by AI" in cl_txt
        reviewed = by_ai and "reviewed by team" in cl_txt
        st = WARN if failed or by_ai else PASS
        expl = "Visual check of 100 dev frames (results/gate_decision.md)."
        if failed:
            expl += f" Failed: {', '.join(failed)}; the project continued and reports it as a limitation."
        if reviewed:
            expl += (" The frames were labelled by an AI assistant; the team reviewed the images and confirmed"
                     " the labels, but did not label them independently.")
        elif by_ai:
            expl += " The frames were checked by an AI assistant, not by two people."
        add("DQ-18", "Data-quality gate (visual check of landmarks)", "Label validation",
            "; ".join(f"{k}: {v}" for k, v in dec.items()), "every cue PASS, checked by two people", st, False, expl,
            "Re-check the images in data/gate/dev/ by hand and re-run nmslt.gate --decide."
            if by_ai and not reviewed else "-")
    else:
        add("DQ-18", "Data-quality gate (visual check of landmarks)", "Label validation", "not run",
            "every cue PASS", NOT_EVAL, False, "results/gate_decision.md does not exist.",
            "Run nmslt.gate --split dev --sample 100, fill the checklist, then --decide.")

    stats_p = data / "stats" / "stream_stats.npz"
    if stats_p.exists():
        with np.load(stats_p) as st_:
            bad = [k for k in st_.files if k.endswith("_std") and (not np.isfinite(st_[k]).all() or (st_[k] <= 0).any())]
            streams = sorted({k.split("_")[0] for k in st_.files})
        add("DQ-19", "Feature scaling (standardisation)", "Preprocessing",
            f"mean/std stored for streams {', '.join(streams)}; {len(bad)} invalid std arrays",
            "mean and std for every stream, all std > 0", PASS if not bad else FAIL, True,
            "Features are standardised with statistics from TRAIN only (nmslt.partition; unit test T-04), "
            "so no dev/test information leaks into training." if not bad else "Zero or invalid std breaks standardisation.",
            "-" if not bad else "Re-run nmslt.partition --overwrite.")
    else:
        add("DQ-19", "Feature scaling (standardisation)", "Preprocessing", "data/stats/stream_stats.npz missing",
            "file present", FAIL, True, "Training cannot standardise features.", "Run nmslt.partition.")

    stages = {"raw landmarks": all((data / "raw" / s).is_dir() for s in SPLITS),
              "cue streams": all((data / "cache" / s).is_dir() for s in SPLITS),
              "sentences and vocabulary": (data / "text" / "vocab.json").exists(),
              "frozen test subsets": (data / "subsets" / "negation.txt").exists(),
              "statistics": stats_p.exists(), "gate decision": gate.exists()}
    done = [k for k, v in stages.items() if v]
    todo = [k for k, v in stages.items() if not v]
    add("DQ-20", "Preprocessing status", "Preprocessing", f"done: {', '.join(done)}" + (f"; missing: {', '.join(todo)}" if todo else ""),
        "all stages done", PASS if not todo else FAIL, True,
        "Extraction, text, gate and partition stages are complete." if not todo else "Some preprocessing stages are missing.",
        "-" if not todo else "Run the missing stages (README steps 5-8).")
    return rows


def load_data_quality(data: Path, th: dict, recheck: bool) -> list[dict]:
    fp = data_fingerprint(data)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    old = read_csv(DQ_FILE)
    th_key = hashlib.sha1(json.dumps(th["data_quality"], sort_keys=True).encode()).hexdigest()[:8]
    if old and not recheck and cache.get("data_fingerprint") == fp and cache.get("dq_thresholds") == th_key:
        return old
    print("[report] checking the processed dataset (about a minute) ...")
    rows = data_quality_checks(data, th)
    write_csv(DQ_FILE, DQ_COLUMNS, rows)
    cache.update(data_fingerprint=fp, dq_thresholds=th_key)
    CACHE.write_text(json.dumps(cache))
    return rows


# errors
def load_errors() -> list[dict]:
    return read_csv(ERRORS)


def save_errors(rows: list[dict]) -> None:
    write_csv(ERRORS, ERROR_COLUMNS, rows)


def next_error_id(rows: list[dict]) -> str:
    n = max([int(r["Error ID"].split("-")[1]) for r in rows if r.get("Error ID", "").startswith("E-")] or [0])
    return f"E-{n + 1:03d}"


ERROR_HINTS = [
    (("out of memory", "not enough memory", "unable to allocate", "memoryerror", "memory allocation", "dataloader worker"),
     "Not enough free RAM (8 GB laptop; other programs open).",
     "Close other programs; keep num_workers: 0 and OPENBLAS_NUM_THREADS=1; lower batch_size if it repeats; rerun with --resume."),
    (("no space left", "errno 28"), "The disk is full.", "Free space or move temp/cache folders to E:."),
    (("already has a checkpoint",), "The run folder already has a checkpoint.", "Add --resume, or delete the folder to start over."),
    (("no such file", "filenotfound", "not found"), "An input file is missing.", "Run the earlier pipeline stage that creates it."),
    (("keyboardinterrupt",), "Stopped by the user (Ctrl+C or the window was closed).", "Rerun the same command with --resume."),
    (("cuda",), "GPU problem.", "Lower batch_size or run on CPU."),
]


def diagnose(text: str) -> tuple[str, str]:
    t = text.lower()
    for keys, reason, fix in ERROR_HINTS:
        if any(k in t for k in keys):
            return reason, fix
    return "See the error message and the console log.", "Fix the cause, then rerun the same command (with --resume for training)."


def run_folder_from_argv(stage: str, argv: list[str]) -> Path | None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--run")
    a, _ = ap.parse_known_args(argv)
    if a.run:
        return Path(a.run)
    if a.config:
        try:
            name = load_config(a.config)["name"]
        except Exception:
            return None
        return Path(a.runs) / (f"{name}_seed{a.seed}" + (f"_{a.tag}" if a.tag else ""))
    return None


def run_id_of(run: Path) -> str:
    meta = run / "meta.json"
    if meta.exists():
        try:
            m = json.loads(meta.read_text())
            if m.get("run_id"):
                return m["run_id"]
        except Exception:
            pass
    cfg = run / "config.yaml"
    return make_run_id(run.name, cfg.stat().st_mtime) if cfg.exists() else f"{run.name}@not-started"


def record_error(stage: str, argv: list[str], exc: BaseException) -> None:
    run = run_folder_from_argv(stage, argv)
    tb = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ else []
    where = f"{Path(tb[-1].filename).name}, line {tb[-1].lineno}, in {tb[-1].name}" if tb else stage
    msg = f"{type(exc).__name__}: {exc}".strip()
    reason, fix = diagnose(msg)
    rows = load_errors()
    rows.append({"Error ID": next_error_id(rows), "Date and Time": now_str(),
                 "Training Run ID": run_id_of(run) if run else "-", "Run Folder": run.as_posix() if run else "-",
                 "Stage": stage, "Error Type": type(exc).__name__, "Error Message": msg[:400],
                 "Where It Occurred": where, "Possible Reason": reason, "Suggested Solution": fix,
                 "Resolved (Yes/No)": "No", "Resolution Details": "-",
                 "Effect on the Run": "Interrupted" if isinstance(exc, KeyboardInterrupt) else "Failed"})
    save_errors(rows)
    print(f"[report] error recorded in {ERRORS.relative_to(ROOT)}", file=sys.stderr)


def tracked(main, stage: str) -> None:
    """Run a pipeline entry point; record any failure and refresh the report afterwards."""
    argv = sys.argv[1:]
    try:
        main(argv)
    except BaseException as e:
        if not (isinstance(e, SystemExit) and e.code in (None, 0)):
            try:
                record_error(stage, argv, e)
            except Exception as e2:
                print(f"[report] could not record the error: {e2}", file=sys.stderr)
        if not isinstance(e, KeyboardInterrupt):
            quiet_build()
        raise
    quiet_build()


def quiet_build() -> None:
    try:
        build(recheck_data=False, verbose=False)
    except Exception as e:
        print(f"[report] report not updated ({type(e).__name__}: {e}); run: python -m nmslt.report", file=sys.stderr)


# runs
def read_log(run: Path) -> list[dict]:
    rows = []
    for r in read_csv(run / "log.csv"):
        try:
            rows.append({k: float(v) for k, v in r.items() if v not in ("", None)})
        except ValueError:
            continue
    return rows


def read_scores(run: Path, split: str) -> dict | None:
    p = run / f"eval_{split}" / "scores.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def config_purpose(name: str) -> str:
    for p in sorted((ROOT / "configs").glob("c*.yaml")):
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            continue
        if f"name: {name}\n" in text:
            notes = [l.lstrip("# ").strip() for l in text.splitlines() if l.startswith("#")]
            return " ".join(notes) or p.stem
    return "-"


def run_type(cfg: dict, tag: str) -> str:
    if tag.startswith("lr"):
        return "Learning-rate tuning"
    n = cfg.get("name", "")
    if n.startswith("smoke"):
        return "Smoke test (synthetic data)"
    cid = n.split("_")[0]
    if cid in ("c6", "c7", "c8", "c9", "c10"):
        return "Optional experiment"
    return "Core experiment" if cfg.get("seed", 1) == 1 else "Extra seed (variance)"


def architecture(cfg: dict) -> str:
    enc = cfg.get("encoder_layers", {})
    fusion = {"none": "no fusion (hands only)", "concat": "concatenation",
              "gated": "cue-gated cross-attention (proposed)"}.get(cfg.get("fusion"), cfg.get("fusion"))
    return (f"{len(cfg['streams'])} stream encoder(s) (Linear, 2x Conv1d, Transformer; hands {enc.get('M')} layers, "
            f"other cues {enc.get('other')}); fusion: {fusion}; temporal Transformer {cfg.get('temporal_layers')} "
            f"layers; Transformer decoder {cfg.get('decoder_layers')} layers; d_model {cfg.get('d_model')}, "
            f"{cfg.get('heads')} heads")


def training_state(run: Path, log: list[dict], cfg: dict, th: dict) -> tuple[str, str]:
    if (run / "DONE").exists():
        n = len(log)
        if n >= cfg.get("max_epochs", 0):
            return "Completed", f"reached the maximum of {cfg.get('max_epochs')} epochs"
        return "Completed", f"early stopping: no dev BLEU-4 gain for {cfg.get('patience')} epochs"
    files = [run / f for f in ("log.csv", "last.pt", "config.yaml") if (run / f).exists()]
    if not files:
        return "Failed", "no training files written"
    age = (time.time() - max(f.stat().st_mtime for f in files)) / 60
    mins = [r["minutes"] for r in log if "minutes" in r]
    limit = max(th["training"]["stale_minutes"], 4 * (statistics.median(mins) if mins else 0))
    if age <= limit:
        return "Running", f"in progress, last update {age:.0f} min ago"
    return "Interrupted", f"no progress for {age / 60:.1f} h and no DONE file"


def analyse_run(run: Path, th: dict, baselines: dict, vocab_size: int, counts: dict) -> tuple[dict, list[dict]]:
    cfg = yaml.safe_load((run / "config.yaml").read_text()) if (run / "config.yaml").exists() else {}
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    log = read_log(run)
    tag = run.name.split(f"_seed{cfg.get('seed', '')}_", 1)[1] if f"_seed{cfg.get('seed', '')}_" in run.name else ""
    rid = run_id_of(run)
    status, stopped = training_state(run, log, cfg, th)
    pf, ov, tr = th["performance"], th["overfitting"], th["training"]
    checks: list[dict] = []

    bleu = [r.get("dev_bleu4") for r in log]
    loss = [r.get("train_loss") for r in log]
    mins = [r.get("minutes", 0.0) for r in log]
    best_i = int(np.argmax(bleu)) if bleu else None
    dev_eval, test_eval = read_scores(run, "dev"), read_scores(run, "test")
    med = statistics.median(mins) if mins else 0.0
    paused = [int(r["epoch"]) for r, m in zip(log, mins) if med and m > tr["slow_epoch_factor"] * med]
    active_h = sum(min(m, med) if int(r["epoch"]) in paused else m for r, m in zip(log, mins)) / 60
    started = (run / "config.yaml").stat().st_mtime if (run / "config.yaml").exists() else None
    ended = (run / "DONE").stat().st_mtime if (run / "DONE").exists() else None

    # training checks
    if loss:
        finite = all(np.isfinite(loss))
        checks.append(check("Training", "TR-01", "Training loss is a finite number", f"{loss[-1]:.4f}",
                            "cross-entropy (nats/word)", status=PASS if finite else FAIL, critical=True,
                            explanation="Loss is finite in every epoch." if finite else "Loss became NaN/inf: training diverged.",
                            correction="-" if finite else "Lower the learning rate; check the input data for NaN."))
        drop = loss[0] - loss[-1]
        checks.append(check("Training", "TR-02", "Training loss decreased", f"{loss[0]:.3f} -> {loss[-1]:.3f}",
                            "cross-entropy (nats/word)", status=PASS if drop > 0 or len(loss) < 2 else FAIL,
                            explanation="The model is learning." if drop > 0 or len(loss) < 2 else "Loss did not go down.",
                            correction="-" if drop > 0 or len(loss) < 2 else "Check the learning rate and the data."))
    checks.append(check("Training", "TR-03", "Training pauses (very slow epochs)",
                        f"{len(paused)} epoch(s)" + (f": {', '.join(map(str, paused))}" if paused else ""), "epochs",
                        status=PASS if not paused else WARN,
                        explanation="No unusual pauses." if not paused else
                        f"These epochs took over {tr['slow_epoch_factor']:.0f}x the median epoch time ({med:.1f} min), "
                        "usually because the laptop slept or other programs were running. Results are not affected; "
                        "only the duration is.",
                        correction="-" if not paused else "Keep the laptop plugged in with sleep set to Never."))

    # performance checks
    dev_val = dev_eval["bleu"] if dev_eval else (bleu[best_i] if best_i is not None else None)
    dev_src = "beam search (eval_dev)" if dev_eval else "greedy decoding during training (best epoch)"
    c = range_check("Performance", "PF-01", f"Dev BLEU-4 ({dev_src})", dev_val, pf["dev_bleu4_min"],
                    pf["bleu4_suspicious_above"], pf["bleu4_warning_margin"], "BLEU points (0-100)", "Dev BLEU-4")
    if status in ("Running", "Interrupted") and not dev_eval and c["Status"] != NOT_EVAL:
        c["Status"] = NOT_EVAL
        c["Explanation"] = "Run not finished; best so far " + c["Actual Result"] + ". " + c["Explanation"]
    checks.append(c)
    dev_chrf = dev_eval["chrf"] if dev_eval else (log[best_i].get("dev_chrf") if best_i is not None else None)
    checks.append(range_check("Performance", "PF-02", f"Dev chrF ({dev_src})", dev_chrf, pf["dev_chrf_min"],
                              pf["chrf_suspicious_above"], 0, "chrF points (0-100)", "Dev chrF"))
    checks.append(range_check("Performance", "PF-03", "Test BLEU-4 (beam search)", test_eval["bleu"] if test_eval else None,
                              pf["test_bleu4_min"], pf["bleu4_suspicious_above"], pf["bleu4_warning_margin"],
                              "BLEU points (0-100)", "Test BLEU-4 (decoded once, at the end of the project)"))
    checks.append(range_check("Performance", "PF-04", "Test chrF (beam search)", test_eval["chrf"] if test_eval else None,
                              pf["test_chrf_min"], pf["chrf_suspicious_above"], 0, "chrF points (0-100)", "Test chrF"))

    is_baseline = cfg.get("streams") == ["M"] and cfg.get("fusion") == "none"
    base = baselines.get(cfg.get("seed"))
    if tag or is_baseline:
        checks.append(check("Performance", "PF-05", "Change vs C0 baseline (same seed)", "-", "BLEU points", status=NA,
                            explanation="This run is the baseline itself or a tuning run."))
    elif base is None or dev_val is None:
        checks.append(check("Performance", "PF-05", "Change vs C0 baseline (same seed)", NOT_EVAL, "BLEU points",
                            status=NOT_EVAL, explanation="No finished C0 run with the same seed yet."))
    else:
        delta = dev_val - base
        ok = delta >= -pf["max_drop_vs_baseline"]
        checks.append(check("Performance", "PF-05", "Change vs C0 baseline (same seed)", f"{delta:+.2f}", "BLEU points",
                            lo=-pf["max_drop_vs_baseline"], status=PASS if ok else WARN,
                            explanation=(f"Dev BLEU-4 {dev_val:.2f} vs C0 {base:.2f}. " +
                                         ("Improves on or matches the baseline." if delta >= 0 else
                                          "Slightly below the baseline (within the allowed drop)." if ok else
                                          "Clearly below the hands-only baseline: the added cues did not help here.")),
                            correction="-" if ok else "Report it as a finding; check the gate values and cue dropout."))

    # overfitting / convergence checks
    if len(bleu) >= 3 and best_i is not None:
        drop = bleu[best_i] - bleu[-1]
        loss_fell = loss[-1] < loss[best_i]
        of = drop > ov["dev_drop_after_best"] and loss_fell
        checks.append(check("Overfitting", "OF-01", "Dev BLEU-4 drop after the best epoch", f"{drop:.2f}",
                            "BLEU points", hi=ov["dev_drop_after_best"], status=WARN if of else PASS,
                            explanation=(f"Best {bleu[best_i]:.2f} at epoch {best_i + 1}, last {bleu[-1]:.2f} at epoch "
                                         f"{len(bleu)} while training loss went {loss[best_i]:.3f} -> {loss[-1]:.3f}. " +
                                         ("Training keeps improving but dev gets worse: signs of overfitting. "
                                          "best.pt keeps the best epoch, so results use the best model." if of
                                          else "No clear overfitting.")),
                            correction="-" if not of else "Use more dropout or cue dropout, or stop earlier (lower patience)."))
        tail = np.diff(bleu[-6:])
        sd = float(np.std(tail)) if len(tail) >= 2 else 0.0
        checks.append(check("Overfitting", "OF-02", "Dev BLEU-4 stability (last 5 epochs)", f"{sd:.2f}",
                            "BLEU points (std of epoch-to-epoch change)", hi=ov["unstable_dev_std"],
                            status=PASS if sd <= ov["unstable_dev_std"] else WARN,
                            explanation="Dev score is stable between epochs." if sd <= ov["unstable_dev_std"]
                            else "Dev score jumps a lot between epochs; single-epoch results are unreliable.",
                            correction="-" if sd <= ov["unstable_dev_std"] else "Lower the learning rate or average checkpoints."))
        still = best_i == len(bleu) - 1 and status == "Completed" and len(bleu) >= cfg.get("max_epochs", 0)
        under = dev_val is not None and dev_val < pf["dev_bleu4_min"] - pf["bleu4_warning_margin"]
        st = WARN if (still or under) and status == "Completed" else PASS
        if status != "Completed":
            st = NOT_EVAL
        checks.append(check("Overfitting", "OF-03", "Underfitting / not converged", "still improving" if still else
                            ("low score" if under else "converged"), "-", status=st,
                            explanation=("Run not finished." if status != "Completed" else
                                         "Best score in the very last epoch: the model may need more epochs." if still else
                                         "Dev score is far below the reference: the model underfits." if under else
                                         "Training stopped after the dev score stopped improving."),
                            correction="-" if st != WARN else "Raise max_epochs, or tune the learning rate."))
    else:
        checks.append(check("Overfitting", "OF-01", "Dev BLEU-4 drop after the best epoch", NOT_EVAL, "BLEU points",
                            status=NOT_EVAL, explanation="Fewer than 3 epochs logged."))
    if status != "Completed":
        for c in checks:
            if c["Check ID"] in ("OF-01", "OF-02") and c["Status"] != NOT_EVAL:
                c["Status"] = NOT_EVAL
                c["Explanation"] = "Run not finished; so far: " + c["Explanation"]
            if c["Check ID"] == "OF-03":
                c["Actual Result"] = "-"
    checks.append(check("Overfitting", "OF-04", "Training vs validation score gap", NOT_EVAL, "BLEU points", status=NOT_EVAL,
                        explanation="BLEU is not computed on the training set (it would cost an extra decoding pass); "
                                    "overfitting is judged from the dev curve against the training loss (OF-01)."))

    # model validation checks
    if tag:
        checks.append(check("Validation", "VA-01", "Dev set evaluated with beam search", "-", status=NA,
                            explanation="Tuning runs are compared on the greedy dev score logged during training."))
    else:
        has = dev_eval is not None
        checks.append(check("Validation", "VA-01", "Dev set evaluated with beam search", "Yes" if has else "No",
                            status=PASS if has else (NOT_EVAL if status != "Completed" else WARN),
                            explanation="eval_dev/scores.json exists." if has else "Not evaluated yet.",
                            correction="-" if has else f"python -m nmslt.evaluate --run {run.as_posix()} --split dev"))
    for ev, split in ((dev_eval, "dev"), (test_eval, "test")):
        if ev:
            sig_ok = "tok:13a" in ev.get("bleu_sig", "") and "nrefs:1" in ev.get("bleu_sig", "")
            checks.append(check("Validation", f"VA-02-{split}", f"Scoring setup ({split})", ev.get("bleu_sig", "-"),
                                status=PASS if sig_ok else WARN,
                                explanation="Standard sacreBLEU setup (13a tokenisation, 1 reference)." if sig_ok
                                else "Non-standard sacreBLEU signature: scores are not comparable to papers.",
                                correction="-" if sig_ok else "Use the default metrics in nmslt/metrics.py."))
    gates = (dev_eval or {}).get("gate_mean") or {}
    if not gates and log and cfg.get("fusion") == "gated":
        gates = {k[5:]: log[best_i][k] for k in log[best_i] if k.startswith("gate_")} if best_i is not None else {}
    for cue, g in sorted(gates.items()):
        sat = g < 0.02 or g > 0.98
        checks.append(check("Validation", f"VA-03-{cue}", f"Mean gate for {CUE_NAMES.get(cue, cue)}", f"{g:.3f}",
                            "0-1 (share of the cue added)", 0.0, 1.0, status=WARN if sat else PASS,
                            explanation=("Gate is stuck near 0 or 1: the model ignores this cue or always adds it fully."
                                         if sat else "Gate is in a normal range: the model uses this cue in part.")))

    # overall verdict
    def group_status(g):
        return worst([c["Status"] for c in checks if c["Check Group"] == g])

    # pauses (TR-03) are reported but do not affect the model, so they do not change the verdict
    verdict = [c for c in checks if c["Check ID"] != "TR-03"]
    fails = [c for c in verdict if c["Status"] == FAIL]
    warns = [c for c in verdict if c["Status"] == WARN]
    critical_fail = any(c["Critical (Yes/No)"] == "Yes" for c in fails)
    if status == "Failed":
        final = FAIL
    elif status in ("Running", "Interrupted"):
        final = INCOMPLETE
    elif dev_val is None:
        final = NOT_EVAL
    elif fails or critical_fail:
        final = FAIL
    elif warns:
        final = WARN
    else:
        final = PASS
    problems = [f"{c['Metric or Check']}: {c['Explanation']}" for c in fails + warns]
    problems += [f"Note - {c['Metric or Check']}: {c['Explanation']}" for c in checks
                 if c["Check ID"] == "TR-03" and c["Status"] == WARN]

    if status == "Running":
        action = "Wait for the run to finish."
    elif status == "Interrupted":
        action = "Rerun the same training command with --resume (scripts/run_core.ps1 does this automatically)."
    elif status == "Failed":
        action = "See training_errors.csv, fix the cause, then rerun."
    elif tag:
        action = "Compare with the other learning-rate runs; put the best lr in configs/base.yaml."
    elif not dev_eval:
        action = f"Evaluate on dev: python -m nmslt.evaluate --run {run.as_posix()} --split dev"
    elif fails:
        action = "Fix the failed checks before using this run."
    elif not test_eval:
        action = "Ready: include in nmslt.stats; decode the test set once at the end (scripts/run_test.ps1)."
    else:
        action = "Finished: report the test scores."
    ready = "Yes" if status == "Completed" and final in (PASS, WARN) and not tag else \
        ("No - tuning run, only used to choose the learning rate" if tag else "No")

    dims = {s: stream_dim(s) for s in cfg.get("streams", [])}
    sub = (test_eval or {})
    row = {
        "Training Run ID": rid, "Run Folder": run.relative_to(ROOT).as_posix() if run.is_relative_to(ROOT) else run.as_posix(),
        "Run Type": run_type(cfg, tag), "Training Purpose": (f"Learning-rate tuning of the C0 baseline on dev (lr = {cfg.get('lr')})"
                                                              if tag else config_purpose(cfg.get("name", ""))),
        "Training Start": local_time(started), "Training End": local_time(ended) if ended else "-",
        "Training Duration (hours, wall clock incl. pauses)": num(sum(mins) / 60) if mins else NOT_EVAL,
        "Active Training Time (hours, pauses excluded)": num(active_h) if mins else NOT_EVAL,
        "Training Status": status, "Why Training Stopped": stopped,
        "Epochs Completed": len(log), "Maximum Epochs": cfg.get("max_epochs", "-"),
        "Best Epoch": best_i + 1 if best_i is not None else NOT_EVAL,
        "Dataset Name": DATASET, "Dataset Version": DATASET_VERSION, "Dataset Path (video frames)": DATASET_PATH,
        "Processed Data Path (landmark features)": "data/cache",
        "Training Samples (videos)": meta.get("train_videos", counts.get("train")),
        "Validation Samples (dev videos)": meta.get("dev_videos", counts.get("dev")),
        "Test Samples (videos)": counts.get("test"),
        "Split Ratio train / dev / test (%)": " / ".join(f"{100 * counts[s] / max(sum(counts.values()), 1):.1f}" for s in SPLITS),
        "Task Type": "Sequence-to-sequence translation: sign language landmarks -> German sentence",
        "Classification or Regression Metrics": f"{NA} - translation task, see metric_dictionary.csv",
        "Model Name": cfg.get("name", "-"), "Architecture": architecture(cfg) if cfg else "-",
        "Input Cue Streams": " + ".join(f"{s} ({CUE_NAMES.get(s, s)})" for s in cfg.get("streams", [])),
        "Fusion Method": cfg.get("fusion", "-"),
        "Input Features per Frame (number)": sum(dims.values()) if dims else "-",
        "Output Vocabulary Size (words; replaces number of classes)": vocab_size,
        "Model Parameters (millions)": num(meta["parameters"] / 1e6) if meta.get("parameters") else NOT_EVAL,
        "Model Version (code fingerprint)": meta.get("code_version", "not recorded (run started before tracking)"),
        "PyTorch Version": meta.get("torch", "-"), "Device": meta.get("device", "-"),
        "Batch Size (videos)": cfg.get("batch_size", "-"), "Learning Rate": cfg.get("lr", "-"),
        "Warm-up Steps": cfg.get("warmup_steps", "-"),
        "Optimizer": f"AdamW (weight decay {cfg.get('weight_decay')}), warm-up then inverse-square-root decay",
        "Loss Function": f"Cross-entropy with label smoothing {cfg.get('label_smoothing')}",
        "Dropout": cfg.get("dropout", "-"), "Cue Dropout": cfg.get("cue_dropout", "-"),
        "Random Seed": cfg.get("seed", "-"), "Beam Size": cfg.get("beam_size", "-"),
        "Final Training Loss (nats per word)": num(loss[-1], 4) if loss else NOT_EVAL,
        "Best Dev BLEU-4 during Training (greedy, 0-100)": num(bleu[best_i]) if best_i is not None else NOT_EVAL,
        "Dev chrF at Best Epoch (greedy, 0-100)": num(log[best_i].get("dev_chrf")) if best_i is not None else NOT_EVAL,
        "Last-Epoch Dev BLEU-4 (greedy, 0-100)": num(bleu[-1]) if bleu else NOT_EVAL,
        "Dev BLEU-4 (beam search, 0-100)": num(dev_eval["bleu"]) if dev_eval else NOT_EVAL,
        "Dev chrF (beam search, 0-100)": num(dev_eval["chrf"]) if dev_eval else NOT_EVAL,
        "Test BLEU-4 (beam search, 0-100)": num(test_eval["bleu"]) if test_eval else NOT_EVAL,
        "Test chrF (beam search, 0-100)": num(test_eval["chrf"]) if test_eval else NOT_EVAL,
        "Test BLEU-4 Negation Sentences (0-100)": num(sub["subset_negation"]["bleu"]) if "subset_negation" in sub else NOT_EVAL,
        "Test BLEU-4 Number Sentences (0-100)": num(sub["subset_numeral"]["bleu"]) if "subset_numeral" in sub else NOT_EVAL,
        "Mean Gate Upper Face (0-1)": num(gates["U"], 3) if "U" in gates else NA if cfg.get("fusion") != "gated" or "U" not in cfg.get("streams", []) else NOT_EVAL,
        "Mean Gate Mouth (0-1)": num(gates["O"], 3) if "O" in gates else NA if cfg.get("fusion") != "gated" or "O" not in cfg.get("streams", []) else NOT_EVAL,
        "Mean Gate Head Pose (0-1)": num(gates["H"], 3) if "H" in gates else NA if cfg.get("fusion") != "gated" or "H" not in cfg.get("streams", []) else NOT_EVAL,
    }
    for prefix, cid in (("Dev BLEU-4", "PF-01"), ("Dev chrF", "PF-02"), ("Test BLEU-4", "PF-03")):
        c = next(c for c in checks if c["Check ID"] == cid)
        row[f"{prefix} Checked Value (0-100)"] = c["Actual Result"]
        row[f"{prefix} Expected Minimum"] = c["Expected Minimum"]
        row[f"{prefix} Expected Maximum"] = c["Expected Maximum"]
        row[f"{prefix} Within Range (Yes/No)"] = c["Within Expected Range (Yes/No)"]
        row[f"{prefix} Check Status"] = c["Status"]
        row[f"{prefix} Check Explanation"] = c["Explanation"]
    pf5 = next(c for c in checks if c["Check ID"] == "PF-05")
    row["Change vs C0 Baseline (dev BLEU-4 points)"] = pf5["Actual Result"]
    row["Change vs C0 Baseline Status"] = pf5["Status"]
    of1 = next(c for c in checks if c["Check ID"] == "OF-01")
    row.update({
        "Overall Training Status": status, "Model Validation Status": group_status("Validation"),
        "Performance Status": group_status("Performance"), "Overfitting Status": group_status("Overfitting"),
        "Overfitting Explanation": of1["Explanation"], "Final Result": final,
        "Number of Failed Checks": len(fails), "Number of Warning Checks": len(warns),
        "Main Problems Identified": " | ".join(problems[:4]) if problems else "None",
        "Recommended Next Action": action, "Ready for Further Evaluation (Yes/No)": ready,
        "Detail Files": f"{run.relative_to(ROOT).as_posix() if run.is_relative_to(ROOT) else run.as_posix()}/log.csv; "
                        "results/metric_checks.csv; results/data_quality_checks.csv",
    })
    for c in checks:
        c["Training Run ID"], c["Run Folder"] = rid, row["Run Folder"]
    return row, checks


MASTER_COLUMNS = [
    "Training Run ID", "Run Folder", "Run Type", "Training Purpose", "Record Created", "Record Last Updated",
    "Training Start", "Training End", "Training Duration (hours, wall clock incl. pauses)",
    "Active Training Time (hours, pauses excluded)", "Training Status", "Why Training Stopped", "Epochs Completed",
    "Maximum Epochs", "Best Epoch", "Dataset Name", "Dataset Version", "Dataset Path (video frames)",
    "Processed Data Path (landmark features)", "Training Samples (videos)", "Validation Samples (dev videos)",
    "Test Samples (videos)", "Split Ratio train / dev / test (%)", "Task Type", "Classification or Regression Metrics",
    "Model Name", "Architecture", "Input Cue Streams", "Fusion Method", "Input Features per Frame (number)",
    "Output Vocabulary Size (words; replaces number of classes)", "Model Parameters (millions)",
    "Model Version (code fingerprint)", "PyTorch Version", "Device", "Batch Size (videos)", "Learning Rate",
    "Warm-up Steps", "Optimizer", "Loss Function", "Dropout", "Cue Dropout", "Random Seed", "Beam Size",
    "Final Training Loss (nats per word)", "Best Dev BLEU-4 during Training (greedy, 0-100)",
    "Dev chrF at Best Epoch (greedy, 0-100)", "Last-Epoch Dev BLEU-4 (greedy, 0-100)",
    "Dev BLEU-4 (beam search, 0-100)", "Dev chrF (beam search, 0-100)", "Test BLEU-4 (beam search, 0-100)",
    "Test chrF (beam search, 0-100)", "Test BLEU-4 Negation Sentences (0-100)", "Test BLEU-4 Number Sentences (0-100)",
    "Mean Gate Upper Face (0-1)", "Mean Gate Mouth (0-1)", "Mean Gate Head Pose (0-1)",
    *[f"{p} {s}" for p in ("Dev BLEU-4", "Dev chrF", "Test BLEU-4")
      for s in ("Checked Value (0-100)", "Expected Minimum", "Expected Maximum", "Within Range (Yes/No)",
                "Check Status", "Check Explanation")],
    "Change vs C0 Baseline (dev BLEU-4 points)", "Change vs C0 Baseline Status",
    "Overall Training Status", "Data Quality Status", "Model Validation Status", "Performance Status",
    "Overfitting Status", "Overfitting Explanation", "Final Result", "Number of Failed Checks",
    "Number of Warning Checks", "Main Problems Identified", "Recommended Next Action",
    "Ready for Further Evaluation (Yes/No)", "Related Errors (see training_errors.csv)", "Detail Files", "Notes",
]


def failed_attempt_rows(errors: list[dict], known_ids: set[str]) -> list[dict]:
    """Runs that crashed and whose folder no longer exists still get a row, from the error log."""
    rows = {}
    for e in errors:
        rid = e.get("Training Run ID", "-")
        if rid in ("-", "") or rid in known_ids or e.get("Effect on the Run") != "Failed":
            continue
        rows[rid] = {c: "-" for c in MASTER_COLUMNS} | {
            "Training Run ID": rid, "Run Folder": e.get("Run Folder", "-") + " (deleted after the failure)",
            "Run Type": "Failed attempt", "Training Start": e.get("Date and Time", "-"),
            "Training Status": "Failed", "Overall Training Status": "Failed",
            "Why Training Stopped": f"{e.get('Error Type')}: {e.get('Error Message')}",
            "Dataset Name": DATASET, "Final Result": FAIL, "Number of Failed Checks": 1, "Number of Warning Checks": 0,
            "Main Problems Identified": e.get("Possible Reason", "-"),
            "Recommended Next Action": e.get("Suggested Solution", "-"),
            "Ready for Further Evaluation (Yes/No)": "No",
            "Data Quality Status": "-", "Model Validation Status": NOT_EVAL, "Performance Status": NOT_EVAL,
            "Overfitting Status": NOT_EVAL, "Notes": "No metrics: the run failed before finishing an epoch."}
    return list(rows.values())


def update_errors(errors: list[dict], rows: list[dict]) -> list[dict]:
    """Add an entry for newly interrupted runs; mark errors resolved once their run completes."""
    by_id = {r["Training Run ID"]: r for r in rows}
    for e in errors:
        r = by_id.get(e.get("Training Run ID"))
        if r and e.get("Resolved (Yes/No)") == "No" and r["Training Status"] == "Completed":
            e["Resolved (Yes/No)"] = "Yes"
            e["Resolution Details"] = f"The run was resumed and completed ({r['Training End']})."
    for r in rows:
        if r["Training Status"] != "Interrupted":
            continue
        if any(e.get("Training Run ID") == r["Training Run ID"] and e.get("Error Type") == "Interrupted"
               and e.get("Resolved (Yes/No)") == "No" for e in errors):
            continue
        errors.append({"Error ID": next_error_id(errors), "Date and Time": now_str(),
                       "Training Run ID": r["Training Run ID"], "Run Folder": r["Run Folder"], "Stage": "training",
                       "Error Type": "Interrupted", "Error Message": r["Why Training Stopped"],
                       "Where It Occurred": "training loop (detected by nmslt.report)",
                       "Possible Reason": "The process was closed, crashed without a message, or the laptop shut down.",
                       "Suggested Solution": "Rerun the same command with --resume.", "Resolved (Yes/No)": "No",
                       "Resolution Details": "-", "Effect on the Run": "Interrupted"})
    return errors


def build(recheck_data: bool = False, verbose: bool = True, data: Path = ROOT / "data", runs: Path = ROOT / "runs") -> None:
    th = yaml.safe_load(THRESHOLDS.read_text(encoding="utf-8"))
    dq = load_data_quality(data, th, recheck_data)
    dq_status = worst([r["Status"] for r in dq])
    dq_critical = [r for r in dq if r["Status"] == FAIL and r["Critical (Yes/No)"] == "Yes"]
    counts = {s: len(read_text(data, s)) for s in SPLITS}
    vocab_p = data / "text" / "vocab.json"
    vocab_size = len(json.loads(vocab_p.read_text(encoding="utf-8"))) if vocab_p.exists() else NOT_EVAL

    run_dirs = sorted([p for p in runs.glob("*_seed*") if p.is_dir()], key=lambda p: p.stat().st_mtime) if runs.exists() else []
    baselines = {}
    for p in run_dirs:
        cfg = yaml.safe_load((p / "config.yaml").read_text()) if (p / "config.yaml").exists() else {}
        if cfg.get("streams") == ["M"] and cfg.get("fusion") == "none" and "_lr" not in p.name and (p / "DONE").exists():
            s = read_scores(p, "dev")
            log = read_log(p)
            baselines[cfg.get("seed")] = s["bleu"] if s else max((r.get("dev_bleu4", 0) for r in log), default=None)

    rows, checks = [], []
    for p in run_dirs:
        row, ch = analyse_run(p, th, baselines, vocab_size, counts)
        rows.append(row)
        checks += ch

    # seed variability per configuration
    by_cfg: dict[str, list] = {}
    for r in rows:
        if r["Run Type"] in ("Core experiment", "Extra seed (variance)") and r["Training Status"] == "Completed":
            v = r["Dev BLEU-4 (beam search, 0-100)"]
            v = r["Best Dev BLEU-4 during Training (greedy, 0-100)"] if v == NOT_EVAL else v
            by_cfg.setdefault(r["Model Name"], []).append(float(v))
    for r in rows:
        vals = by_cfg.get(r["Model Name"], [])
        note = []
        if len(vals) >= 2 and r["Run Type"] in ("Core experiment", "Extra seed (variance)"):
            sd = statistics.stdev(vals)
            st = PASS if sd <= th["overfitting"]["max_seed_std"] else WARN
            checks.append(check("Overfitting", "OF-05", "Dev BLEU-4 spread across seeds", f"{sd:.2f}", "BLEU points (std)",
                                hi=th["overfitting"]["max_seed_std"], status=st,
                                explanation=f"{len(vals)} seeds: {', '.join(f'{v:.2f}' for v in vals)}. " +
                                ("Results are stable across seeds." if st == PASS else
                                 "Results depend strongly on the seed; compare configurations by their mean over seeds."),
                                correction="-" if st == PASS else "Run more seeds before drawing conclusions.") |
                          {"Training Run ID": r["Training Run ID"], "Run Folder": r["Run Folder"]})
            if st == WARN:
                r["Number of Warning Checks"] += 1
                if r["Final Result"] == PASS:
                    r["Final Result"] = WARN
                note.append(f"seed spread {sd:.2f} BLEU")
        r["Data Quality Status"] = dq_status
        if dq_critical and r["Final Result"] in (PASS, WARN):
            r["Final Result"] = FAIL
            r["Main Problems Identified"] = "Critical data-quality check failed: " + ", ".join(
                c["Check Name"] for c in dq_critical) + " | " + r["Main Problems Identified"]
        r["Notes"] = "; ".join(note) if note else "-"

    errors = update_errors(load_errors(), rows)
    rows += failed_attempt_rows(errors, {r["Training Run ID"] for r in rows})
    for r in rows:
        ids = [e["Error ID"] for e in errors if e.get("Training Run ID") == r["Training Run ID"]]
        r["Related Errors (see training_errors.csv)"] = ", ".join(ids) if ids else "None"

    old = {r["Training Run ID"]: r for r in read_csv(MASTER)}
    stamp = now_str()
    for r in rows:
        prev = old.pop(r["Training Run ID"], None)
        r["Record Created"] = prev["Record Created"] if prev else stamp
        changed = prev is None or any(str(prev.get(k, "")) != str(r.get(k, "")) for k in MASTER_COLUMNS
                                      if k not in ("Record Created", "Record Last Updated"))
        r["Record Last Updated"] = stamp if changed else prev["Record Last Updated"]
    for prev in old.values():
        if "folder no longer present" not in prev.get("Notes", ""):
            prev["Notes"] = (prev.get("Notes", "-") + f"; run folder no longer present ({stamp}), row kept").lstrip("-; ")
        rows.append(prev)

    write_csv(MASTER, MASTER_COLUMNS, rows)
    write_csv(CHECKS, CHECK_COLUMNS, checks)
    save_errors(errors)
    write_dictionary()
    write_summary(rows, dq, errors, th)
    if verbose:
        print(f"[report] {len(rows)} runs -> {MASTER.relative_to(ROOT)}")
        for r in rows:
            print(f"  {r['Training Run ID']:<45} {r['Training Status']:<12} final: {r['Final Result']}")
        print(f"[report] data quality: {dq_status}; errors logged: {len(errors)}")


# documentation files
def write_summary(rows: list[dict], dq: list[dict], errors: list[dict], th: dict) -> None:
    L = [f"TRAINING SUMMARY - generated {now_str()} by python -m nmslt.report", "=" * 78, "",
         f"Dataset: {DATASET}, {DATASET_VERSION}.",
         "Task: translate sign language videos (as MediaPipe landmarks) into German sentences.",
         "Main metric: BLEU-4 (0-100, higher is better); also chrF (0-100). Classification and regression",
         "metrics (accuracy, F1, MAE, ...) do not apply to translation.", "",
         f"Expected dev BLEU-4: at least {th['performance']['dev_bleu4_min']} (first published gloss-free result); "
         f"above {th['performance']['bleu4_suspicious_above']} is suspicious.", "",
         "RUNS", "-" * 78]
    for r in rows:
        L.append(f"* {r['Training Run ID']}  [{r['Run Type']}]")
        L.append(f"    purpose : {r['Training Purpose']}")
        L.append(f"    status  : {r['Training Status']} ({r['Why Training Stopped']}); "
                 f"{r['Epochs Completed']} epochs, best epoch {r['Best Epoch']}")
        if r["Training Status"] != "Failed":
            L.append(f"    dev     : BLEU-4 {r['Dev BLEU-4 Checked Value (0-100)']} -> {r['Dev BLEU-4 Check Status']} "
                     f"({r['Dev BLEU-4 Check Explanation']})")
            L.append(f"    test    : BLEU-4 {r['Test BLEU-4 (beam search, 0-100)']}")
            L.append(f"    overfit : {r['Overfitting Status']} - {r['Overfitting Explanation']}")
        L.append(f"    RESULT  : {r['Final Result']}  ({r['Number of Failed Checks']} failed, "
                 f"{r['Number of Warning Checks']} warning checks)")
        if r["Main Problems Identified"] not in ("None", "-"):
            L.append(f"    problems: {r['Main Problems Identified']}")
        L.append(f"    next    : {r['Recommended Next Action']}")
        L.append("")
    tuning = [r for r in rows if r["Run Type"] == "Learning-rate tuning" and r["Training Status"] == "Completed"]
    if tuning:
        best = max(tuning, key=lambda r: float(r["Best Dev BLEU-4 during Training (greedy, 0-100)"]))
        L += [f"Best learning rate so far: {best['Learning Rate']} (dev BLEU-4 "
              f"{best['Best Dev BLEU-4 during Training (greedy, 0-100)']}, greedy).", ""]
    L += ["DATA QUALITY", "-" * 78]
    for d in dq:
        L.append(f"  {d['Status']:<14} {d['Check Name']}: {d['Actual Finding']}")
    L += ["", "ERRORS AND INTERRUPTIONS", "-" * 78]
    for e in errors:
        L.append(f"  {e['Error ID']} {e['Date and Time']} [{e['Stage']}] {e['Error Type']} - "
                 f"resolved: {e['Resolved (Yes/No)']}. {e['Resolution Details']}")
    if not errors:
        L.append("  none")
    L += ["", "STATUS MEANINGS", "-" * 78,
          "  PASS = all required checks passed; WARNING = needs attention; FAIL = a requirement failed;",
          "  INCOMPLETE = training or evaluation not finished; NOT EVALUATED = no valid result yet;",
          "  NOT APPLICABLE = the check does not apply to this run.",
          "  Column meanings: results/metric_dictionary.csv."]
    SUMMARY.write_text("\n".join(L) + "\n", encoding="utf-8")


DICT_ROWS = [
    # (name, group, meaning, unit/format, expected range or values)
    ("Training Run ID", "Identity", "Unique ID: run folder name @ start time (YYYYMMDD-HHMM).", "text", "unique"),
    ("Run Folder", "Identity", "Folder with checkpoints and logs of the run.", "path", "-"),
    ("Run Type", "Identity", "Learning-rate tuning, core experiment, extra seed, optional experiment or failed attempt.", "text", "-"),
    ("Training Purpose", "Identity", "What question the run answers (from the config file comment).", "text", "-"),
    ("Record Created", "Identity", "When this row was first written.", "YYYY-MM-DD HH:MM (local time)", "-"),
    ("Record Last Updated", "Identity", "When anything in this row last changed.", "YYYY-MM-DD HH:MM (local time)", "-"),
    ("Training Start", "Training", "Start of the run.", "YYYY-MM-DD HH:MM (local time)", "-"),
    ("Training End", "Training", "When the run wrote its DONE file; '-' if not finished.", "YYYY-MM-DD HH:MM (local time)", "-"),
    ("Training Duration (hours, wall clock incl. pauses)", "Training", "Sum of all epoch times, including pauses such as laptop sleep.", "hours, 2 decimals", ">= 0"),
    ("Active Training Time (hours, pauses excluded)", "Training", "Same, with paused epochs counted at the median epoch time.", "hours, 2 decimals", ">= 0"),
    ("Training Status", "Training", "Completed (DONE file), Running, Interrupted (no progress, no DONE) or Failed.", "text", "Completed / Running / Interrupted / Failed"),
    ("Why Training Stopped", "Training", "Early stopping, maximum epochs, still running, or the error.", "text", "-"),
    ("Epochs Completed", "Training", "Number of finished epochs (rows in log.csv).", "count", "1 to Maximum Epochs"),
    ("Maximum Epochs", "Training", "Upper limit of epochs (max_epochs).", "count", "-"),
    ("Best Epoch", "Training", "Epoch with the highest dev BLEU-4; best.pt holds this model.", "epoch number", "-"),
    ("Dataset Name", "Dataset", "Dataset used.", "text", "-"),
    ("Dataset Version", "Dataset", "Release of the dataset and split.", "text", "-"),
    ("Dataset Path (video frames)", "Dataset", "Folder with the original video frames.", "path", "-"),
    ("Processed Data Path (landmark features)", "Dataset", "Folder with the landmark streams the model reads.", "path", "-"),
    ("Training Samples (videos)", "Dataset", "Videos (each with one German sentence) used for training.", "count", "7096"),
    ("Validation Samples (dev videos)", "Dataset", "Videos used to choose the best epoch and settings.", "count", "519"),
    ("Test Samples (videos)", "Dataset", "Held-out videos, decoded once at the end.", "count", "642"),
    ("Split Ratio train / dev / test (%)", "Dataset", "Share of videos per split (official split, not chosen by us).", "percent, 1 decimal", "about 85.9 / 6.3 / 7.8"),
    ("Task Type", "Model", "What the model does.", "text", "-"),
    ("Classification or Regression Metrics", "Model", "Accuracy, precision, recall, F1, AUC, confusion matrix, MAE, RMSE, R2 are NOT APPLICABLE: the output is a sentence, not a class or a number.", "text", "NOT APPLICABLE"),
    ("Model Name", "Model", "Configuration name (c0 ... c10).", "text", "-"),
    ("Architecture", "Model", "Short description of the network.", "text", "-"),
    ("Input Cue Streams", "Model", "Which body parts the model sees: M hands+arms, U upper face, O mouth, H head pose, F face without head-pose removal.", "text", "-"),
    ("Fusion Method", "Model", "How streams are combined: none (hands only), concat, gated (proposed).", "text", "none / concat / gated"),
    ("Input Features per Frame (number)", "Model", "Numbers per video frame (positions + velocities of all streams); replaces 'number of features'.", "count", "-"),
    ("Output Vocabulary Size (words; replaces number of classes)", "Model", "Words the decoder can output (train words + 4 special tokens).", "count", "-"),
    ("Model Parameters (millions)", "Model", "Trainable weights.", "millions, 2 decimals", "-"),
    ("Model Version (code fingerprint)", "Model", "Hash of the model/data/training code when the run started; same value = same code.", "10 hex characters", "-"),
    ("PyTorch Version", "Model", "Library version used.", "text", "-"),
    ("Device", "Model", "cpu or cuda (GPU).", "text", "-"),
    ("Batch Size (videos)", "Settings", "Videos per training step.", "count", "-"),
    ("Learning Rate", "Settings", "Peak learning rate after warm-up.", "number", "-"),
    ("Warm-up Steps", "Settings", "Steps of linearly increasing learning rate.", "count", "-"),
    ("Optimizer", "Settings", "Optimisation algorithm and schedule.", "text", "-"),
    ("Loss Function", "Settings", "Training objective.", "text", "-"),
    ("Dropout", "Settings", "Dropout rate inside the network.", "0-1", "-"),
    ("Cue Dropout", "Settings", "Chance of switching off each non-manual stream per training sample.", "0-1", "-"),
    ("Random Seed", "Settings", "Seed for repeatable results.", "integer", "-"),
    ("Beam Size", "Settings", "Beam width for the final (beam search) decoding.", "integer", "-"),
    ("Final Training Loss (nats per word)", "Results", "Label-smoothed cross-entropy on training data in the last epoch; lower is better.", "4 decimals", "finite, decreasing"),
    ("Best Dev BLEU-4 during Training (greedy, 0-100)", "Results", "Highest dev BLEU-4 over epochs, quick greedy decoding.", "BLEU points, 2 decimals", "see thresholds"),
    ("Dev chrF at Best Epoch (greedy, 0-100)", "Results", "chrF at that epoch.", "chrF points, 2 decimals", "-"),
    ("Last-Epoch Dev BLEU-4 (greedy, 0-100)", "Results", "Dev BLEU-4 in the last epoch (to see overfitting).", "BLEU points, 2 decimals", "-"),
    ("Dev BLEU-4 (beam search, 0-100)", "Results", "Final dev score with beam search (nmslt.evaluate).", "BLEU points, 2 decimals", "see thresholds"),
    ("Dev chrF (beam search, 0-100)", "Results", "Final dev chrF.", "chrF points, 2 decimals", "-"),
    ("Test BLEU-4 (beam search, 0-100)", "Results", "Test score, decoded once at the end.", "BLEU points, 2 decimals", "see thresholds"),
    ("Test chrF (beam search, 0-100)", "Results", "Test chrF.", "chrF points, 2 decimals", "-"),
    ("Test BLEU-4 Negation Sentences (0-100)", "Results", "Test BLEU-4 on sentences with a negation word (frozen subset).", "BLEU points", "-"),
    ("Test BLEU-4 Number Sentences (0-100)", "Results", "Test BLEU-4 on sentences with a number (frozen subset).", "BLEU points", "-"),
    ("Mean Gate Upper Face (0-1)", "Results", "How much of the upper-face information the gated model adds on average (0 = none, 1 = all).", "3 decimals", "0-1"),
    ("Mean Gate Mouth (0-1)", "Results", "Same for the mouth.", "3 decimals", "0-1"),
    ("Mean Gate Head Pose (0-1)", "Results", "Same for head pose.", "3 decimals", "0-1"),
    ("... Checked Value (0-100)", "Range check", "The value that was range-checked (Dev BLEU-4 uses beam search if available, otherwise the best greedy score).", "points", "-"),
    ("... Expected Minimum", "Range check", "Lowest acceptable value from configs/report_thresholds.yaml ('-' = none configured).", "points", "-"),
    ("... Expected Maximum", "Range check", "Above this the result is suspicious (possible leakage or scoring bug).", "points", "-"),
    ("... Within Range (Yes/No)", "Range check", "Yes if minimum <= value <= maximum.", "Yes / No / -", "-"),
    ("... Check Status", "Range check", "PASS inside the range; WARNING slightly below the minimum or above the maximum; FAIL far below the minimum; NOT APPLICABLE if no range is configured.", "status", "-"),
    ("... Check Explanation", "Range check", "Why the status was given.", "text", "-"),
    ("Change vs C0 Baseline (dev BLEU-4 points)", "Range check", "Dev BLEU-4 minus the hands-only C0 run with the same seed.", "BLEU points, signed", ">= -max_drop_vs_baseline"),
    ("Change vs C0 Baseline Status", "Range check", "WARNING if clearly below C0 (a valid research result, not an error).", "status", "-"),
    ("Overall Training Status", "Verdict", "Same as Training Status.", "text", "-"),
    ("Data Quality Status", "Verdict", "Worst status in data_quality_checks.csv (same for every run on this data).", "status", "-"),
    ("Model Validation Status", "Verdict", "Worst status of the validation checks (dev evaluated, scoring setup, gates).", "status", "-"),
    ("Performance Status", "Verdict", "Worst status of the performance checks (BLEU-4/chrF ranges, change vs C0).", "status", "-"),
    ("Overfitting Status", "Verdict", "Worst status of the overfitting, stability and convergence checks.", "status", "-"),
    ("Overfitting Explanation", "Verdict", "Dev curve vs training loss in words.", "text", "-"),
    ("Final Result", "Verdict", "FAIL if any check failed or a critical data check failed; INCOMPLETE if not finished; NOT EVALUATED without a dev score; WARNING if any warning; else PASS. Data-quality warnings are shown in Data Quality Status, and training pauses (check TR-03) under Main Problems, but neither lowers the Final Result because they do not change the model.", "status", "-"),
    ("Number of Failed Checks", "Verdict", "Run checks with status FAIL (see metric_checks.csv).", "count", "0"),
    ("Number of Warning Checks", "Verdict", "Run checks with status WARNING.", "count", "-"),
    ("Main Problems Identified", "Verdict", "Failed and warning checks in words.", "text", "-"),
    ("Recommended Next Action", "Verdict", "What to do next with this run.", "text", "-"),
    ("Ready for Further Evaluation (Yes/No)", "Verdict", "Yes if completed without failed checks (tuning runs: No by design).", "Yes / No", "-"),
    ("Related Errors (see training_errors.csv)", "Verdict", "Error IDs belonging to this run.", "IDs", "-"),
    ("Detail Files", "Verdict", "Where the details are.", "paths", "-"),
    ("Notes", "Verdict", "Anything unusual (e.g. seed spread, deleted folder).", "text", "-"),
    # statuses and abbreviations
    ("PASS", "Status", "All required checks passed.", "-", "-"),
    ("FAIL", "Status", "One or more requirements failed.", "-", "-"),
    ("WARNING", "Status", "Needs attention or further investigation.", "-", "-"),
    ("INCOMPLETE", "Status", "Training or evaluation did not finish.", "-", "-"),
    ("NOT EVALUATED", "Status", "No valid result available (yet); never filled with an assumed value.", "-", "-"),
    ("NOT APPLICABLE", "Status", "The check or metric does not apply to this run or task.", "-", "-"),
    ("BLEU-4", "Abbreviation", "Bilingual Evaluation Understudy: overlap of 1- to 4-word sequences with the reference sentence (sacreBLEU, corpus level).", "0-100", "higher is better"),
    ("chrF", "Abbreviation", "Character n-gram F-score (6-grams, beta 2); kinder to small spelling differences.", "0-100", "higher is better"),
    ("greedy / beam search", "Abbreviation", "Greedy picks the most likely word each step (fast, used during training); beam search keeps the best few sentences (final scores).", "-", "-"),
    ("dev / test", "Abbreviation", "dev = validation set for choosing settings; test = held-out set used once at the end.", "-", "-"),
    ("C0-C10", "Abbreviation", "Configurations: C0 hands only, C1-C3 hands + one face cue (gated), C4 all cues concatenated, C5 all cues gated (proposed), C6-C10 optional.", "-", "-"),
    ("M / U / O / H / F", "Abbreviation", "Cue streams: hands+arms, upper face, mouth, head pose, face without head-pose removal.", "-", "-"),
    ("nats per word", "Abbreviation", "Unit of the cross-entropy loss (natural logarithm).", "-", "-"),
    # metrics that do not apply
    ("Accuracy / Precision / Recall / F1 / Specificity / Sensitivity / AUC-ROC / Confusion matrix", "Not applicable", "Classification metrics; the model outputs whole sentences, so there are no classes, true/false positives or ROC curves. BLEU-4 and chrF are the standard translation metrics.", "-", "NOT APPLICABLE"),
    ("MAE / MSE / RMSE / R2", "Not applicable", "Regression metrics; the model does not predict a number.", "-", "NOT APPLICABLE"),
    ("Training accuracy / train-validation gap", "Not applicable", "Not computed: BLEU on the training set would need an extra decoding pass; overfitting is judged from the dev curve against the training loss (check OF-01).", "-", "NOT EVALUATED"),
    # other files
    ("metric_checks.csv", "File", "One row per check per run: actual value, expected min/max, within range, status, explanation, correction.", "-", "-"),
    ("data_quality_checks.csv", "File", "Checks on the processed dataset (missing/invalid values, duplicates, leakage, detection rates, scaling, outliers).", "-", "-"),
    ("training_errors.csv", "File", "Every error and interruption with cause, solution and whether it was resolved. Rows are only added or marked resolved.", "-", "-"),
    ("training_summary.txt", "File", "The same information in plain sentences.", "-", "-"),
    ("configs/report_thresholds.yaml", "File", "All expected ranges and limits, with their sources.", "-", "-"),
]


def write_dictionary() -> None:
    names = {r[0] for r in DICT_ROWS}
    missing = [c for c in MASTER_COLUMNS if c not in names and not any(c.endswith(r[0][4:]) for r in DICT_ROWS if r[0].startswith("... "))]
    if missing:
        raise RuntimeError(f"metric dictionary has no entry for: {missing}")
    cols = ["Column, Metric or Term", "Group", "Meaning", "Unit / Format", "Expected Range or Values"]
    write_csv(DICTIONARY, cols, [dict(zip(cols, r)) for r in DICT_ROWS])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recheck_data", action="store_true", help="re-scan data/cache even if it did not change")
    args = ap.parse_args(argv)
    build(recheck_data=args.recheck_data)


if __name__ == "__main__":
    main()
