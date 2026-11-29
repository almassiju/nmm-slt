"""End-to-end smoke test on synthetic data (about 3-10 minutes on a laptop CPU).

Runs every pipeline step except MediaPipe extraction:
  synthetic raw landmarks -> text/vocab/subsets -> partition -> train C0 and C5
  -> evaluate dev + test -> stats + significance -> demo figure

  python scripts/smoke_test.py
If it ends with "SMOKE TEST PASSED", your environment is ready for the real data.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, RUNS, RES = "data_synth", "runs_synth", "results_synth"


def run(*args):
    cmd = [sys.executable, *args]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    for d in (DATA, RUNS, RES):
        shutil.rmtree(ROOT / d, ignore_errors=True)
    run("scripts/make_synthetic.py", "--out", DATA)
    run("-m", "nmslt.text", "--annotations", f"{DATA}/annotations", "--out", DATA)
    run("-m", "nmslt.partition", "--data", DATA)
    # tiny C0 (manual only) and C5 (all cues, gated) with the smoke settings
    smoke = ROOT / "configs" / "smoke.yaml"
    c0 = ROOT / "configs" / "_smoke_c0.yaml"
    c0.write_text(smoke.read_text().replace("name: smoke_c5", "name: smoke_c0")
                  .replace("streams: [M, U, O, H]", "streams: [M]").replace("fusion: gated", "fusion: none"))
    try:
        for cfg in ("configs/_smoke_c0.yaml", "configs/smoke.yaml"):
            run("-m", "nmslt.train", "--config", cfg, "--seed", "1", "--data", DATA, "--runs", RUNS)
        # resume test: one more epoch from the saved checkpoint
        run("-m", "nmslt.train", "--config", "configs/smoke.yaml", "--seed", "1", "--data", DATA,
            "--runs", RUNS, "--resume", "--max_epochs", "4")
        for r in ("smoke_c0_seed1", "smoke_c5_seed1"):
            for split in ("dev", "test"):
                run("-m", "nmslt.evaluate", "--run", f"{RUNS}/{r}", "--split", split, "--data", DATA, "--beam", "2")
        run("-m", "nmslt.stats", "--runs", RUNS, "--split", "test", "--baseline", "smoke_c0",
            "--n_boot", "200", "--out", RES)
        run("-m", "nmslt.demo", "--run", f"{RUNS}/smoke_c5_seed1", "--compare", f"{RUNS}/smoke_c0_seed1",
            "--data", DATA, "--random", "1", "--beam", "2", "--out", f"{RES}/demo")
    finally:
        c0.unlink(missing_ok=True)
    print("\nSMOKE TEST PASSED - the pipeline runs end to end on this machine.")
    print(f"(synthetic outputs in {DATA}/, {RUNS}/, {RES}/ can be deleted)")


if __name__ == "__main__":
    main()
