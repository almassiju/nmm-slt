"""Controlled sanity experiment on SYNTHETIC data (about 10-15 minutes on a laptop CPU).

In the synthetic data, the word "nicht" has exactly the same hand movement as "morgen";
only raised eyebrows (U) and a headshake (H) tell them apart, and the mouth (O) carries
no information. So:
  - C0 (hands only) cannot separate "nicht" from "morgen"  -> lower BLEU
  - C5 (hands + face, gated) can                           -> higher BLEU
  - the gate for the uninformative mouth stream should end up low
If C5 clearly beats C0 and the mouth gate ends lowest, the code can pick up non-manual
information when it exists. It says nothing about real sign language.

  python scripts/synthetic_experiment.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, RUNS, RES = "data_synthexp", "runs_synthexp", "results_synthexp"


def run(*args):
    print("\n$ python " + " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    for d in (DATA, RUNS, RES):
        shutil.rmtree(ROOT / d, ignore_errors=True)
    smoke = (ROOT / "configs" / "smoke.yaml").read_text()
    cfgs = {
        "_sx_c0.yaml": smoke.replace("name: smoke_c5", "name: sx_c0").replace("streams: [M, U, O, H]", "streams: [M]")
                            .replace("fusion: gated", "fusion: none"),
        "_sx_c5.yaml": smoke.replace("name: smoke_c5", "name: sx_c5"),
    }
    for f, txt in cfgs.items():
        (ROOT / "configs" / f).write_text(txt.replace("max_epochs: 3", "max_epochs: 40"))
    try:
        run("scripts/make_synthetic.py", "--out", DATA, "--n_train", "2000", "--n_dev", "150", "--n_test", "150")
        run("-m", "nmslt.text", "--annotations", f"{DATA}/annotations", "--out", DATA)
        run("-m", "nmslt.partition", "--data", DATA)
        for f in cfgs:
            run("-m", "nmslt.train", "--config", f"configs/{f}", "--seed", "1", "--data", DATA, "--runs", RUNS,
                "--lr", "1e-3")
        for r in ("sx_c0_seed1", "sx_c5_seed1"):
            run("-m", "nmslt.evaluate", "--run", f"{RUNS}/{r}", "--split", "test", "--data", DATA)
        run("-m", "nmslt.stats", "--runs", RUNS, "--split", "test", "--baseline", "sx_c0", "--out", RES)
        run("-m", "nmslt.demo", "--run", f"{RUNS}/sx_c5_seed1", "--compare", f"{RUNS}/sx_c0_seed1",
            "--data", DATA, "--random", "3", "--out", f"{RES}/demo")
    finally:
        for f in cfgs:
            (ROOT / "configs" / f).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
