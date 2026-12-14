#!/usr/bin/env python3
"""One command, whole pipeline, synthetic data: generate -> MIPs -> clients -> experiments -> report.

    python scripts/demo_synthetic.py                    # full matrix, 3 seeds (~15-25 min on a laptop CPU)
    python scripts/demo_synthetic.py --quick            # 1 seed, 8 epochs: a ~5 minute wiring check

Finished runs are cached in results_synthetic/runs/ and skipped on rerun; delete that folder to retrain.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedpsma.config import load_config, resolve  # noqa: E402
from fedpsma.synthetic import generate  # noqa: E402


def run(script: str, extra: list[str]) -> None:
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--config", str(ROOT / "configs" / "synthetic.yaml")] + extra
    print("\n$ " + " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    overrides = (["train.epochs=8", "experiments.seeds=[0]", "paths.results_dir=results_synthetic_quick"]
                 if args.quick else [])
    cfg = load_config(ROOT / "configs" / "synthetic.yaml", overrides)
    meta_csv = resolve(cfg, "metadata_csv")
    if not meta_csv.exists() or not any(resolve(cfg, "nifti_dir").glob("*/SUV.nii.gz")):
        s = cfg["synthetic"]
        print("generating synthetic studies ...", flush=True)
        generate(resolve(cfg, "nifti_dir"), meta_csv, s["scale"], s["positive_rate"], s["seed"])
    extra = ["--set"] + overrides if overrides else []
    run("04_make_mips.py", extra)
    run("05_make_clients.py", extra)
    run("06_run_experiments.py", extra)
    run("07_report.py", extra)
    print(f"\nreport: {resolve(cfg, 'results_dir') / 'REPORT.md'}")


if __name__ == "__main__":
    main()
