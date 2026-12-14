#!/usr/bin/env python3
"""Run the frozen experiment matrix (see fedpsma/experiments.py). Resumable: finished runs are skipped.

Examples
  python scripts/06_run_experiments.py                         # all arms in config, all seeds
  python scripts/06_run_experiments.py --arms centralized local fedavg --seeds 0
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.cli import Logger  # noqa: E402
from fedpsma.config import add_config_args, load_config, resolve  # noqa: E402
from fedpsma.experiments import Runner, build_plan  # noqa: E402
from fedpsma.model import UNet2D, count_params  # noqa: E402


def check_inputs(splits, mip_dir) -> None:
    """Fail immediately, with a readable reason, instead of deep inside dataset loading.

    The usual cause is the external drive not being mounted, which used to surface as a
    FileNotFoundError after a few hundred files had already been read.
    """
    if not Path(mip_dir).exists():
        sys.exit(f"MIP directory not found: {mip_dir}\n"
                 "If it is on the external drive, mount the drive (Finder sidebar) and retry. "
                 "Paths come from configs/default.yaml -> paths.mip_dir.")
    missing = [s for s in splits["study_id"] if not (Path(mip_dir) / f"{s}.npz").exists()]
    if missing:
        sys.exit(f"{len(missing)} of {len(splits)} MIP files are missing under {mip_dir}\n"
                 f"first missing: {missing[:3]}\n"
                 "Run scripts/04_make_mips.py, or point paths.mip_dir at the right directory.")


def main():
    ap = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = resolve(cfg, "results_dir")
    log = Logger(out / "experiments_log.txt")
    splits = pd.read_csv(resolve(cfg, "splits_csv"))
    mip_dir = resolve(cfg, "mip_dir")
    check_inputs(splits, mip_dir)
    runner = Runner(cfg, splits, mip_dir, out, log)
    arms = args.arms or cfg["experiments"]["arms"]
    seeds = args.seeds if args.seeds is not None else cfg["experiments"]["seeds"]
    plan = build_plan(runner.clients, arms)
    t = cfg["train"]
    log(f"clients: {runner.clients}")
    log(f"arms: {arms} -> {len(plan)} runs x {len(seeds)} seeds on {runner.device}; "
        f"U-Net params: {count_params(UNet2D(base=int(t['base_channels']))):,}; budget {t['epochs']} epochs")
    t0 = time.time()
    for seed in seeds:
        for spec in plan:
            res = runner.run(spec, seed)
            dice = {c: round(v["dice"], 3) for c, v in res["test"].items()}
            log(f"[seed {seed}] {spec['name']:<40s} {res['train_seconds']:6.0f}s  test Dice {dice}")
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
