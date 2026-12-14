#!/usr/bin/env python3
"""Measure one training step and one inference on THIS machine, then cost the whole experiment matrix.

The point is to choose the training budget with numbers instead of guessing. It needs no imaging
data by default (synthetic tensors at the configured MIP size); pass --real to time actual MIPs.

    python scripts/06e_timing_probe.py                          # current config
    python scripts/06e_timing_probe.py --epochs 80 --batch-size 8   # compare a bigger budget
    python scripts/06e_timing_probe.py --real                   # needs the SSD mounted
"""
import argparse
import math
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.config import add_config_args, load_config, resolve  # noqa: E402
from fedpsma.experiments import build_plan, pick_device  # noqa: E402
from fedpsma.model import UNet2D, count_params  # noqa: E402
from fedpsma.seg import MipDataset, dice_bce_loss, predict  # noqa: E402


def time_training_step(model, device, h, w, batch, repeats, real_batch=None):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    if real_batch is None:
        x = torch.rand(batch, 1, h, w, device=device)
        y = (torch.rand(batch, 1, h, w, device=device) < 0.01).float()
    else:
        x, y = real_batch
    for i in range(repeats + 3):  # first few steps include lazy init / kernel compilation
        if i == 3:
            sync(device)
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        dice_bce_loss(model(x), y).backward()
        opt.step()
    sync(device)
    return (time.time() - t0) / repeats


def time_inference(model, device, h, w, batch, repeats):
    x = torch.rand(batch, 1, h, w, device=device)
    with torch.no_grad():
        for i in range(repeats + 2):
            if i == 2:
                sync(device)
                t0 = time.time()
            torch.sigmoid(model(x))
    sync(device)
    return (time.time() - t0) / (repeats * batch)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def steps_for(spec, splits, batch, epochs, local_epochs):
    """Exact optimizer steps and per-epoch validation images for one planned run."""
    held = set(splits.loc[splits.client == spec["heldout"], "patient_id"]) if spec["heldout"] else set()
    src = splits[splits.client.isin(spec["train"]) & ~splits.patient_id.isin(held)]
    train_n = {c: int(((src.client == c) & (src.split == "train")).sum()) for c in spec["train"]}
    val_n = int((src.split == "val").sum())
    if spec["arm"] in ("fedavg", "fedprox", "loco_fedavg"):
        rounds = epochs // local_epochs
        steps = rounds * local_epochs * sum(math.ceil(n / batch) for n in train_n.values())
        evals = rounds
    else:
        steps = epochs * math.ceil(sum(train_n.values()) / batch)
        evals = epochs
    return steps, sum(train_n.values()), evals * val_n


def main():
    ap = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--epochs", type=int, default=None, help="override train.epochs for the estimate")
    ap.add_argument("--batch-size", type=int, default=None, help="override train.batch_size")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--real", action="store_true", help="time a real MIP batch instead of synthetic tensors")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    t = cfg["train"]
    epochs = args.epochs or int(t["epochs"])
    batch = args.batch_size or int(t["batch_size"])
    local_epochs = int(t["local_epochs_per_round"])
    h, w = int(cfg["mip"]["height"]), int(cfg["mip"]["width"])

    device = pick_device()
    model = UNet2D(1, 1, base=int(t["base_channels"])).to(device)
    print(f"image {h}x{w} · batch {batch} · epochs {epochs} · U-Net params {count_params(model):,}")

    real_batch = None
    if args.real:
        splits_df = pd.read_csv(resolve(cfg, "splits_csv"))
        ids = splits_df[splits_df.split == "train"].study_id.head(batch).tolist()
        ds = MipDataset(ids, resolve(cfg, "mip_dir"))
        real_batch = (torch.from_numpy(ds.images)[:, None].to(device),
                      torch.from_numpy(ds.masks)[:, None].float().to(device))
        print(f"timing on {len(ids)} real MIPs")

    step_s = time_training_step(model, device, h, w, batch, args.repeats, real_batch)
    infer_s = time_inference(model, device, h, w, min(batch, 8), max(3, args.repeats // 2))
    print(f"train step  {step_s * 1000:8.1f} ms  ({batch / step_s:.1f} studies/s)")
    print(f"inference   {infer_s * 1000:8.1f} ms per study\n")

    splits = pd.read_csv(resolve(cfg, "splits_csv"))
    clients = sorted(splits.client.unique())
    seeds = len(cfg["experiments"]["seeds"])
    test_n = int((splits.split == "test").sum())
    plan = build_plan(clients, cfg["experiments"]["arms"])

    print(f"{'run':38s} {'train':>6s} {'steps':>8s} {'val imgs':>9s} {'hours':>7s}")
    total = 0.0
    for spec in plan:
        steps, n, val_imgs = steps_for(spec, splits, batch, epochs, local_epochs)
        hours = (steps * step_s + (val_imgs + test_n) * infer_s) / 3600
        total += hours
        print(f"{spec['name'][:38]:38s} {n:6d} {steps:8d} {val_imgs:9d} {hours:7.2f}")
    print(f"\n{len(plan)} runs x {seeds} seeds = {total * seeds:.1f} h "
          f"({total:.1f} h per seed) on {device}")
    print("Validation runs every epoch/round and is not free: it is included above.")


if __name__ == "__main__":
    main()
