#!/usr/bin/env python3
"""Intentional tiny-set overfit sanity check for the PSMA MIP pipeline."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedpsma.config import load_config, resolve
from fedpsma.experiments import set_seed
from fedpsma.fl import run_centralized
from fedpsma.model import UNet2D
from fedpsma.seg import MipDataset, dice_bce_loss, evaluate, make_loader

def per_image_dice_bce_loss(logits, target):
    prob = torch.sigmoid(logits)

    # BCE is still calculated over all pixels.
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        target,
    )

    # Dice is calculated independently for each image,
    # then averaged so large-lesion cases cannot dominate the batch.
    dims = tuple(range(1, prob.ndim))

    intersection = (prob * target).sum(dim=dims)
    denominator = prob.sum(dim=dims) + target.sum(dim=dims)

    dice_per_image = (
        2.0 * intersection + 1.0
    ) / (
        denominator + 1.0
    )

    dice_loss = 1.0 - dice_per_image.mean()

    return bce + dice_loss

SEED = 2026
N_PATIENTS = 15
EPOCHS = 300


def main():
    cfg = load_config("configs/default.yaml", [])
    t = cfg["train"]

    set_seed(SEED)

    splits = pd.read_csv(resolve(cfg, "splits_csv"))
    mip_dir = resolve(cfg, "mip_dir")

    eligible = splits[
        (splits["split"] == "train")
        & (splits["lesion_positive"] == True)
    ].copy()

    patients = (
        eligible["patient_id"]
        .drop_duplicates()
        .sample(n=N_PATIENTS, random_state=SEED)
        .tolist()
    )

    tiny = eligible[eligible["patient_id"].isin(patients)].copy()
    ids = tiny["study_id"].tolist()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    print(f"Device: {device}")
    print(f"Patients: {tiny.patient_id.nunique()}")
    print(f"Studies: {len(ids)}")
    print("Clients:")
    print(tiny.groupby("client").size().to_string())

    # Intentional memorization test: augmentation is disabled.
    ds = MipDataset(ids, mip_dir, augment=False, seed=SEED)
    dl = make_loader(ds, 2, True, SEED)

    model_fn = lambda: UNet2D(
        1,
        1,
        base=int(t["base_channels"]),
    )

    def train_dice(model):
        summary, _ = evaluate(
            model,
            ds,
            float(t["threshold"]),
            device,
        )
        return (
            0.0
            if np.isnan(summary["dice"])
            else float(summary["dice"])
        )

    state, hist = run_centralized(
        model_fn,
        dl,
        EPOCHS,
        float(t["lr"]),
        per_image_dice_bce_loss,
        train_dice,
        device,
        print,
        "overfit-sanity",
    )

    model = model_fn().to(device)
    model.load_state_dict(state)
    
    Path("results").mkdir(exist_ok=True)
    torch.save(state, "results/overfit_sanity_per_image_bs2_300ep.pt")

    with torch.no_grad():
        probs = torch.sigmoid(
            model(torch.from_numpy(ds.images)[:, None].to(device))
        ).cpu().numpy()[:, 0]

    fg = ds.masks > 0.5
    bg = ~fg

    print("\n=== PROBABILITY DIAGNOSTICS ===")
    print(f"GT foreground fraction: {fg.mean():.6f}")
    print(f"Foreground prob mean:   {probs[fg].mean():.6f}")
    print(f"Foreground prob median: {np.median(probs[fg]):.6f}")
    print(f"Background prob mean:   {probs[bg].mean():.6f}")
    print(f"Background prob median: {np.median(probs[bg]):.6f}")

    inter = (probs * ds.masks).sum()
    soft_dice = (2 * inter + 1.0) / (
        probs.sum() + ds.masks.sum() + 1.0
    )
    print(f"Soft Dice:              {soft_dice:.6f}")

    print("\n=== THRESHOLD SWEEP ===")
    for threshold in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
        s, _ = evaluate(model, ds, threshold, device)
        print(
            f"threshold={threshold:.2f}  "
            f"dice={s['dice']:.4f}  "
            f"fpv={s['fpv']:.1f}  "
            f"fnv={s['fnv']:.1f}"
        )

    summary, cases = evaluate(
        model,
        ds,
        float(t["threshold"]),
        device,
    )

    print("\n=== FINAL INTENTIONAL OVERFIT RESULT ===")
    print(summary)

    worst = sorted(
        cases,
        key=lambda x: (
            x.get("dice", float("inf"))
            if not np.isnan(x.get("dice", np.nan))
            else float("inf")
        ),
    )[:5]

    print("\nWorst five cases:")
    for case in worst:
        print(case)


if __name__ == "__main__":
    main()
