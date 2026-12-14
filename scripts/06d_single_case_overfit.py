#!/usr/bin/env python3
"""Single-case memorization test for the PSMA MIP segmentation pipeline."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedpsma.config import load_config, resolve
from fedpsma.experiments import set_seed
from fedpsma.model import UNet2D
from fedpsma.seg import MipDataset


SEED = 2026
EPOCHS = 200

CASES = [
    "PSMA_ad7bc1aa5b586751__20001228__20132876",
    "PSMA_05d59d060a8bb7d0__20030801__48460374",
]


def loss_fn(logits, target):
    prob = torch.sigmoid(logits)

    bce = F.binary_cross_entropy_with_logits(
        logits,
        target,
    )

    intersection = (prob * target).sum()
    dice_loss = 1.0 - (
        (2.0 * intersection + 1.0)
        / (prob.sum() + target.sum() + 1.0)
    )

    return bce + dice_loss


def metrics(model, ds, device):
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(ds.images)[
            :, None
        ].to(device)

        prob = torch.sigmoid(model(x)).cpu().numpy()[0, 0]

    mask = ds.masks[0] > 0.5
    pred = prob >= 0.5

    intersection = int((pred & mask).sum())
    denom = int(pred.sum() + mask.sum())

    hard_dice = (
        2.0 * intersection / denom
        if denom > 0
        else np.nan
    )

    soft_intersection = float((prob * mask).sum())

    soft_dice = (
        (2.0 * soft_intersection + 1.0)
        / (float(prob.sum()) + float(mask.sum()) + 1.0)
    )

    fg_mean = float(prob[mask].mean())
    bg_mean = float(prob[~mask].mean())

    return hard_dice, soft_dice, fg_mean, bg_mean


def run_case(sid, cfg, device):
    mip_dir = resolve(cfg, "mip_dir")
    t = cfg["train"]

    ds = MipDataset(
        [sid],
        mip_dir,
        augment=False,
        seed=SEED,
    )

    model = UNet2D(
        1,
        1,
        base=int(t["base_channels"]),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(t["lr"]),
    )

    x = torch.from_numpy(ds.images)[:, None].to(device)
    y = torch.from_numpy(ds.masks)[:, None].float().to(device)

    print("\n" + "=" * 70)
    print(f"CASE: {sid}")
    print(f"GT pixels: {int(ds.masks.sum())}")
    print("=" * 70)

    for epoch in range(1, EPOCHS + 1):
        model.train()

        optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = loss_fn(logits, y)

        loss.backward()
        optimizer.step()

        if (
            epoch == 1
            or epoch % 10 == 0
            or epoch == EPOCHS
        ):
            hard, soft, fg, bg = metrics(
                model,
                ds,
                device,
            )

            print(
                f"epoch={epoch:3d}  "
                f"loss={loss.item():.6f}  "
                f"hard={hard:.4f}  "
                f"soft={soft:.4f}  "
                f"fg_p={fg:.4f}  "
                f"bg_p={bg:.6f}"
            )

            # Stop once the image is essentially memorized.
            if hard >= 0.98:
                print(
                    f"MEMORIZED at epoch {epoch}: "
                    f"hard Dice={hard:.4f}"
                )
                break

    hard, soft, fg, bg = metrics(
        model,
        ds,
        device,
    )

    print(
        f"FINAL: hard={hard:.4f}, "
        f"soft={soft:.4f}, "
        f"fg_p={fg:.4f}, "
        f"bg_p={bg:.6f}"
    )


def main():
    set_seed(SEED)

    cfg = load_config(
        "configs/default.yaml",
        [],
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else (
            "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    )

    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print(f"Epoch limit: {EPOCHS}")

    for sid in CASES:
        # Reset seed so each case starts reproducibly.
        set_seed(SEED)

        run_case(
            sid,
            cfg,
            device,
        )


if __name__ == "__main__":
    main()
