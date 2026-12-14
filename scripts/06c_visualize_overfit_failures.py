#!/usr/bin/env python3
"""Visual QC of successful and failed cases from the overfit sanity test."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedpsma.config import load_config, resolve
from fedpsma.model import UNet2D
from fedpsma.seg import MipDataset


SEED = 2026
N_PATIENTS = 15
THRESHOLD = 0.5


def main():
    cfg = load_config("configs/default.yaml", [])
    t = cfg["train"]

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

    ds = MipDataset(ids, mip_dir, augment=False, seed=SEED)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    model = UNet2D(
        1,
        1,
        base=int(t["base_channels"]),
    ).to(device)

    state = torch.load(
        "results/overfit_sanity.pt",
        map_location="cpu",
    )
    model.load_state_dict(state)
    model.eval()

    rows = []

    with torch.no_grad():
        for i, sid in enumerate(ds.ids):
            x = torch.from_numpy(ds.images[i])[None, None].to(device)
            prob = torch.sigmoid(model(x)).cpu().numpy()[0, 0]

            mask = ds.masks[i] > 0.5
            pred = prob >= THRESHOLD

            gt_pixels = int(mask.sum())
            pred_pixels = int(pred.sum())
            intersection = int((mask & pred).sum())

            denom = gt_pixels + pred_pixels
            dice = (
                2.0 * intersection / denom
                if denom > 0
                else np.nan
            )

            rows.append(
                {
                    "i": i,
                    "study_id": sid,
                    "gt_pixels": gt_pixels,
                    "dice": dice,
                    "prob": prob,
                }
            )

    df = pd.DataFrame(
        [
            {
                "i": r["i"],
                "study_id": r["study_id"],
                "gt_pixels": r["gt_pixels"],
                "dice": r["dice"],
            }
            for r in rows
        ]
    )

    # All zero-Dice failures.
    zero_ids = df[df["dice"] == 0]["study_id"].tolist()

    # Also include very poor but non-zero large-lesion cases.
    poor_large_ids = (
        df[
            (df["dice"] < 0.1)
            & (df["gt_pixels"] >= 500)
        ]
        .sort_values("gt_pixels", ascending=False)["study_id"]
        .tolist()
    )

    # Three strong cases for comparison.
    success_ids = (
        df.sort_values("dice", ascending=False)
        .head(3)["study_id"]
        .tolist()
    )

    selected = []
    for sid in zero_ids + poor_large_ids + success_ids:
        if sid not in selected:
            selected.append(sid)

    out_dir = Path("results/overfit_visual_qc")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Selected cases: {len(selected)}")

    for sid in selected:
        r = next(x for x in rows if x["study_id"] == sid)

        i = r["i"]
        image = ds.images[i]
        mask = ds.masks[i] > 0.5
        prob = r["prob"]
        pred = prob >= THRESHOLD

        fig, axes = plt.subplots(1, 4, figsize=(16, 8))

        axes[0].imshow(image, cmap="gray", origin="lower")
        axes[0].set_title("PET SUV MIP")

        axes[1].imshow(image, cmap="gray", origin="lower")
        axes[1].contour(
            mask.astype(float),
            levels=[0.5],
            linewidths=1.2,
        )
        axes[1].set_title("Ground Truth")

        axes[2].imshow(image, cmap="gray", origin="lower")
        if pred.any():
            axes[2].contour(
                pred.astype(float),
                levels=[0.5],
                linewidths=1.2,
            )
        axes[2].set_title("Prediction @ 0.5")

        im = axes[3].imshow(
            prob,
            vmin=0,
            vmax=1,
            origin="lower",
        )
        axes[3].set_title("Predicted Probability")
        fig.colorbar(im, ax=axes[3], fraction=0.046)

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"{sid}\n"
            f"GT pixels={r['gt_pixels']} | Dice={r['dice']:.3f}",
            fontsize=11,
        )

        fig.tight_layout()

        outfile = out_dir / f"{sid}.png"
        fig.savefig(outfile, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(
            f"{sid}  "
            f"GT={r['gt_pixels']:6d}  "
            f"Dice={r['dice']:.3f}"
        )

    print(f"\nSaved visual QC to: {out_dir}")


if __name__ == "__main__":
    main()
