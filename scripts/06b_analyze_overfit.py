#!/usr/bin/env python3
"""Case-level analysis of the intentional PSMA overfit sanity checkpoint."""

import sys
from pathlib import Path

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

    # Reconstruct exactly the same tiny cohort used by 06a.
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

            intersection = int((pred & mask).sum())
            denom = pred_pixels + gt_pixels

            hard_dice = (
                (2.0 * intersection / denom)
                if denom > 0
                else np.nan
            )

            soft_intersection = float((prob * mask).sum())
            soft_dice = (
                (2.0 * soft_intersection + 1.0)
                / (float(prob.sum()) + gt_pixels + 1.0)
            )

            fg_prob_mean = float(prob[mask].mean())
            fg_prob_median = float(np.median(prob[mask]))

            bg_prob_mean = float(prob[~mask].mean())

            rows.append(
                {
                    "study_id": sid,
                    "gt_pixels": gt_pixels,
                    "gt_area_mm2": gt_pixels * ds.unit,
                    "pred_pixels": pred_pixels,
                    "hard_dice": hard_dice,
                    "soft_dice": soft_dice,
                    "fg_prob_mean": fg_prob_mean,
                    "fg_prob_median": fg_prob_median,
                    "bg_prob_mean": bg_prob_mean,
                }
            )

    df = pd.DataFrame(rows)

    # Smallest lesions first so failure pattern is easy to inspect.
    df = df.sort_values("gt_pixels").reset_index(drop=True)

    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print(f"Device: {device}")
    print(f"Studies: {len(df)}")

    print("\n=== CASE-LEVEL RESULTS: SMALLEST -> LARGEST ===")
    print(
        df[
            [
                "study_id",
                "gt_pixels",
                "gt_area_mm2",
                "hard_dice",
                "soft_dice",
                "fg_prob_mean",
                "bg_prob_mean",
            ]
        ].to_string(index=False)
    )

    pearson = df["gt_pixels"].corr(df["hard_dice"], method="pearson")
    spearman = df["gt_pixels"].corr(df["hard_dice"], method="spearman")

    print("\n=== LESION SIZE vs HARD DICE ===")
    print(f"Pearson r:  {pearson:.4f}")
    print(f"Spearman r: {spearman:.4f}")

    q = pd.qcut(
        df["gt_pixels"],
        q=4,
        labels=["Q1-smallest", "Q2", "Q3", "Q4-largest"],
        duplicates="drop",
    )

    print("\n=== DICE BY LESION-SIZE QUARTILE ===")
    print(df.assign(size_quartile=q).groupby("size_quartile", observed=True)["hard_dice"].agg(["count", "mean", "median"]))

    print("\n=== ZERO-DICE CASES ===")
    zero = df[df["hard_dice"] == 0]
    print(
        zero[
            [
                "study_id",
                "gt_pixels",
                "gt_area_mm2",
                "soft_dice",
                "fg_prob_mean",
                "fg_prob_median",
                "bg_prob_mean",
            ]
        ].to_string(index=False)
    )

    out = Path("results/overfit_case_analysis.csv")
    df.to_csv(out, index=False)

    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
