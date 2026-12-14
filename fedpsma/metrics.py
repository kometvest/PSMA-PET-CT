"""autoPET-style lesion metrics, dimension-agnostic (2D MIP now, 3D volumes in Phase 2).

- Dice: computed only on cases with at least one ground-truth lesion (autoPET convention).
- False-positive volume (FPV): size of predicted connected components that touch no GT lesion.
- False-negative volume (FNV): size of GT connected components that the prediction misses entirely.
On 2D MIPs these are *areas* (mm^2), reported as FPA/FNA to avoid overclaiming 3D volumes.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _structure(ndim: int) -> np.ndarray:
    # full connectivity: 8-neighbourhood in 2D, 26 in 3D
    return ndimage.generate_binary_structure(ndim, ndim)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt = pred.astype(bool), gt.astype(bool)
    denom = pred.sum() + gt.sum()
    if gt.sum() == 0:
        return float("nan")  # excluded from the Dice mean
    return float(2.0 * np.logical_and(pred, gt).sum() / denom)


def false_positive_volume(pred: np.ndarray, gt: np.ndarray, unit: float = 1.0) -> float:
    pred, gt = pred.astype(bool), gt.astype(bool)
    lab, n = ndimage.label(pred, structure=_structure(pred.ndim))
    if n == 0:
        return 0.0
    touching = np.unique(lab[gt & (lab > 0)])
    fp_mask = (lab > 0) & ~np.isin(lab, touching)
    return float(fp_mask.sum() * unit)


def false_negative_volume(pred: np.ndarray, gt: np.ndarray, unit: float = 1.0) -> float:
    pred, gt = pred.astype(bool), gt.astype(bool)
    lab, n = ndimage.label(gt, structure=_structure(gt.ndim))
    if n == 0:
        return 0.0
    hit = np.unique(lab[pred & (lab > 0)])
    fn_mask = (lab > 0) & ~np.isin(lab, hit)
    return float(fn_mask.sum() * unit)


def case_metrics(pred: np.ndarray, gt: np.ndarray, unit: float) -> dict:
    return {
        "positive": bool(gt.any()),
        "dice": dice(pred, gt),
        "fpv": false_positive_volume(pred, gt, unit),
        "fnv": false_negative_volume(pred, gt, unit),
    }


def summarize(cases: list[dict]) -> dict:
    """Aggregate per-case metrics the autoPET way."""
    if not cases:
        return {"n": 0, "n_pos": 0, "dice": float("nan"), "fpv": float("nan"), "fnv": float("nan")}
    pos = [c for c in cases if c["positive"]]
    return {
        "n": len(cases),
        "n_pos": len(pos),
        "dice": float(np.mean([c["dice"] for c in pos])) if pos else float("nan"),
        "fpv": float(np.mean([c["fpv"] for c in cases])),
        "fnv": float(np.mean([c["fnv"] for c in pos])) if pos else float("nan"),
    }


def concordance_index(time: np.ndarray, score: np.ndarray, event: np.ndarray) -> float:
    """Harrell's C-index: higher `score` = higher risk = shorter survival.

    Matches lifelines.utils.concordance_index(time, -score, event) used by FLamby.
    """
    time, score, event = map(np.asarray, (time, score, event))
    num, den = 0.0, 0.0
    for i in range(len(time)):
        if not event[i]:
            continue
        mask = time > time[i]  # j outlived i -> i should be riskier
        den += mask.sum()
        num += (score[i] > score[mask]).sum() + 0.5 * (score[i] == score[mask]).sum()
    return float(num / den) if den else float("nan")
