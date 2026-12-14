"""Phase 1 input: coronal maximum-intensity projections (MIPs) of SUV with matching 2D lesion masks.

Orientation contract (after sitk.DICOMOrient to LPS):
  array axes = (z: inferior->superior, y: anterior->posterior, x: right->left)
  MIP = max over y  ->  (z, x); flipped so the head is at the top (row 0).
  Columns run patient-right -> patient-left (radiological display).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk


def resample_isotropic(img: sitk.Image, spacing: float, nearest: bool) -> sitk.Image:
    old_sp, old_sz = np.array(img.GetSpacing()), np.array(img.GetSize())
    new_sz = np.maximum(1, np.round(old_sz * old_sp / spacing)).astype(int).tolist()
    interp = sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear
    return sitk.Resample(img, new_sz, sitk.Transform(), interp, img.GetOrigin(), (spacing,) * 3,
                         img.GetDirection(), 0, img.GetPixelID())


def _fit(arr: np.ndarray, height: int, width: int) -> tuple[np.ndarray, dict]:
    """Keep the top `height` rows (head first); centre-crop or pad columns to `width`."""
    h, w = arr.shape
    out = np.zeros((height, width), dtype=arr.dtype)
    rows = min(h, height)
    if w >= width:
        c0 = (w - width) // 2
        out[:rows] = arr[:rows, c0:c0 + width]
    else:
        p0 = (width - w) // 2
        out[:rows, p0:p0 + w] = arr[:rows]
    return out, {"raw_h": h, "raw_w": w, "rows_cropped": max(0, h - height), "cols_cropped": max(0, w - width)}


def normalize_suv(mip_suv: np.ndarray, suv_clip: float) -> np.ndarray:
    return (np.log1p(np.clip(mip_suv, 0, suv_clip)) / np.log1p(suv_clip)).astype(np.float32)


def make_mip(suv: sitk.Image, seg: sitk.Image, spacing_mm: float, height: int, width: int,
             suv_clip: float) -> tuple[np.ndarray, np.ndarray, dict]:
    suv = sitk.DICOMOrient(suv, "LPS")
    seg = sitk.DICOMOrient(seg, "LPS")
    suv_i = resample_isotropic(suv, spacing_mm, nearest=False)
    seg_i = resample_isotropic(seg, spacing_mm, nearest=True)
    a = sitk.GetArrayFromImage(suv_i)            # (z, y, x)
    m = sitk.GetArrayFromImage(seg_i) > 0
    mip = a.max(axis=1)[::-1]                    # (z, x), head on top
    mmask = m.max(axis=1)[::-1].astype(np.uint8)
    lesion_px_before = int(mmask.sum())
    img, info = _fit(normalize_suv(mip, suv_clip), height, width)
    msk, _ = _fit(mmask, height, width)
    info.update({
        "suv_mip_max": float(mip.max()),
        "lesion_px": int(msk.sum()),
        "lesion_px_lost_to_crop": lesion_px_before - int(msk.sum()),
        "pixel_mm": spacing_mm,
    })
    return img, msk, info


def process_study(study_dir: Path, out_path: Path, spacing_mm: float, height: int, width: int,
                  suv_clip: float) -> dict:
    suv = sitk.ReadImage(str(study_dir / "SUV.nii.gz"), sitk.sitkFloat32)
    seg_path = study_dir / "SEG.nii.gz"
    if seg_path.exists():
        seg = sitk.ReadImage(str(seg_path), sitk.sitkUInt8)
    else:
        seg = sitk.Image(suv.GetSize(), sitk.sitkUInt8)
        seg.CopyInformation(suv)
    img, msk, info = make_mip(suv, seg, spacing_mm, height, width, suv_clip)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, image=img, mask=msk, pixel_mm=np.float32(spacing_mm))
    info["lesion_positive"] = bool(msk.any())
    return info


def save_preview(npz_path: Path, png_path: Path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(npz_path)
    fig, ax = plt.subplots(1, 2, figsize=(4, 4.2), dpi=110)
    ax[0].imshow(d["image"], cmap="gray_r", vmin=0, vmax=1)
    ax[1].imshow(d["image"], cmap="gray_r", vmin=0, vmax=1)
    if d["mask"].any():
        ax[1].contour(d["mask"], levels=[0.5], colors="#e34948", linewidths=0.8)
    for a in ax:
        a.axis("off")
    ax[0].set_title("SUV MIP", fontsize=8)
    ax[1].set_title("with lesion mask", fontsize=8)
    fig.suptitle(title, fontsize=7)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path)
    plt.close(fig)
