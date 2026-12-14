"""Synthetic PSMA-PET-like studies for testing the pipeline end to end (NOT research data).

Why this exists: the real collection is 117 GB behind TCIA. The synthetic set lets
the team run every stage (MIP -> clients -> training -> report) on a laptop today,
and gives unit tests something deterministic to check.

What is simulated (coarse, 8 mm voxels):
  * PSMA-typical physiological uptake: salivary glands, kidneys, liver, spleen, bowel, bladder.
  * Tracer biodistribution difference: [18F]PSMA-1007 is mostly hepatobiliary (bright liver,
    quiet bladder); [68Ga]Ga-PSMA-11 is renally excreted (bright bladder, dimmer liver) and
    has a longer positron range (extra blur) and fewer counts (more noise).
  * Scanner difference: resolution (PSF blur), noise level and a small calibration offset.
  * Lesions: prostate bed, pelvic/retroperitoneal nodes and bone, SUV ~4-40.
The scanner x tracer COUNTS below are an assumption chosen to match the published marginals
(18F 369 / 68Ga 228; 230 / 251 / 116 per scanner). The real cross-table is unknown until
scripts/01_tcia_audit.py is run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

ASSUMED_CELLS = {  # (scanner, tracer): studies  -- ASSUMPTION, see module docstring
    ("GE-D690", "18F-PSMA-1007"): 150, ("GE-D690", "68Ga-PSMA-11"): 80,
    ("Siemens-mCT", "18F-PSMA-1007"): 180, ("Siemens-mCT", "68Ga-PSMA-11"): 71,
    ("Siemens-TruePoint", "18F-PSMA-1007"): 39, ("Siemens-TruePoint", "68Ga-PSMA-11"): 77,
}
SCANNER = {  # blur sigma (voxels), relative noise, calibration factor
    "GE-D690": (0.85, 0.30, 1.00),
    "Siemens-mCT": (0.65, 0.24, 1.04),
    "Siemens-TruePoint": (1.25, 0.42, 0.94),
}
TRACER = {  # extra blur, noise multiplier, liver, spleen, bladder, bowel (SUV ranges)
    "18F-PSMA-1007": dict(blur=0.0, noise=1.0, liver=(9, 14), spleen=(8, 12), bladder=(0.8, 3), bowel=(2, 4)),
    "68Ga-PSMA-11": dict(blur=0.35, noise=1.35, liver=(3.5, 6), spleen=(4, 8), bladder=(20, 60), bowel=(3, 6)),
}
SHAPE = (120, 40, 56)  # (z, y, x) voxels; z=0 is inferior (LPS), x=0 is patient right
SPACING = 8.0


def _ellipsoid(shape, c, r):
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return ((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((x - c[2]) / r[2]) ** 2 <= 1.0


def _study(rng: np.random.Generator, scanner: str, tracer: str, positive: bool):
    Z, Y, X = SHAPE
    tr, (blur, noise, calib) = TRACER[tracer], SCANNER[scanner]
    u = lambda lo, hi: rng.uniform(lo, hi)
    zs = rng.integers(-3, 4)  # patient height / positioning jitter
    f = lambda frac: int(frac * Z) + zs
    cx, cy = X // 2 + rng.integers(-1, 2), Y // 2
    vol = np.zeros(SHAPE, np.float32)

    # body: legs, torso, neck, head
    for side in (-1, 1):
        vol[_ellipsoid(SHAPE, (f(0.14), cy, cx + side * 7), (18, 6, 5.5))] = 0.35
    vol[_ellipsoid(SHAPE, (f(0.56), cy, cx), (30, 13 * u(0.9, 1.1), 20 * u(0.9, 1.1)))] = u(0.6, 0.9)
    vol[_ellipsoid(SHAPE, (f(0.85), cy, cx), (5, 5, 5))] = 0.6
    vol[_ellipsoid(SHAPE, (f(0.93), cy, cx), (8, 8.5, 7.5))] = 0.3
    # physiological PSMA uptake
    organs = [
        ((f(0.90), cy + 1, cx - 5), (2, 2, 1.6), (12, 22)), ((f(0.90), cy + 1, cx + 5), (2, 2, 1.6), (12, 22)),  # parotids
        ((f(0.87), cy - 2, cx - 3), (1.3, 1.3, 1.3), (10, 18)), ((f(0.87), cy - 2, cx + 3), (1.3, 1.3, 1.3), (10, 18)),
        ((f(0.62), cy - 1, cx - 9), (6, 8, 7), tr["liver"]), ((f(0.62), cy + 3, cx + 11), (3.5, 3, 3), tr["spleen"]),
        ((f(0.53), cy + 5, cx - 6), (4, 2.5, 2), (25, 45)), ((f(0.53), cy + 5, cx + 6), (4, 2.5, 2), (25, 45)),
        ((f(0.33), cy - 4, cx), (3 * u(0.7, 1.3), 3, 3.5), tr["bladder"]),
    ]
    for c, r, lo_hi in organs:
        vol[_ellipsoid(SHAPE, c, r)] = u(*lo_hi)
    bowel = _ellipsoid(SHAPE, (f(0.46), cy - 2, cx), (5, 6, 10)) & (rng.random(SHAPE) < 0.25)
    vol[bowel] = np.maximum(vol[bowel], u(*tr["bowel"]))

    # lesions
    seg = np.zeros(SHAPE, np.uint8)
    if positive:
        sites = [(0.29, 0, -3, 0), (0.36, 6, -1, 2), (0.36, -6, -1, 2), (0.49, 3, 3, 2), (0.49, -3, 3, 2),
                 (0.70, 0, 5, 1), (0.42, 9, 3, 1), (0.60, -2, 6, 1), (0.77, 7, 2, 1)]  # (z, dx, dy, weight)
        w = np.array([s[3] for s in sites], float)
        n_les = 1 + rng.poisson(1.6)
        for idx in rng.choice(len(sites), size=min(n_les, len(sites)), replace=False, p=w / w.sum()):
            fz, dx, dy, _ = sites[idx]
            c = (f(fz) + rng.integers(-2, 3), cy + dy + rng.integers(-1, 2), cx + dx + rng.integers(-1, 2))
            r = u(1.0, 2.3)
            m = _ellipsoid(SHAPE, c, (r, r, r))
            vol[m] = np.maximum(vol[m], float(np.clip(rng.lognormal(np.log(10), 0.6), 4, 40)))
            seg[m] = 1

    # acquisition physics: PSF blur, noise, calibration
    vol = ndimage.gaussian_filter(vol, blur + tr["blur"])
    vol = vol + rng.normal(0, 1, SHAPE).astype(np.float32) * noise * tr["noise"] * np.sqrt(np.maximum(vol, 0.05)) * 0.5
    vol = np.clip(vol, 0, None) * calib
    return vol.astype(np.float32), seg


def _to_image(arr: np.ndarray, dtype) -> sitk.Image:
    img = sitk.GetImageFromArray(arr.astype(dtype))
    img.SetSpacing((SPACING,) * 3)
    img.SetOrigin((0.0, 0.0, -600.0))
    return img


def generate(out_nifti: Path, metadata_csv: Path, scale: float = 0.33, positive_rate: float = 0.9,
             seed: int = 7, log=print) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (scanner, tracer), n in ASSUMED_CELLS.items():
        for _ in range(max(1, round(n * scale))):
            rows.append({"scanner": scanner, "tracer": tracer})
    rng.shuffle(rows)
    n_studies = len(rows)
    n_patients = max(2, round(n_studies * 378 / 597))  # same studies-per-patient ratio as the real set
    patients = np.concatenate([np.arange(n_patients), rng.integers(0, n_patients, n_studies - n_patients)])
    rng.shuffle(patients)
    records = []
    for i, (row, p) in enumerate(zip(rows, patients)):
        positive = bool(rng.random() < positive_rate)
        vol, seg = _study(rng, row["scanner"], row["tracer"], positive)
        sid = f"SYN{p:04d}__2026{(i % 12) + 1:02d}{(i % 27) + 1:02d}__{i:05d}"
        d = out_nifti / sid
        d.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(_to_image(vol, np.float32), str(d / "SUV.nii.gz"), useCompression=True)
        sitk.WriteImage(_to_image(seg, np.uint8), str(d / "SEG.nii.gz"), useCompression=True)
        records.append({"study_id": sid, "patient_id": f"SYN{p:04d}", "study_date": sid.split("__")[1],
                        "scanner": row["scanner"], "scanner_model": row["scanner"], "tracer": row["tracer"],
                        "synthetic": True})
        if (i + 1) % 50 == 0 or i + 1 == n_studies:
            log(f"  synthetic studies: {i + 1}/{n_studies}")
    meta = pd.DataFrame(records)
    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    meta.to_csv(metadata_csv, index=False)
    return meta
