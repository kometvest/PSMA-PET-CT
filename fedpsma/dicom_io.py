"""DICOM helpers: PET tracer identification, body-weight SUV, DICOM-SEG -> mask, study conversion.

Everything here converges on one canonical per-study layout:

    <nifti_dir>/<study_id>/SUV.nii.gz    PET in body-weight SUV (g/ml), PET grid
    <nifti_dir>/<study_id>/CTres.nii.gz  CT (HU) resampled onto the PET grid
    <nifti_dir>/<study_id>/SEG.nii.gz    lesion mask (uint8) on the PET grid

The same layout is what the synthetic generator writes, so every later step
(MIP, clients, training) runs unchanged on real or synthetic data.
"""
from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

F18_HALF_LIFE_S = 6586.2   # 109.77 min
GA68_HALF_LIFE_S = 4062.6  # 67.71 min

# The collection contains exactly two PSMA ligands (Scientific Data 2026 descriptor):
# every 18F study is [18F]PSMA-1007 and every 68Ga study is [68Ga]Ga-PSMA-11.
TRACER_BY_NUCLIDE = {"18F": "18F-PSMA-1007", "68Ga": "68Ga-PSMA-11"}


# --------------------------------------------------------------------------- header parsing
def _parse_time(value: str | None) -> _dt.time | None:
    if not value:
        return None
    s = str(value).strip().replace(":", "")
    if not s:
        return None
    whole, _, frac = s.partition(".")
    whole = whole.ljust(6, "0")
    micro = int((frac + "000000")[:6]) if frac else 0
    return _dt.time(int(whole[0:2]), int(whole[2:4]), int(whole[4:6]), micro)


def _parse_datetime(value: str | None) -> _dt.datetime | None:
    """DICOM DT (YYYYMMDDHHMMSS.ffffff&ZZXX) -> naive datetime."""
    if not value:
        return None
    s = str(value).strip()
    for sep in ("+", "-"):
        if sep in s[8:]:
            s = s[: 8 + s[8:].index(sep)]
    date = _dt.datetime.strptime(s[:8], "%Y%m%d").date()
    t = _parse_time(s[8:]) or _dt.time(0, 0)
    return _dt.datetime.combine(date, t)


def _rph_item(ds):
    seq = getattr(ds, "RadiopharmaceuticalInformationSequence", None)
    if not seq:
        raise ValueError("PET header has no RadiopharmaceuticalInformationSequence")
    return seq[0]


def tracer_from_header(ds) -> dict:
    """Identify radionuclide/tracer from a PET instance header.

    Half-life is the primary signal (robust to free-text differences); the coded
    radionuclide meaning and the free-text Radiopharmaceutical are kept for QC.
    """
    item = _rph_item(ds)
    half_life = float(getattr(item, "RadionuclideHalfLife", "nan") or "nan")
    code_meaning = ""
    code_seq = getattr(item, "RadionuclideCodeSequence", None)
    if code_seq:
        code_meaning = str(getattr(code_seq[0], "CodeMeaning", ""))
    text = str(getattr(item, "Radiopharmaceutical", "") or "")

    nuclide = None
    if not math.isnan(half_life):
        if abs(half_life - F18_HALF_LIFE_S) / F18_HALF_LIFE_S < 0.05:
            nuclide = "18F"
        elif abs(half_life - GA68_HALF_LIFE_S) / GA68_HALF_LIFE_S < 0.05:
            nuclide = "68Ga"
    if nuclide is None:  # fall back to coded meaning / free text
        blob = (code_meaning + " " + text).lower()
        if "fluor" in blob or "18f" in blob or "f-18" in blob or "f18" in blob:
            nuclide = "18F"
        elif "gallium" in blob or "68ga" in blob or "ga-68" in blob or "ga68" in blob:
            nuclide = "68Ga"
    return {
        "nuclide": nuclide,
        "tracer": TRACER_BY_NUCLIDE.get(nuclide, "unknown"),
        "half_life_s": half_life,
        "radionuclide_code_meaning": code_meaning,
        "radiopharmaceutical_text": text,
    }


def suv_bw_factor(ds) -> tuple[float, dict]:
    """Multiplicative factor converting PET activity (Bq/ml) to body-weight SUV (g/ml).

    SUV = C(Bq/ml) * weight(g) / injected_dose_decay_corrected(Bq)
    Raises ValueError with a readable reason when the header cannot support SUV.
    """
    units = str(getattr(ds, "Units", "")).upper()
    if units not in ("BQML", ""):
        raise ValueError(f"PET Units={units!r}; only BQML is supported (GE/Siemens export Bq/ml)")
    weight_kg = float(getattr(ds, "PatientWeight", 0) or 0)
    if weight_kg <= 0:
        raise ValueError("PatientWeight missing or zero")
    item = _rph_item(ds)
    dose_bq = float(getattr(item, "RadionuclideTotalDose", 0) or 0)
    if dose_bq <= 0:
        raise ValueError("RadionuclideTotalDose missing or zero")
    half_life = float(getattr(item, "RadionuclideHalfLife", 0) or 0)
    if half_life <= 0:
        raise ValueError("RadionuclideHalfLife missing")

    decay_corr = str(getattr(ds, "DecayCorrection", "START")).upper()
    info = {"units": units or "BQML(assumed)", "weight_kg": weight_kg, "dose_MBq": dose_bq / 1e6,
            "half_life_s": half_life, "decay_correction": decay_corr}

    if decay_corr == "ADMIN":
        # images already decay-corrected to injection time: no dose correction needed
        decayed_dose = dose_bq
        info["uptake_min"] = float("nan")
    elif decay_corr == "START":
        # Time-of-day only: de-identification often shifts or drops dates inconsistently between
        # RadiopharmaceuticalStartDateTime and SeriesDate, while clock times survive.
        inj = _parse_time(getattr(item, "RadiopharmaceuticalStartTime", None))
        if inj is None:
            dt_full = _parse_datetime(getattr(item, "RadiopharmaceuticalStartDateTime", None))
            inj = dt_full.time() if dt_full else None
        scan = _parse_time(getattr(ds, "SeriesTime", None)) or _parse_time(getattr(ds, "AcquisitionTime", None))
        if inj is None or scan is None:
            raise ValueError("injection or series time missing")
        secs = lambda t: t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6
        dt = (secs(scan) - secs(inj)) % (24 * 3600)  # wraps injection-before-midnight cases
        if dt > 6 * 3600:
            raise ValueError(f"implausible uptake time {dt / 60:.1f} min")
        decayed_dose = dose_bq * math.exp(-math.log(2) * dt / half_life)
        info["uptake_min"] = dt / 60.0
    else:
        raise ValueError(f"unsupported DecayCorrection={decay_corr!r}")

    factor = weight_kg * 1000.0 / decayed_dose
    info["suv_factor"] = factor
    return factor, info


# --------------------------------------------------------------------------- series I/O
def _is_dicom(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def list_dicom_files(folder: str | Path) -> list[Path]:
    """DICOM files under `folder` (skips LICENSE/readme files that TCIA zips can contain)."""
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.is_file() and _is_dicom(p))


def read_series(folder: str | Path) -> sitk.Image:
    """Read a single-series DICOM folder into a float32 image (rescale slope/intercept applied per slice)."""
    dcm = list_dicom_files(folder)
    if not dcm:
        raise FileNotFoundError(f"no DICOM files under {folder}")
    folder = str(dcm[0].parent)  # zips sometimes nest files one level down
    reader = sitk.ImageSeriesReader()
    ids = reader.GetGDCMSeriesIDs(folder)
    if not ids:
        raise FileNotFoundError(f"no DICOM series in {folder}")
    if len(ids) > 1:
        raise ValueError(f"{folder} contains {len(ids)} series; expected one")
    files = reader.GetGDCMSeriesFileNames(folder, ids[0])
    reader.SetFileNames(files)
    reader.SetOutputPixelType(sitk.sitkFloat32)
    return reader.Execute()


def resample_to(image: sitk.Image, reference: sitk.Image, nearest: bool = False, default: float = 0.0) -> sitk.Image:
    interp = sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear
    return sitk.Resample(image, reference, sitk.Transform(), interp, default, image.GetPixelID())


# --------------------------------------------------------------------------- DICOM-SEG
def _fg(ds, frame_idx: int, seq_name: str):
    """Functional-group item for a frame: per-frame if present, else shared."""
    pf = ds.PerFrameFunctionalGroupsSequence[frame_idx]
    if hasattr(pf, seq_name):
        return getattr(pf, seq_name)[0]
    shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
    if shared and hasattr(shared[0], seq_name):
        return getattr(shared[0], seq_name)[0]
    raise ValueError(f"SEG has no {seq_name}")


def seg_frames_to_image(ds, frames: np.ndarray) -> sitk.Image:
    """Place DICOM-SEG frames (all segments unioned) into a volume with the SEG's own geometry."""
    frames = np.asarray(frames)
    if frames.ndim == 2:
        frames = frames[None]
    n = frames.shape[0]
    iop = [float(v) for v in _fg(ds, 0, "PlaneOrientationSequence").ImageOrientationPatient]
    pm = _fg(ds, 0, "PixelMeasuresSequence")
    row_sp, col_sp = (float(v) for v in pm.PixelSpacing)
    row_dir, col_dir = np.array(iop[:3]), np.array(iop[3:])
    normal = np.cross(row_dir, col_dir)

    ipps = np.array([[float(v) for v in _fg(ds, i, "PlanePositionSequence").ImagePositionPatient]
                     for i in range(n)])
    proj = ipps @ normal
    uniq = np.unique(np.round(proj, 3))

    # slice spacing: explicit tag first; SEG frames are often sparse, so diffs are a fallback only
    dz = float(getattr(pm, "SpacingBetweenSlices", 0) or 0)
    if dz <= 0 and len(uniq) > 1:
        dz = float(np.min(np.diff(uniq)))
    if dz <= 0:
        dz = float(getattr(pm, "SliceThickness", 0) or 0) or 1.0

    z0 = float(uniq.min())
    nz = int(round((uniq.max() - z0) / dz)) + 1
    vol = np.zeros((nz, frames.shape[1], frames.shape[2]), dtype=np.uint8)
    for i in range(n):
        k = int(round((proj[i] - z0) / dz))
        vol[k] |= (frames[i] > 0).astype(np.uint8)

    origin = ipps[int(np.argmin(proj))]
    img = sitk.GetImageFromArray(vol)
    img.SetSpacing((col_sp, row_sp, dz))
    img.SetOrigin(tuple(float(v) for v in origin))
    img.SetDirection(tuple(float(v) for v in np.column_stack([row_dir, col_dir, normal]).ravel()))
    return img


def seg_to_mask(seg_path: str | Path | None, reference: sitk.Image) -> sitk.Image:
    """Decode a DICOM SEG (all segments unioned) and resample it onto `reference` (nearest neighbour).

    Works whether the SEG was drawn on the PET or the CT grid: the SEG gets its own
    geometry from the functional groups and is then resampled onto the PET grid.
    A missing SEG (negative study) yields an all-zero mask.
    """
    if seg_path is None:
        empty = sitk.Image(reference.GetSize(), sitk.sitkUInt8)
        empty.CopyInformation(reference)
        return empty
    ds = pydicom.dcmread(str(seg_path))
    return resample_to(seg_frames_to_image(ds, ds.pixel_array), reference, nearest=True, default=0)


# --------------------------------------------------------------------------- study conversion
def convert_study(pt_dir: Path, ct_dir: Path | None, seg_file: Path | None, out_dir: Path) -> dict:
    """PET/CT/SEG DICOM -> canonical NIfTI trio. Returns a QC dict (raises on hard failures)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    first = pydicom.dcmread(str(list_dicom_files(pt_dir)[0]), stop_before_pixels=True)
    factor, suv_info = suv_bw_factor(first)
    tracer = tracer_from_header(first)

    pet = read_series(pt_dir)
    suv = sitk.Cast(pet * factor, sitk.sitkFloat32)
    sitk.WriteImage(suv, str(out_dir / "SUV.nii.gz"), useCompression=True)

    ct_size = ""
    if ct_dir is not None:
        ct = read_series(ct_dir)
        ct_size = "x".join(map(str, ct.GetSize()))
        ctres = resample_to(ct, suv, nearest=False, default=-1024.0)
        sitk.WriteImage(ctres, str(out_dir / "CTres.nii.gz"), useCompression=True)

    seg = seg_to_mask(seg_file, suv)
    sitk.WriteImage(seg, str(out_dir / "SEG.nii.gz"), useCompression=True)

    suv_arr = sitk.GetArrayViewFromImage(suv)
    seg_arr = sitk.GetArrayViewFromImage(seg)
    vox_ml = float(np.prod(suv.GetSpacing())) / 1000.0
    lesion_vox = int(seg_arr.sum())
    return {
        **suv_info, **tracer,
        "scanner_model": str(getattr(first, "ManufacturerModelName", "")),
        "manufacturer": str(getattr(first, "Manufacturer", "")),
        "pet_size": "x".join(map(str, suv.GetSize())),
        "pet_spacing_mm": "x".join(f"{s:.2f}" for s in suv.GetSpacing()),
        "ct_size": ct_size,
        "suv_max": float(suv_arr.max()),
        "suv_p99": float(np.percentile(suv_arr, 99)),
        "lesion_voxels": lesion_vox,
        "lesion_ml": lesion_vox * vox_ml,
        "suv_max_in_lesion": float(suv_arr[seg_arr > 0].max()) if lesion_vox else float("nan"),
    }
