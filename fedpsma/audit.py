"""Metadata-only feasibility audit of the TCIA collection.

Downloads ONE PET DICOM instance per study (a few hundred kB each, ~100-200 MB total)
instead of the 117 GB collection, reads tracer/scanner/SUV fields from the header,
and builds the scanner x tracer contingency table that decides the client design.
"""
from __future__ import annotations

import io
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pydicom

from .dicom_io import suv_bw_factor, tracer_from_header


def scanner_short(model: str, aliases: dict | None) -> str:
    m = (model or "").lower()
    for key, short in (aliases or {}).items():
        if key.lower() in m:
            return short
    return re.sub(r"\s+", "-", model.strip()) or "unknown"


def make_study_id(patient_id: str, study_date: str, study_uid: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "-", str(patient_id))
    return f"{safe}__{study_date or 'nodate'}__{str(study_uid)[-8:]}"


def header_record(raw: bytes) -> dict:
    ds = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True, force=True)
    rec = {
        "patient_id": str(getattr(ds, "PatientID", "")),
        "study_uid": str(getattr(ds, "StudyInstanceUID", "")),
        "pt_series_uid": str(getattr(ds, "SeriesInstanceUID", "")),
        "study_date": str(getattr(ds, "StudyDate", "")),
        "manufacturer": str(getattr(ds, "Manufacturer", "")),
        "scanner_model": str(getattr(ds, "ManufacturerModelName", "")),
        "pet_rows": int(getattr(ds, "Rows", 0) or 0),
        "pet_cols": int(getattr(ds, "Columns", 0) or 0),
        "pet_pixel_mm": float(getattr(ds, "PixelSpacing", [0])[0] or 0),
        "pet_slice_mm": float(getattr(ds, "SliceThickness", 0) or 0),
        "reconstruction": str(getattr(ds, "ReconstructionMethod", "")),
    }
    rec.update(tracer_from_header(ds))
    try:
        _, info = suv_bw_factor(ds)
        rec.update({k: info[k] for k in ("weight_kg", "dose_MBq", "uptake_min", "decay_correction")})
        rec["suv_ok"], rec["suv_error"] = True, ""
    except ValueError as e:
        rec["suv_ok"], rec["suv_error"] = False, str(e)
    return rec


def fetch_pet_headers(client, pt_series: pd.DataFrame, cache_dir: Path, workers: int = 6, log=print) -> pd.DataFrame:
    """One header per PET series; raw instances cached in cache_dir so reruns are free."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    def one(series_uid: str) -> dict:
        path = cache_dir / f"{series_uid}.dcm"
        if not path.exists():
            sops = client.get_sop_uids(series_uid)
            if not sops:
                raise RuntimeError(f"no instances in series {series_uid}")
            path.write_bytes(client.get_single_image(series_uid, sops[0]))
        return header_record(path.read_bytes())

    rows, errors = [], []
    uids = list(pt_series["SeriesInstanceUID"])
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, u): u for u in uids}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rows.append(fut.result())
            except Exception as e:  # keep going; report at the end
                errors.append({"pt_series_uid": futs[fut], "error": str(e)})
            if i % 50 == 0 or i == len(uids):
                log(f"  headers: {i}/{len(uids)} (errors: {len(errors)})")
    if errors:
        pd.DataFrame(errors).to_csv(cache_dir.parent / "header_errors.csv", index=False)
    return pd.DataFrame(rows)


def build_study_table(series: pd.DataFrame, headers: pd.DataFrame, aliases: dict | None) -> pd.DataFrame:
    """One row per study: PET header fields + the CT and SEG series that belong to it."""
    s = series.rename(columns={"StudyInstanceUID": "study_uid", "SeriesInstanceUID": "series_uid"})
    by_mod = {m: g for m, g in s.groupby("Modality")}

    def first_uid(mod: str) -> dict:
        g = by_mod.get(mod)
        return {} if g is None else g.groupby("study_uid")["series_uid"].agg(list).to_dict()

    ct, seg = first_uid("CT"), first_uid("SEG")
    n_pt = s[s["Modality"] == "PT"].groupby("study_uid").size().to_dict()

    df = headers.copy()
    # keep one PET series per study (the first); flag studies that had more
    df = df.sort_values("pt_series_uid").drop_duplicates("study_uid", keep="first")
    df["n_pt_series"] = df["study_uid"].map(n_pt).fillna(0).astype(int)
    df["ct_series_uid"] = df["study_uid"].map(lambda u: (ct.get(u) or [""])[0])
    df["n_ct_series"] = df["study_uid"].map(lambda u: len(ct.get(u) or []))
    df["seg_series_uids"] = df["study_uid"].map(lambda u: ";".join(seg.get(u) or []))
    df["n_seg_series"] = df["study_uid"].map(lambda u: len(seg.get(u) or []))
    df["scanner"] = df["scanner_model"].map(lambda m: scanner_short(m, aliases))
    df["study_id"] = [make_study_id(p, d, u) for p, d, u in zip(df.patient_id, df.study_date, df.study_uid)]
    cols = ["study_id", "patient_id", "study_date", "scanner", "scanner_model", "manufacturer", "tracer",
            "nuclide", "half_life_s", "radiopharmaceutical_text", "suv_ok", "suv_error", "weight_kg",
            "dose_MBq", "uptake_min", "decay_correction", "pet_rows", "pet_cols", "pet_pixel_mm",
            "pet_slice_mm", "reconstruction", "study_uid", "pt_series_uid", "n_pt_series",
            "ct_series_uid", "n_ct_series", "seg_series_uids", "n_seg_series"]
    return df[[c for c in cols if c in df.columns]].sort_values(["patient_id", "study_date"]).reset_index(drop=True)


def contingency(studies: pd.DataFrame, row: str = "scanner", col: str = "tracer", unit: str = "study") -> pd.DataFrame:
    if unit == "patient":
        t = studies.groupby([row, col])["patient_id"].nunique().unstack(fill_value=0)
    else:
        t = pd.crosstab(studies[row], studies[col])
    t.loc["Total"] = t.sum()
    t["Total"] = t.sum(axis=1)
    return t


def audit_flags(studies: pd.DataFrame) -> dict:
    per_patient = studies.groupby("patient_id")
    cells = studies.assign(cell=studies["scanner"] + "|" + studies["tracer"])
    return {
        "studies": len(studies),
        "patients": studies["patient_id"].nunique(),
        "patients_with_multiple_studies": int((per_patient.size() > 1).sum()),
        "patients_spanning_multiple_cells": int((cells.groupby("patient_id")["cell"].nunique() > 1).sum()),
        "studies_unknown_tracer": int((studies["tracer"] == "unknown").sum()),
        "studies_suv_not_computable": int((~studies["suv_ok"].astype(bool)).sum()),
        "studies_without_ct": int((studies["n_ct_series"] == 0).sum()),
        "studies_without_seg": int((studies["n_seg_series"] == 0).sum()),
        "studies_with_multiple_pet": int((studies["n_pt_series"] > 1).sum()),
    }
