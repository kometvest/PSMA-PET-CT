#!/usr/bin/env python3
"""DICOM -> canonical NIfTI (SUV, CTres, SEG on the PET grid) + per-study QC.

Reads data/dicom/<study_id>/{PT,CT,SEG_*} and data/audit/studies.csv.
Writes data/nifti/<study_id>/{SUV,CTres,SEG}.nii.gz and data/metadata.csv (audit fields + QC).

If you downloaded the FDAT NIfTI release instead, skip this script: place each study as
data/nifti/<study_id>/SUV.nii.gz + SEG.nii.gz and build data/metadata.csv with at least
study_id, patient_id, study_date, scanner, tracer.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.cli import Logger  # noqa: E402
from fedpsma.config import add_config_args, load_config, resolve  # noqa: E402
from fedpsma.dicom_io import convert_study, list_dicom_files, seg_to_mask  # noqa: E402


def main():
    ap = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    dicom_dir, nifti_dir = resolve(cfg, "dicom_dir"), resolve(cfg, "nifti_dir")
    log = Logger(nifti_dir / "convert_log.txt")
    audit = pd.read_csv(resolve(cfg, "audit_dir") / "studies.csv").set_index("study_id")

    rows = []
    for sdir in sorted(p for p in dicom_dir.iterdir() if p.is_dir()):
        sid = sdir.name
        out = nifti_dir / sid
        seg_dirs = sorted(sdir.glob("SEG_*"))
        seg_files = [f for d in seg_dirs for f in list_dicom_files(d)]
        try:
            if (out / "SUV.nii.gz").exists() and not args.overwrite:
                qc = {"note": "exists"}
            else:
                qc = convert_study(sdir / "PT", sdir / "CT" if (sdir / "CT").exists() else None,
                                   seg_files[0] if seg_files else None, out)
                if len(seg_files) > 1:  # union any additional SEG objects
                    ref = sitk.ReadImage(str(out / "SUV.nii.gz"))
                    m = sitk.ReadImage(str(out / "SEG.nii.gz"))
                    for f in seg_files[1:]:
                        m = sitk.Or(m, seg_to_mask(f, ref))
                    sitk.WriteImage(m, str(out / "SEG.nii.gz"), useCompression=True)
                    qc["n_seg_objects"] = len(seg_files)
            status = "ok"
        except Exception as e:
            qc, status = {"error": str(e)}, "failed"
        rec = {"study_id": sid, "convert_status": status, **qc}
        if sid in audit.index:
            a = audit.loc[sid]
            rec.update({k: a[k] for k in ("patient_id", "study_date", "scanner", "tracer") if k in a})
        rows.append(rec)
        log(f"  {status:6s} {sid}  " + (f"lesion_ml={qc.get('lesion_ml', float('nan')):.1f} "
                                        f"suv_max={qc.get('suv_max', float('nan')):.1f}" if status == "ok" else qc.get("error", "")))

    meta = pd.DataFrame(rows)
    meta.to_csv(resolve(cfg, "metadata_csv"), index=False)
    log(f"wrote {resolve(cfg, 'metadata_csv')}: {len(meta)} studies, {int((meta.convert_status == 'ok').sum())} ok")


if __name__ == "__main__":
    main()
