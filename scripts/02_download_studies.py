#!/usr/bin/env python3
"""Download PET + CT + SEG DICOM for selected studies (after 01_tcia_audit.py).

Feasibility sprint:  --per-cell 2   (2 studies from every scanner x tracer cell, ~10 studies)
Full dataset:        --all          (~117 GB; prefer the FDAT NIfTI release or the NBIA Data Retriever)

Layout: data/dicom/<study_id>/{PT,CT,SEG_0,SEG_1,...}/*.dcm
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.cli import Logger  # noqa: E402
from fedpsma.config import add_config_args, load_config, resolve  # noqa: E402
from fedpsma.tcia import NBIAClient  # noqa: E402


def main():
    ap = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--per-cell", type=int, help="N studies per scanner x tracer cell")
    g.add_argument("--study-ids", nargs="+", help="explicit study_id values from studies.csv")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    studies = pd.read_csv(resolve(cfg, "audit_dir") / "studies.csv")
    if args.per_cell:
        sampled = []
        for _, group in studies.groupby(["scanner", "tracer"], sort=True):
            sampled.append(
                group.sample(
                    n=min(len(group), args.per_cell),
                    random_state=args.seed
                )
            )
        sel = pd.concat(sampled, ignore_index=True)
    elif args.study_ids:
        sel = studies[studies.study_id.isin(args.study_ids)]
    else:
        sel = studies
    dicom_dir = resolve(cfg, "dicom_dir")
    log = Logger(dicom_dir / "download_log.txt")
    client = NBIAClient(cfg["tcia"]["api_base"])
    log(f"downloading {len(sel)} studies into {dicom_dir}")
    for i, r in enumerate(sel.itertuples(), 1):
        base = dicom_dir / r.study_id

         # Resume-safe: skip studies that already contain PT, CT, and SEG data.
        pt_ok = (base / "PT").exists() and any((base / "PT").glob("*.dcm"))
        ct_ok = (base / "CT").exists() and any((base / "CT").glob("*.dcm"))
        seg_dirs_existing = list(base.glob("SEG_*"))
        seg_ok = any(any(d.glob("*.dcm")) for d in seg_dirs_existing)

        if pt_ok and ct_ok and seg_ok:
           log(f"  [{i}/{len(sel)}] SKIP {r.study_id}  already downloaded")
           continue


        try:
            client.download_series(r.pt_series_uid, base / "PT")
            if isinstance(r.ct_series_uid, str) and r.ct_series_uid:
                client.download_series(r.ct_series_uid, base / "CT")
            segs = [s for s in str(r.seg_series_uids).split(";") if s and s != "nan"]
            for j, s in enumerate(segs):
                client.download_series(s, base / f"SEG_{j}")
            log(f"  [{i}/{len(sel)}] {r.study_id}  {r.scanner} | {r.tracer}  (SEG series: {len(segs)})")
        except Exception as e:  # keep going, report
            log(f"  [{i}/{len(sel)}] FAILED {r.study_id}: {e}")


if __name__ == "__main__":
    main()
