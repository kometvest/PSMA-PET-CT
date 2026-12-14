#!/usr/bin/env python3
"""NIfTI (SUV + SEG) -> 2D coronal MIPs (.npz) + QC previews; adds lesion status to metadata.csv."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.cli import Logger  # noqa: E402
from fedpsma.config import add_config_args, load_config, resolve  # noqa: E402
from fedpsma.preprocess import process_study, save_preview  # noqa: E402


def main():
    ap = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    m = cfg["mip"]
    nifti_dir, mip_dir = resolve(cfg, "nifti_dir"), resolve(cfg, "mip_dir")
    log = Logger(mip_dir / "mip_log.txt")
    meta_path = resolve(cfg, "metadata_csv")
    meta = pd.read_csv(meta_path)
    if "convert_status" in meta:
        meta = meta[meta.convert_status == "ok"].copy()

    infos = []
    for i, sid in enumerate(meta.study_id, 1):
        try:
            info = process_study(nifti_dir / sid, mip_dir / f"{sid}.npz", float(m["spacing_mm"]),
                                 int(m["height"]), int(m["width"]), float(m["suv_clip"]))
            info["mip_status"] = "ok"
            if i <= int(m.get("previews", 0)):
                r = meta[meta.study_id == sid].iloc[0]
                save_preview(mip_dir / f"{sid}.npz", mip_dir / "previews" / f"{sid}.png",
                             f"{sid}\n{r.get('scanner', '')} | {r.get('tracer', '')}")
        except Exception as e:
            info = {"mip_status": f"failed: {e}"}
        infos.append({"study_id": sid, **info})
        if i % 50 == 0 or i == len(meta):
            log(f"  MIPs: {i}/{len(meta)}")

    info_df = pd.DataFrame(infos)
    meta = meta.drop(columns=[c for c in info_df.columns if c != "study_id" and c in meta.columns])
    meta = meta.merge(info_df, on="study_id", how="left")
    meta.to_csv(meta_path, index=False)
    ok = meta[meta.mip_status == "ok"]
    lost = int((ok.lesion_px_lost_to_crop > 0).sum())
    log(f"MIPs ok: {len(ok)}/{len(meta)}; lesion-positive: {int(ok.lesion_positive.sum())}; "
        f"studies with lesion pixels cropped away: {lost}")
    if lost:
        log("  -> increase mip.height or check orientation for those studies (see metadata.csv)")


if __name__ == "__main__":
    main()
