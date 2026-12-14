#!/usr/bin/env python3
"""Day 1-5 feasibility audit: metadata only, no 117 GB download.

1. Lists every series in the TCIA collection (PT / CT / SEG).
2. Downloads ONE PET instance per study and reads tracer, scanner and SUV fields from its header.
3. Writes the study table, scanner x tracer contingency tables (studies and patients),
   red flags, and the client mapping implied by the current config.

Outputs (data/audit/): series.csv, studies.csv, AUDIT.md, headers/ (cached single instances)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.audit import audit_flags, build_study_table, contingency, fetch_pet_headers  # noqa: E402
from fedpsma.cli import Logger, df_to_markdown  # noqa: E402
from fedpsma.clients import assign_clients  # noqa: E402
from fedpsma.config import add_config_args, load_config, resolve  # noqa: E402
from fedpsma.tcia import NBIAClient  # noqa: E402


def main():
    ap = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--api-base", default=None, help="override tcia.api_base")
    ap.add_argument("--guest-token", action="store_true", help="fetch an anonymous OAuth token (NBIA v2)")
    ap.add_argument("--limit", type=int, default=0, help="audit only the first N PET series (quick test)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = resolve(cfg, "audit_dir")
    log = Logger(out / "audit_log.txt")

    token = NBIAClient.guest_token() if args.guest_token else None
    client = NBIAClient(args.api_base or cfg["tcia"]["api_base"], token=token)
    coll = cfg["tcia"]["collection"]

    series_csv = out / "series.csv"
    if series_csv.exists():
        series = pd.read_csv(series_csv)
        log(f"series table: {len(series)} rows (cached)")
    else:
        log(f"querying series for {coll} ...")
        series = pd.DataFrame(client.get_series(coll))
        if series.empty:
            sys.exit("TCIA returned no series. Check the collection name / API base / network.")
        series.to_csv(series_csv, index=False)
    log(series.groupby("Modality").agg(series=("SeriesInstanceUID", "count"),
                                       studies=("StudyInstanceUID", "nunique"),
                                       patients=("PatientID", "nunique")).to_string())
    if "FileSize" in series:
        log(f"total size: {series['FileSize'].sum() / 1e9:.1f} GB")

    pt = series[series["Modality"] == "PT"]
    if args.limit:
        pt = pt.head(args.limit)
    log(f"reading one header from each of {len(pt)} PET series ...")
    headers = fetch_pet_headers(client, pt, out / "headers", workers=int(cfg["tcia"]["workers"]), log=log)
    studies = build_study_table(series, headers, cfg.get("scanner_aliases"))
    studies.to_csv(out / "studies.csv", index=False)

    flags = audit_flags(studies)
    ct_studies = contingency(studies, "scanner", "tracer", "study")
    ct_patients = contingency(studies, "scanner", "tracer", "patient")
    ccfg = cfg["clients"]
    _, mapping = assign_clients(studies, ccfg["keys"], int(ccfg["min_client_studies"]), ccfg["merge_priority"])

    md = [f"# Feasibility audit — {coll}", "",
          "Metadata-only: one PET DICOM header per study. Lesion status is filled in later by 04_make_mips.py.", "",
          "## Studies per scanner × tracer (THE number that decides the client design)", "",
          df_to_markdown(ct_studies), "",
          "## Patients per scanner × tracer", "",
          "A patient with studies in two cells is counted in both, so the Total row can exceed the patient count.", "",
          df_to_markdown(ct_patients), "",
          "## Client mapping under the current config "
          f"(min_client_studies={ccfg['min_client_studies']}, merge_priority={ccfg['merge_priority']})", "",
          df_to_markdown(mapping, index=False), "",
          "## Red flags", "", "\n".join(f"- {k.replace('_', ' ')}: **{v}**" for k, v in flags.items()), "",
          "## Header QC", "",
          f"- Radiopharmaceutical free text seen: {sorted(studies['radiopharmaceutical_text'].dropna().unique())[:10]}",
          f"- Scanner model strings seen: {sorted(studies['scanner_model'].unique())}",
          f"- SUV not computable (see suv_error in studies.csv): {flags['studies_suv_not_computable']}",
          f"- Uptake time (min): median {studies['uptake_min'].median():.0f}, "
          f"IQR {studies['uptake_min'].quantile(.25):.0f}–{studies['uptake_min'].quantile(.75):.0f}", "",
          "## Go/No-Go inputs (Sep 25)", "",
          "- [ ] Every client has enough studies for a patient-level 70/10/20 split (>= ~12 test studies)",
          "- [ ] Patients spanning several cells are few enough that patient-level splitting stays balanced",
          "- [ ] SUV computable for (nearly) all studies",
          "- [ ] 5–10 sample studies convert cleanly (02 → 03 → 04), masks align on the previews", ""]
    (out / "AUDIT.md").write_text("\n".join(md))
    log("\n".join(md))


if __name__ == "__main__":
    main()
