#!/usr/bin/env python3
"""Acquisition-domain clients + patient-level train/val/test split + DATA_CARD.md."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.audit import contingency  # noqa: E402
from fedpsma.cli import Logger, df_to_markdown  # noqa: E402
from fedpsma.clients import assign_clients, patient_level_split, split_summary  # noqa: E402
from fedpsma.config import add_config_args, load_config, resolve  # noqa: E402


def main():
    ap = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    meta = pd.read_csv(resolve(cfg, "metadata_csv"))
    if "mip_status" in meta:
        meta = meta[meta.mip_status == "ok"].copy()
    meta["lesion_positive"] = meta["lesion_positive"].astype(bool)
    log = Logger(resolve(cfg, "splits_csv").parent / "clients_log.txt")

    c = cfg["clients"]
    meta, mapping = assign_clients(meta, c["keys"], int(c["min_client_studies"]), c["merge_priority"])
    s = cfg["splits"]
    meta = patient_level_split(meta, s["fractions"], int(s["seed"]))
    cols = ["study_id", "patient_id", "study_date", "scanner", "tracer", "client", "split", "lesion_positive"]
    meta[cols].to_csv(resolve(cfg, "splits_csv"), index=False)

    synthetic = bool(meta.get("synthetic", pd.Series([False])).any())
    card = ["# Data card" + (" — SYNTHETIC DATA (pipeline test only)" if synthetic else ""), "",
            f"Studies: {len(meta)} · patients: {meta.patient_id.nunique()} · "
            f"lesion-positive studies: {int(meta.lesion_positive.sum())}", "",
            "Clients are simulated acquisition domains (scanner × tracer) inside one institution's data. "
            "They are not hospitals.", "",
            "## Studies per scanner × tracer", "", df_to_markdown(contingency(meta, "scanner", "tracer")), "",
            "## Client mapping", "", df_to_markdown(mapping, index=False), "",
            "## Split per client (patient-level; no patient appears in two splits)", "",
            df_to_markdown(split_summary(meta)), ""]
    card_path = resolve(cfg, "splits_csv").parent / "DATA_CARD.md"
    card_path.write_text("\n".join(card))
    log("\n".join(card))


if __name__ == "__main__":
    main()
