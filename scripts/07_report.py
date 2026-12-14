#!/usr/bin/env python3
"""Results matrix, ΔG table, secondary metrics and figures -> results/REPORT.md."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma import report as R  # noqa: E402
from fedpsma.config import add_config_args, load_config, resolve  # noqa: E402
from fedpsma.model import UNet2D  # noqa: E402
from fedpsma.seg import MipDataset, predict  # noqa: E402


def main():
    ap = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = resolve(cfg, "results_dir")
    df, raw = R.load_runs(out / "runs")
    if df.empty:
        sys.exit("no runs found; run scripts/06_run_experiments.py first")
    splits = pd.read_csv(resolve(cfg, "splits_csv"))
    meta = pd.read_csv(resolve(cfg, "metadata_csv"))
    synthetic = bool(meta.get("synthetic", pd.Series([False])).any())
    note = "  [SYNTHETIC DATA]" if synthetic else ""
    clients = sorted(splits.client.unique())
    seeds = sorted(df.seed.unique())

    t = R.per_seed_tables(df, clients)
    mmean, msd = R.aggregate(t["matrix_seed"], "row")
    gmean, gsd = R.aggregate(t["g_seed"], "heldout")
    # overall = mean over domains within a seed, then mean ± sd across seeds
    g_over = t["g_seed"].drop(columns="heldout").groupby("seed").mean()
    overall = {c: (g_over[c].mean(), g_over[c].std()) for c in g_over.columns}
    t["matrix_seed"].to_csv(out / "matrix_per_seed.csv", index=False)
    t["g_seed"].to_csv(out / "delta_g_per_seed.csv", index=False)

    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    R.fig_dice_by_client(mmean, msd, gmean, gsd, clients, figs / "dice_by_domain.png", note)
    R.fig_delta_g(gmean, gsd, clients, figs / "delta_g.png", note)

    model_path = out / "models" / f"fedavg__s{seeds[0]}.pt"
    if model_path.exists():
        model = UNet2D(1, 1, base=int(cfg["train"]["base_channels"]))
        model.load_state_dict(torch.load(model_path))
        fed = next(r for r in raw if r["name"] == "fedavg" and r["seed"] == seeds[0])
        cases = {c["study_id"]: c for c in fed["cases"]}
        pos = [c for c in fed["cases"] if c["positive"]]
        pick = []
        for cl in clients:  # one positive test case per client, median Dice
            cc = sorted([c for c in pos if c["test_client"] == cl], key=lambda c: c["dice"])
            if cc:
                pick.append(cc[len(cc) // 2]["study_id"])
        ds = MipDataset(pick, resolve(cfg, "mip_dir"))
        probs = dict(zip(pick, predict(model, ds)))
        R.fig_examples(cases, resolve(cfg, "mip_dir"), probs, pick, figs / "fedavg_examples.png")

    n_test = splits[splits.split == "test"].groupby("client").size()
    banner = ("> **SYNTHETIC DATA — pipeline verification only.** These numbers say the code runs and the "
              "evaluation logic is wired correctly. They say nothing about PSMA PET.\n") if synthetic else ""
    md = [f"# Results{note}", "", banner,
          f"Seeds: {list(map(int, seeds))} · clients: {len(clients)} · metric: Dice on 2D coronal MIPs "
          f"(Phase 1). Test studies per client: " + ", ".join(f"{c}: {n}" for c, n in n_test.items()), "",
          "## 1. Results matrix — Dice (mean ± SD over seeds)", "",
          "Rows = how the model was trained; columns = whose test set it was scored on. "
          "*Unseen domain(s)*: Local rows = mean over the other clients' test sets; "
          "Centralized/FedAvg rows = mean over leave-one-domain-out runs scored on the held-out domain.", "",
          R.matrix_markdown(mmean, msd, clients), "",
          "## 2. Primary outcome — ΔG on the unseen domain", "",
          "ΔG(k) = Dice[FedAvg trained without k → k] − mean over j≠k of Dice[Local j → k]. "
          "Computed per seed, then mean ± SD. Positive = federation generalizes better than going it alone.", "",
          R.g_markdown(gmean, gsd, overall), "",
          "![ΔG](figures/delta_g.png)", "",
          "![Dice by domain](figures/dice_by_domain.png)", "",
          "## 3. Secondary metrics (autoPET-style, on MIPs so they are areas, not volumes)", "",
          R.secondary_markdown(df, clients), "",
          "![Examples](figures/fedavg_examples.png)", "",
          "## Reading guide", "",
          "- Dice is averaged over lesion-positive test studies only (autoPET convention); FP area over all.",
          "- Small clients give noisy per-client numbers; read the SD, not just the mean.",
          "- Clients are scanner × tracer domains from ONE institution. Say *acquisition-domain shift*, "
          "not *multi-hospital*, when presenting.", ""]
    (out / "REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
