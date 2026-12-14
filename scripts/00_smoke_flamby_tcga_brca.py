#!/usr/bin/env python3
"""Smoke test of the FL engine on FLamby's Fed-TCGA-BRCA (tabular survival, 6 real regions).

Runs centralized / local-only / FedAvg / leave-one-center-out FedAvg with the SAME engine
(fedpsma.fl) used for PSMA, so FL bugs can be separated from imaging-pipeline bugs.

Data: FLamby's preprocessed TCGA-BRCA table (1,088 patients, 39 covariates, 6 centers),
fetched from the FLamby GitHub repo (MIT). The underlying TCGA data follow the NCI GDC
data-use terms; by running this script you accept those terms.
Reference setup mirrors FLamby: linear Cox model, Adam lr 0.1, batch 8, 30 epochs.
One deviation: age is divided by 100 (a fixed constant, so no data statistics are shared).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.cli import Logger, df_to_markdown  # noqa: E402
from fedpsma.experiments import set_seed  # noqa: E402
from fedpsma.fl import run_centralized, run_fedavg  # noqa: E402
from fedpsma.flamby_tcga import cindex, cox_loss, load, tensors  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/flamby_tcga_brca")
    ap.add_argument("--out", default="results/smoke_flamby")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root / args.out
    log = Logger(out / "log.txt")
    df = load(root / args.data_dir)
    centers = [int(c) for c in sorted(df.center.unique())]
    log(f"Fed-TCGA-BRCA: {len(df)} patients, centers {centers}")
    log(df.groupby(["center", "part"]).size().unstack().to_string())

    model_fn = lambda: nn.Linear(39, 1)
    loader = lambda d, seed: DataLoader(TensorDataset(*tensors(d)), batch_size=8, shuffle=True,
                                        generator=torch.Generator().manual_seed(int(seed)))
    train = df[df.part == "train"]
    test = {c: df[(df.part == "test") & (df.center == c)] for c in centers}
    rows = []

    def evaluate(name, state, seed, heldout=None):
        m = model_fn()
        m.load_state_dict(state)
        for c in centers:
            rows.append({"name": name, "seed": seed, "heldout": heldout, "test_center": c, "cindex": cindex(m, test[c])})
        rows.append({"name": name, "seed": seed, "heldout": heldout, "test_center": "pooled",
                     "cindex": cindex(m, df[df.part == "test"])})

    for seed in args.seeds:
        log(f"--- seed {seed}")
        set_seed(seed)
        st, _ = run_centralized(model_fn, loader(train, seed), args.epochs, 0.1, cox_loss, log=lambda *a: None)
        evaluate("centralized", st, seed)
        for c in centers:
            set_seed(seed)
            st, _ = run_centralized(model_fn, loader(train[train.center == c], seed), args.epochs, 0.1, cox_loss,
                                    log=lambda *a: None)
            evaluate(f"local:{c}", st, seed)
        set_seed(seed)
        st, _ = run_fedavg(model_fn, {c: loader(train[train.center == c], seed + c) for c in centers},
                           args.epochs, 1, 0.1, cox_loss, log=lambda *a: None)
        evaluate("fedavg", st, seed)
        for k in centers:
            set_seed(seed)
            st, _ = run_fedavg(model_fn, {c: loader(train[train.center == c], seed + c) for c in centers if c != k},
                               args.epochs, 1, 0.1, cox_loss, log=lambda *a: None)
            evaluate(f"loco_fedavg:{k}", st, seed, heldout=k)

    res = pd.DataFrame(rows)
    res.to_csv(out / "cindex_long.csv", index=False)
    # headline: pooled test C-index, mean ± sd over seeds
    pooled = res[res.test_center == "pooled"].copy()
    pooled["family"] = pooled["name"].str.split(":").str[0]
    head = pooled.groupby(["family", "seed"]).cindex.mean().groupby("family").agg(["mean", "std"])
    head = head.reindex(["centralized", "fedavg", "local", "loco_fedavg"]).dropna(how="all")
    per_center = res[(res.test_center != "pooled") & res.name.isin(["centralized", "fedavg"] +
                                                                    [f"local:{c}" for c in centers])]
    own = per_center[per_center.name.str.startswith("local:")].copy()
    own = own[own.name == "local:" + own.test_center.astype(str)]
    mat = pd.concat([per_center[per_center.name.isin(["centralized", "fedavg"])].assign(row=lambda d: d.name),
                     own.assign(row="local (own center)")])
    mat = mat.groupby(["row", "test_center"]).cindex.mean().unstack()
    loco = res[(res.name.str.startswith("loco_fedavg")) & (res.test_center == res.heldout)]
    loco = loco.groupby("test_center").cindex.agg(["mean", "std"])

    md = ["# FLamby Fed-TCGA-BRCA smoke test", "",
          f"Seeds: {args.seeds}. Linear Cox model, Adam lr 0.1, batch 8, {args.epochs} epochs "
          f"(FedAvg: {args.epochs} rounds x 1 local epoch). Age scaled by 1/100.", "",
          "## Pooled test C-index (mean ± SD over seeds; 'local' = average of the 6 local models)", "",
          df_to_markdown(head.round(3)), "",
          "## Per-center test C-index (mean over seeds)", "", df_to_markdown(mat.round(3)), "",
          "## FedAvg trained without center k, tested on k", "", df_to_markdown(loco.round(3)), "",
          "Pass criteria: every arm runs; centralized and FedAvg pooled C-index clearly above 0.5 and "
          "within a few points of each other. Small centers (5: 11 test patients) are noisy by design.", ""]
    (out / "SMOKE_TEST.md").write_text("\n".join(md))
    log("\n".join(md))


if __name__ == "__main__":
    main()
