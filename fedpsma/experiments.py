"""Frozen experiment matrix (PROJECT_FREEZE v0.1).

MUST   centralized            all clients pooled (reference)
MUST   local:<k>              client k alone, one run per client
MUST   fedavg                 all clients federated
MUST   loco_fedavg:<k>        FedAvg on every client except k (k = unseen domain)
SHOULD loco_centralized:<k>   pooled training on every client except k (unseen reference)
SHOULD fedprox                FedAvg + proximal term (mu from config)

Every trained model is evaluated on the *test split of every client*, so all arms
share identical test sets and results line up in one matrix.
Training budget is identical across arms: `train.epochs` local epochs
(FedAvg: epochs / local_epochs_per_round rounds).
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .fl import run_centralized, run_fedavg
from .model import UNet2D
from .seg import (MipDataset, dice_bce_loss, evaluate, federated_val_dice, load_split_ids, make_loader)


# A few ops are missing on the MPS backend depending on the torch build; fall back to CPU
# for those instead of crashing mid-run. Set before any tensor touches the device.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def pick_device(log=print) -> str:
    """CUDA -> MPS (Apple Silicon) -> CPU, logged so every run records what it trained on."""
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    log(f"device: {device}")
    return device


def build_plan(clients: list[str], arms: list[str]) -> list[dict]:
    plan = []
    for arm in arms:
        if arm == "centralized":
            plan.append({"name": "centralized", "arm": arm, "train": clients, "heldout": None})
        elif arm == "fedavg":
            plan.append({"name": "fedavg", "arm": arm, "train": clients, "heldout": None})
        elif arm == "fedprox":
            plan.append({"name": "fedprox", "arm": arm, "train": clients, "heldout": None})
        elif arm == "local":
            plan += [{"name": f"local:{c}", "arm": arm, "train": [c], "heldout": None} for c in clients]
        elif arm in ("loco_fedavg", "loco_centralized"):
            plan += [{"name": f"{arm}:{c}", "arm": arm, "train": [x for x in clients if x != c], "heldout": c}
                     for c in clients]
        else:
            raise ValueError(f"unknown arm {arm}")
    return plan


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _safe(name: str) -> str:
    return name.replace(":", "__").replace("|", "_").replace("/", "-")


class Runner:
    def __init__(self, cfg: dict, splits: pd.DataFrame, mip_dir: Path, out_dir: Path, log=print):
        self.cfg, self.splits, self.mip_dir, self.out_dir, self.log = cfg, splits, mip_dir, out_dir, log
        self.clients = sorted(splits["client"].unique())
        self.device = pick_device(self.log)
        t = cfg["train"]
        if t.get("num_threads"):
            torch.set_num_threads(int(t["num_threads"]))
        self.data = {}
        for c in self.clients:
            for sp in ("train", "val", "test"):
                ids = load_split_ids(splits, c, sp)
                self.data[(c, sp)] = MipDataset(ids, mip_dir, augment=False)

    def _train_set(
        self,
        clients: list[str],
        seed: int,
        exclude_patients: set | None = None,
    ) -> MipDataset:
        df = self.splits[
            self.splits["client"].isin(clients)
            & (self.splits["split"] == "train")
        ].copy()

        if exclude_patients:
            df = df[~df["patient_id"].isin(exclude_patients)]

        return MipDataset(
            df["study_id"].tolist(),
            self.mip_dir,
            augment=True,
            seed = seed,
        )

    def _dataset(
        self,
        client: str,
        split: str,
        exclude_patients: set | None = None,
    ) -> MipDataset:
        df = self.splits[
            (self.splits["client"] == client)
            & (self.splits["split"] == split)
        ].copy()

        if exclude_patients:
            df = df[~df["patient_id"].isin(exclude_patients)]

        return MipDataset(
            df["study_id"].tolist(),
            self.mip_dir,
            augment=False,
        ) 

    def run(self, spec: dict, seed: int) -> dict:
        path = self.out_dir / "runs" / f"{_safe(spec['name'])}__s{seed}.json"
        if path.exists():
            return json.loads(path.read_text())
        t = self.cfg["train"]
        set_seed(seed)
        heldout_patients = set()

        if spec["heldout"] is not None:
            heldout_patients = set(
                self.splits.loc[
                    self.splits["client"] == spec["heldout"],
                    "patient_id"
                ]
            )

        model_fn = lambda: UNet2D(1, 1, base=int(t["base_channels"]))

        val = federated_val_dice(
            {
                c: self._dataset(
                    c,
                    "val",
                    exclude_patients=heldout_patients
                )
                for c in spec["train"]
            },
            t["threshold"],
            self.device,
        )

        t0 = time.time()
        counters = {"steps": 0, "examples": 0}
        if spec["arm"] in ("centralized", "local", "loco_centralized"):
            ds = self._train_set(
                spec["train"],
                seed,
                exclude_patients=heldout_patients,
            )
            train_studies = len(ds)
            dl = make_loader(ds, int(t["batch_size"]), True, seed)
            state, hist = run_centralized(model_fn, dl, int(t["epochs"]), float(t["lr"]), dice_bce_loss,
                                          val, self.device, self.log, spec["name"], counters=counters)
        else:
            loaders = {
                c: make_loader(
                    self._train_set(
                        [c], seed + i,
                        exclude_patients=heldout_patients,
                        ),
                        int(t["batch_size"]),
                        True,
                        seed + i,
                )
                       for i, c in enumerate(spec["train"])
            }
            train_studies = sum(len(dl.dataset) for dl in loaders.values())
            e = int(t["local_epochs_per_round"])
            mu = float(t["fedprox_mu"]) if spec["arm"] == "fedprox" else 0.0
            state, hist = run_fedavg(model_fn, loaders, int(t["epochs"]) // e, e, float(t["lr"]), dice_bce_loss,
                                     val, mu, self.device, self.log, spec["name"], counters=counters)
        model = model_fn().to(self.device)
        model.load_state_dict(state)
        per_client, cases = {}, []
        for c in self.clients:
            summ, cs = evaluate(model, self.data[(c, "test")], t["threshold"], self.device)
            per_client[c] = summ
            cases += [{**x, "test_client": c} for x in cs]
        res = {**spec, "seed": seed, "train_seconds": time.time() - t0, "test": per_client,
               "budget": {**counters, "device": self.device, "epochs": int(t["epochs"]),
                          "batch_size": int(t["batch_size"]), "lr": float(t["lr"]),
                          "train_studies": train_studies,
                          "excluded_patients": len(heldout_patients)},
               "history": hist, "cases": cases}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, default=float))
        if spec["arm"] in ("centralized", "fedavg", "fedprox"):  # keep disk use small
            (self.out_dir / "models").mkdir(parents=True, exist_ok=True)
            torch.save(state, self.out_dir / "models" / f"{_safe(spec['name'])}__s{seed}.pt")
        return res
