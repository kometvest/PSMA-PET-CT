#!/usr/bin/env python3
"""Export what the manuscript needs that only a forward pass can produce.

Writes results_main/paper_inference.npz with
  - probability maps for a set of illustrative test studies (centralized and FedAvg, seed 0)
  - a post-hoc decision-threshold sweep over the whole test set for both pooled arms
  - per-case predicted-probability summaries

  python scripts/09_paper_inference.py
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.config import load_config, resolve          # noqa: E402
from fedpsma.model import UNet2D                          # noqa: E402
from fedpsma.seg import MipDataset, predict               # noqa: E402
from fedpsma.metrics import case_metrics                  # noqa: E402

cfg = load_config(None, ["paths.results_dir=results_main"])
out_dir = resolve(cfg, "results_dir")
mip_dir = resolve(cfg, "mip_dir")
splits = pd.read_csv(resolve(cfg, "splits_csv"))
dev = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", dev)

test = splits[splits.split == "test"].reset_index(drop=True)
ds = MipDataset(list(test.study_id), mip_dir)
print("test studies:", len(ds), "pixel mm^2:", ds.unit)

def load(name):
    m = UNet2D(base=int(cfg["train"]["base_channels"]))
    obj = torch.load(out_dir / "models" / f"{name}__s0.pt", map_location="cpu")
    sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    m.load_state_dict(sd)
    return m.to(dev).eval()

probs = {}
for arm in ("centralized", "fedavg"):
    probs[arm] = predict(load(arm), ds, dev)
    print(arm, "probs", probs[arm].shape, "max", float(probs[arm].max()))

client = dict(zip(test.study_id, test.client))
pos = dict(zip(test.study_id, test.lesion_positive.astype(str) == "True"))

# ---- threshold sweep (post hoc; the frozen threshold stays 0.5)
ths = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
sweep = []
for arm in probs:
    for t in ths:
        rows = [case_metrics(probs[arm][i] >= t, ds.masks[i] > 0.5, ds.unit)
                for i in range(len(ds))]
        d = [r["dice"] for r, s in zip(rows, ds.ids) if pos[s]]
        fp_neg = [r["fpv"] for r, s in zip(rows, ds.ids) if not pos[s]]
        sweep.append({"arm": arm, "threshold": t,
                      "dice_pos": float(np.mean(d)),
                      "fp_area_neg": float(np.mean(fp_neg)),
                      "frac_neg_with_fp": float(np.mean([x > 0 for x in fp_neg]))})
        print(f"  {arm:12s} t={t:.2f} dice={np.mean(d):.3f} fp_neg={np.mean(fp_neg):7.0f}")

# ---- per-case probability summaries
percase = []
for i, sid in enumerate(ds.ids):
    m = ds.masks[i] > 0.5
    pc = {"study_id": sid, "client": client[sid], "positive": bool(pos[sid])}
    for arm in probs:
        p = probs[arm][i]
        pc[f"{arm}_pmax"] = float(p.max())
        pc[f"{arm}_pmean_in_gt"] = float(p[m].mean()) if m.any() else None
        pc[f"{arm}_pmean_out"] = float(p[~m].mean())
        pc[f"{arm}_area_pred"] = float((p >= 0.5).sum() * ds.unit)
    pc["gt_area"] = float(m.sum() * ds.unit)
    percase.append(pc)

# ---- pick illustrative studies: per domain, the best / median / worst by centralized Dice
cen_dice = {}
for i, sid in enumerate(ds.ids):
    if pos[sid]:
        cen_dice[sid] = case_metrics(probs["centralized"][i] >= 0.5, ds.masks[i] > 0.5, ds.unit)["dice"]
chosen = []
for cl in sorted(set(test.client)):
    ids = sorted([s for s in cen_dice if client[s] == cl], key=lambda s: cen_dice[s])
    if not ids:
        continue
    chosen += [ids[-1], ids[len(ids) // 2], ids[0]]
neg = [s for s in ds.ids if not pos[s]]
negp = sorted(neg, key=lambda s: -float((probs["centralized"][ds.ids.index(s)] >= 0.5).sum()))
chosen += negp[:2]
idx = [ds.ids.index(s) for s in chosen]
print("illustrative studies:", len(chosen))

np.savez_compressed(
    out_dir / "paper_inference.npz",
    ids=np.array(chosen),
    images=ds.images[idx].astype(np.float16),
    masks=ds.masks[idx].astype(np.uint8),
    prob_centralized=probs["centralized"][idx].astype(np.float16),
    prob_fedavg=probs["fedavg"][idx].astype(np.float16),
    clients=np.array([client[s] for s in chosen]),
    positive=np.array([pos[s] for s in chosen]),
    unit=np.array([ds.unit]),
    sweep=np.array(json.dumps(sweep)),
    percase=np.array(json.dumps(percase)),
)
print("wrote", out_dir / "paper_inference.npz")
