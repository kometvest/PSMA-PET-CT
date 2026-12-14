"""Segmentation-specific pieces: MIP dataset, loss, inference and per-client evaluation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .metrics import case_metrics, summarize


class MipDataset(Dataset):
    """In-memory MIP dataset. Augmentation: left-right flip + mild intensity scaling (train only)."""

    def __init__(self, study_ids: list[str], mip_dir: Path, augment: bool = False, seed: int = 0):
        self.ids = list(study_ids)
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        imgs, msks, units = [], [], []
        for sid in self.ids:
            d = np.load(Path(mip_dir) / f"{sid}.npz")
            imgs.append(d["image"])
            msks.append(d["mask"])
            units.append(float(d["pixel_mm"]) ** 2)
        self.images = np.stack(imgs).astype(np.float32) if imgs else np.zeros((0, 1, 1), np.float32)
        # uint8, not float32: all 597 studies are held in RAM at once, so this is ~0.8 GB -> ~0.2 GB.
        # Converted to float where it is used as a training target.
        self.masks = np.stack(msks).astype(np.uint8) if msks else np.zeros((0, 1, 1), np.uint8)
        self.unit = units[0] if units else 1.0  # mm^2 per MIP pixel

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        x, y = self.images[i], self.masks[i]
        if self.augment:
            if self.rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            x = np.clip(x * self.rng.uniform(0.9, 1.1), 0, 1.5)
        return (torch.from_numpy(np.ascontiguousarray(x))[None],
                torch.from_numpy(np.ascontiguousarray(y))[None].float(), i)


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE plus soft Dice, with Dice computed PER IMAGE and then averaged over the batch.

    The previous version summed over the whole batch, so a study with a large lesion
    dominated the Dice gradient of its batch while small-lesion studies contributed almost
    nothing - a real problem here, where per-study foreground fraction spans ~0.01% to ~7%.
    Averaging per image gives every study equal weight.

    Smoothing (+1) keeps empty-mask studies finite: for those the term reduces to
    1 - 1 / (prob.sum() + 1), a penalty on any predicted foreground, which is what we want
    for the 58 lesion-free studies in the collection.
    """
    prob = torch.sigmoid(logits)
    dims = tuple(range(1, prob.ndim))
    intersection = (prob * target).sum(dim=dims)
    denominator = prob.sum(dim=dims) + target.sum(dim=dims)
    dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss


def make_loader(ds: MipDataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, num_workers=0)


@torch.no_grad()
def predict(model, ds: MipDataset, device: str = "cpu", batch_size: int = 32) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(ds), batch_size):
        x = torch.from_numpy(ds.images[s:s + batch_size])[:, None].to(device)
        out.append(torch.sigmoid(model(x)).cpu().numpy()[:, 0])
    model.train()
    return np.concatenate(out) if out else np.zeros((0,) + ds.images.shape[1:], np.float32)


def evaluate(model, ds: MipDataset, threshold: float = 0.5, device: str = "cpu") -> tuple[dict, list[dict]]:
    probs = predict(model, ds, device)
    cases = []
    for sid, p, m in zip(ds.ids, probs, ds.masks):
        c = case_metrics(p >= threshold, m > 0.5, ds.unit)
        c["study_id"] = sid
        cases.append(c)
    return summarize(cases), cases


def federated_val_dice(val_sets: dict, threshold: float, device: str = "cpu"):
    """Sample-weighted mean of per-client validation Dice (what an FL server can legitimately see)."""
    def score(model) -> float:
        tot, acc = 0, 0.0
        for ds in val_sets.values():
            s, _ = evaluate(model, ds, threshold, device)
            if s["n_pos"] and not np.isnan(s["dice"]):
                acc += s["dice"] * s["n_pos"]
                tot += s["n_pos"]
        return acc / tot if tot else 0.0
    return score


def load_split_ids(splits: pd.DataFrame, client: str, split: str) -> list[str]:
    return splits[(splits.client == client) & (splits.split == split)]["study_id"].tolist()
