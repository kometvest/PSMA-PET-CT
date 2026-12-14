"""FLamby Fed-TCGA-BRCA helpers shared by the smoke tests (engine and Flower versions).

Data: FLamby's preprocessed TCGA-BRCA table (1,088 patients, 39 covariates, 6 regional centers),
fetched from the FLamby repository (MIT). Underlying TCGA data follow the NCI GDC data-use terms.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .metrics import concordance_index

BASE = "https://raw.githubusercontent.com/owkin/FLamby/main/flamby/datasets/fed_tcga_brca/"
FILES = {"brca.csv": BASE + "brca.csv", "train_test_split.csv": BASE + "dataset_creation_scripts/train_test_split.csv"}


def cox_loss(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Negative Cox partial log-likelihood (Breslow), same convention as FLamby's BaselineLoss."""
    s, e, t = scores.squeeze(1), truth[:, 0], truth[:, 1]
    order = torch.argsort(t, descending=True)
    s, e = s[order], e[order]
    return ((torch.logcumsumexp(s, dim=0) - s) * e).mean()


def load(data_dir: Path) -> pd.DataFrame:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not (data_dir / name).exists():
            urllib.request.urlretrieve(url, data_dir / name)
    df = pd.read_csv(data_dir / "brca.csv")
    split = pd.read_csv(data_dir / "train_test_split.csv").set_index("pid")
    df = df.join(split, on="pid", how="inner")  # FLamby uses only pids listed in the split file
    df["center"] = df["fold2"].str.split("_").str[1].astype(int)
    df["part"] = df["fold2"].str.split("_").str[0]
    return df


def tensors(df: pd.DataFrame):
    x = torch.tensor(df.iloc[:, 1:40].to_numpy(np.float32))
    x[:, 0] /= 100.0  # age in years -> fixed scale; raw age with lr 0.1 made pooled training unstable
    y = torch.tensor(df[["E", "T"]].to_numpy(np.float32))
    return x, y


@torch.no_grad()
def cindex(model, df: pd.DataFrame) -> float:
    x, y = tensors(df)
    score = model(x).squeeze(1).numpy()
    return concordance_index(y[:, 1].numpy(), score, y[:, 0].numpy())
