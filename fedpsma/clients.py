"""Acquisition-domain clients and leakage-free patient-level splits.

Clients are *simulated*: each one is a scanner x tracer acquisition domain inside a
single-institution dataset. They stand in for hospitals but are not hospitals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def assign_clients(meta: pd.DataFrame, keys=("scanner", "tracer"), min_size: int = 60,
                   merge_priority: str = "tracer") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map every study to a client.

    1. Each non-empty scanner x tracer cell is a candidate domain.
    2. Cells with >= min_size studies become clients (largest first).
    3. Smaller cells merge into the largest client sharing `merge_priority`
       (default: same tracer), else the other key, else into a pooled 'mixed' client.
    Returns (meta with a `client` column, mapping table).
    """
    keys = list(keys)
    other = [k for k in keys if k != merge_priority]
    cells = meta.groupby(keys).size().rename("n").reset_index().sort_values("n", ascending=False)
    big = cells[cells.n >= min_size].copy()
    small = cells[cells.n < min_size].copy()

    def label(row) -> str:
        return "|".join(str(row[k]) for k in keys)

    big["client"] = big.apply(label, axis=1)
    big["reason"] = f">= {min_size} studies"
    rows = big.to_dict("records")

    mixed_rows = []
    for _, r in small.iterrows():
        target = None
        for k in [merge_priority] + other:
            cand = big[big[k] == r[k]]
            if len(cand):
                target = cand.iloc[0]["client"]
                reason = f"merged (< {min_size}) into largest client with same {k}"
                break
        rec = r.to_dict()
        if target is None:
            rec.update(client="mixed", reason=f"no client shares {keys}; pooled")
            mixed_rows.append(rec)
        else:
            rec.update(client=target, reason=reason)
            rows.append(rec)
    rows += mixed_rows
    mapping = pd.DataFrame(rows)[keys + ["n", "client", "reason"]]

    lut = {tuple(r[k] for k in keys): r["client"] for r in mapping.to_dict("records")}
    out = meta.copy()
    out["client"] = [lut[tuple(v)] for v in out[keys].itertuples(index=False, name=None)]
    if out["client"].nunique() < 2:
        raise ValueError("fewer than 2 clients after merging; lower clients.min_client_studies")
    return out, mapping


def patient_level_split(meta: pd.DataFrame, fractions: dict, seed: int) -> pd.DataFrame:
    """Assign train/val/test per PATIENT so no patient crosses splits (or leaks across clients).

    Stratified by (client of the patient's first study, any lesion-positive study).
    """
    rng = np.random.default_rng(seed)
    order = meta.sort_values(["patient_id", "study_date", "study_id"])
    pat = order.groupby("patient_id").agg(client=("client", "first"),
                                          positive=("lesion_positive", "max")).reset_index()
    names = list(fractions)
    fr = np.array([fractions[k] for k in names], dtype=float)
    fr = fr / fr.sum()
    split_of = {}
    for _, g in pat.groupby(["client", "positive"]):
        ids = g["patient_id"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        counts = np.floor(fr * n).astype(int)
        # hand leftovers to the splits with the largest remainders (largest-remainder rounding)
        rem = fr * n - counts
        for idx in np.argsort(-rem, kind="stable")[: n - counts.sum()]:
            counts[idx] += 1
        start = 0
        for name, c in zip(names, counts):
            for pid in ids[start:start + c]:
                split_of[pid] = name
            start += c
    out = meta.copy()
    out["split"] = out["patient_id"].map(split_of)
    assert out.groupby("patient_id")["split"].nunique().max() == 1, "patient leakage across splits"
    return out


def split_summary(meta: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(meta["client"], meta["split"])
    t["lesion_pos_%"] = (meta.groupby("client")["lesion_positive"].mean() * 100).round(1)
    t["patients"] = meta.groupby("client")["patient_id"].nunique()
    return t
