"""Turn run JSONs into the three frozen outputs: results matrix, ΔG table, figures.

Primary outcome (per held-out domain k, paired by seed):
    ΔG(k)  = Dice[FedAvg trained without k, tested on k] - mean_{j≠k} Dice[Local_j, tested on k]
Secondary:
    Gap_in(k)     = Dice[Centralized on k]            - Dice[FedAvg on k]           (seen domains)
    Gap_unseen(k) = Dice[Centralized without k, on k] - Dice[FedAvg without k, on k]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load_runs(run_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    rows, raw = [], []
    for p in sorted(run_dir.glob("*.json")):
        r = json.loads(p.read_text())
        raw.append(r)
        for c, s in r["test"].items():
            rows.append({"name": r["name"], "arm": r["arm"], "heldout": r["heldout"], "seed": r["seed"],
                         "train_clients": "+".join(r["train"]), "test_client": c, **s})
    return pd.DataFrame(rows), raw


def _esc(label) -> str:
    return str(label).replace("|", "\\|")  # client ids contain '|', which would split markdown cells


def _fmt(m: float, s: float, digits: int = 3) -> str:
    if np.isnan(m):
        return "–"
    return f"{m:.{digits}f} ± {s:.{digits}f}" if not np.isnan(s) else f"{m:.{digits}f}"


def per_seed_tables(df: pd.DataFrame, clients: list[str]) -> dict[str, pd.DataFrame]:
    """Compute every derived quantity per seed first, then aggregate (keeps pairing by seed)."""
    d = df.set_index(["name", "seed", "test_client"])["dice"]
    seeds = sorted(df.seed.unique())
    names = set(df.name)
    mrows, grows = [], []
    for s in seeds:
        get = lambda n, c: d.get((n, s, c), np.nan)
        # ---- matrix rows
        for c in clients:
            if f"local:{c}" in names:
                vals = {k: get(f"local:{c}", k) for k in clients}
                unseen = np.nanmean([vals[k] for k in clients if k != c])
                mrows.append({"row": f"Local {c}", "seed": s, **vals, "all_mean": np.nanmean(list(vals.values())),
                              "unseen": unseen})
        for n, label, loco in [("centralized", "Centralized", "loco_centralized"), ("fedavg", "FedAvg", "loco_fedavg"),
                               ("fedprox", "FedProx", None)]:
            if n in names:
                vals = {k: get(n, k) for k in clients}
                unseen = np.nanmean([get(f"{loco}:{k}", k) for k in clients]) if loco and f"{loco}:{clients[0]}" in names else np.nan
                mrows.append({"row": label, "seed": s, **vals, "all_mean": np.nanmean(list(vals.values())),
                              "unseen": unseen})
        # ---- ΔG rows
        for k in clients:
            fl = get(f"loco_fedavg:{k}", k)
            loc = np.nanmean([get(f"local:{j}", k) for j in clients if j != k])
            cl = get(f"loco_centralized:{k}", k)
            grows.append({"heldout": k, "seed": s, "fedavg_loco": fl, "local_unseen_mean": loc, "delta_g": fl - loc,
                          "central_loco": cl, "gap_unseen": cl - fl,
                          "central_seen": get("centralized", k), "fedavg_seen": get("fedavg", k),
                          "gap_in": get("centralized", k) - get("fedavg", k)})
    return {"matrix_seed": pd.DataFrame(mrows), "g_seed": pd.DataFrame(grows)}


def aggregate(t: pd.DataFrame, key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    num = t.drop(columns=["seed"]).groupby(key, sort=False)
    return num.mean(numeric_only=True), num.std(numeric_only=True)


def matrix_markdown(mean: pd.DataFrame, sd: pd.DataFrame, clients: list[str]) -> str:
    cols = clients + ["all_mean", "unseen"]
    head = ["Training \\ Test"] + [_esc(c) for c in clients] + ["Mean (all test sets)", "Unseen domain(s)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in mean.index:
        lines.append("| " + " | ".join([_esc(r)] + [_fmt(mean.loc[r, c], sd.loc[r, c]) for c in cols]) + " |")
    return "\n".join(lines)


def g_markdown(mean: pd.DataFrame, sd: pd.DataFrame, overall: dict) -> str:
    head = ["Held-out domain k", "FedAvg w/o k → k", "Local j≠k → k (mean)", "**ΔG**",
            "Centralized w/o k → k", "Gap unseen", "Gap seen (Central − FedAvg on k)"]
    cols = ["fedavg_loco", "local_unseen_mean", "delta_g", "central_loco", "gap_unseen", "gap_in"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for k in mean.index:
        lines.append("| " + " | ".join([_esc(k)] + [_fmt(mean.loc[k, c], sd.loc[k, c]) for c in cols]) + " |")
    lines.append("| **Mean over domains** | " + " | ".join(_fmt(*overall[c]) for c in cols) + " |")
    return "\n".join(lines)


def secondary_markdown(df: pd.DataFrame, clients: list[str]) -> str:
    """FPA/FNA (MIP areas, mm²) averaged over clients, then seeds, for the headline arms."""
    rows = []
    sel = [("Centralized", df.name == "centralized"), ("FedAvg", df.name == "fedavg"),
           ("Local (own domain)", (df.arm == "local") & (df.name == "local:" + df.test_client)),
           ("Local (other domains)", (df.arm == "local") & (df.name != "local:" + df.test_client)),
           ("FedAvg w/o k → k", (df.arm == "loco_fedavg") & (df.heldout == df.test_client))]
    for label, m in sel:
        g = df[m].groupby("seed")[["dice", "fpv", "fnv"]].mean()
        if len(g):
            rows.append(f"| {label} | {_fmt(g.dice.mean(), g.dice.std())} | "
                        f"{_fmt(g.fpv.mean(), g.fpv.std(), 0)} | {_fmt(g.fnv.mean(), g.fnv.std(), 0)} |")
    return "\n".join(["| Arm | Dice | FP area (mm²) | FN area (mm²) |", "|---|---|---|---|"] + rows)


# --------------------------------------------------------------------------- figures
def short_label(client: str) -> str:
    """'Siemens-TruePoint|68Ga-PSMA-11' -> 'TruePoint\n68Ga' for axis ticks (full ids stay in the tables)."""
    parts = client.split("|")
    if len(parts) != 2:
        return client.replace("|", "\n")
    scanner, tracer = parts
    for prefix in ("Siemens-", "GE-"):
        scanner = scanner.replace(prefix, "")
    return f"{scanner}\n{tracer.split('-')[0]}"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_dice_by_client(mean: pd.DataFrame, sd: pd.DataFrame, gmean: pd.DataFrame, gsd: pd.DataFrame,
                       clients: list[str], out: Path, title_note: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(clients))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160, sharey=True)
    own_m = [mean.loc[f"Local {c}", c] if f"Local {c}" in mean.index else np.nan for c in clients]
    own_s = [sd.loc[f"Local {c}", c] if f"Local {c}" in sd.index else np.nan for c in clients]
    panels = [
        (axes[0], "Seen domains (client's own test set)", [
            ("Local only", ORANGE, own_m, own_s),
            ("Centralized", AQUA, [mean.loc["Centralized", c] if "Centralized" in mean.index else np.nan for c in clients],
             [sd.loc["Centralized", c] if "Centralized" in sd.index else np.nan for c in clients]),
            ("FedAvg", BLUE, [mean.loc["FedAvg", c] for c in clients], [sd.loc["FedAvg", c] for c in clients])]),
        (axes[1], "Unseen domain (trained without it)", [
            ("Local only (other domains, mean)", ORANGE, gmean["local_unseen_mean"].reindex(clients).values,
             gsd["local_unseen_mean"].reindex(clients).values),
            ("Centralized w/o domain", AQUA, gmean["central_loco"].reindex(clients).values,
             gsd["central_loco"].reindex(clients).values),
            ("FedAvg w/o domain", BLUE, gmean["fedavg_loco"].reindex(clients).values,
             gsd["fedavg_loco"].reindex(clients).values)]),
    ]
    offs = [-0.18, 0.0, 0.18]
    for ax, title, series in panels:
        for (label, col, m, s), o in zip(series, offs):
            m, s = np.asarray(m, float), np.asarray(s, float)
            ax.errorbar(x + o, m, yerr=np.nan_to_num(s), fmt="o", color=col, ms=7, mec="white", mew=1.2,
                        elinewidth=1.6, capsize=0, label=label)
        ax.set_xticks(x, [short_label(c) for c in clients])
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        _style(ax)
    axes[0].set_ylabel("Dice on MIP (mean ± SD over seeds)", color=INK2, fontsize=9.5)
    axes[0].set_ylim(0, 1)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=INK)
    fig.suptitle("Lesion segmentation Dice by acquisition domain" + title_note, fontsize=12, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_delta_g(gmean: pd.DataFrame, gsd: pd.DataFrame, clients: list[str], out: Path, title_note: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = gmean["delta_g"].reindex(clients).values
    s = gsd["delta_g"].reindex(clients).values
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=160)
    x = np.arange(len(clients))
    ax.bar(x, m, width=0.55, color=[BLUE if v >= 0 else RED for v in m], edgecolor="white", linewidth=2)
    ax.errorbar(x, m, yerr=np.nan_to_num(s), fmt="none", ecolor=INK2, elinewidth=1.4)
    ax.axhline(0, color=INK2, linewidth=1)
    for xi, v, e in zip(x, m, np.nan_to_num(s)):
        y = v + e if v >= 0 else v - e  # label clears the whisker
        ax.annotate(f"{v:+.3f}", (xi, y), xytext=(0, 5 if v >= 0 else -13), textcoords="offset points",
                    ha="center", fontsize=9, color=INK)
    ax.margins(y=0.15)
    ax.set_xticks(x, [short_label(c) for c in clients])
    ax.set_ylabel("ΔG (Dice points)", color=INK2, fontsize=9.5)
    ax.set_title("ΔG: FedAvg vs local-only models on an unseen domain" + title_note, fontsize=10.5, color=INK,
                 loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_examples(cases_by_study: dict, mip_dir: Path, probs: dict, study_ids: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(study_ids)
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n, 4.6), dpi=150)
    axes = np.atleast_1d(axes)
    for ax, sid in zip(axes, study_ids):
        d = np.load(mip_dir / f"{sid}.npz")
        ax.imshow(d["image"], cmap="gray_r", vmin=0, vmax=1)
        if d["mask"].any():
            ax.contour(d["mask"], levels=[0.5], colors=AQUA, linewidths=1.1)
        p = probs[sid] >= 0.5
        if p.any():
            ax.contour(p, levels=[0.5], colors=BLUE, linewidths=1.1, linestyles="dashed")
        c = cases_by_study.get(sid, {})
        ax.set_title(f"{short_label(c.get('test_client', '')).replace(chr(10), ' · ')}\nDice {c.get('dice', float('nan')):.2f}",
                     fontsize=8, color=INK)
        ax.axis("off")
    fig.suptitle("FedAvg predictions on test MIPs (median-Dice case per client). Solid aqua: ground truth. "
                 "Dashed blue: prediction.", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out)
    plt.close(fig)
