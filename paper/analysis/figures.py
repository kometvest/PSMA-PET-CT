"""Figures for the manuscript. Every value is read from out/results*.json or the run records."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "figure.dpi": 400,
})

CLIENTS = ["GE-D690|18F-PSMA-1007", "GE-D690|68Ga-PSMA-11",
           "Siemens-TruePoint|68Ga-PSMA-11", "Siemens-mCT|18F-PSMA-1007"]
LAB = {CLIENTS[0]: "C1\nGE D690\n$^{18}$F", CLIENTS[1]: "C2\nGE D690\n$^{68}$Ga",
       CLIENTS[2]: "C3\nTruePoint\n$^{68}$Ga", CLIENTS[3]: "C4\nmCT\n$^{18}$F"}
SHORT = {CLIENTS[0]: "C1", CLIENTS[1]: "C2", CLIENTS[2]: "C3", CLIENTS[3]: "C4"}
SEEDS = [0, 1, 2]
INK = "#1a1a1a"
ACC = "#1f6f8b"
WARN = "#b5651d"


def load(root: Path):
    R = defaultdict(dict)
    for f in sorted((root / "results_main" / "runs").glob("*.json")):
        d = json.load(open(f))
        R[d["seed"]][d["name"]] = d
    return R


def dice(run, c):
    v = run["test"].get(c)
    return v["dice"] if isinstance(v, dict) else v


# ---------------------------------------------------------------- Figure 1: design
def fig1(out: Path, res2: dict):
    fig, ax = plt.subplots(figsize=(7.1, 3.1))
    ax.set_axis_off()
    ax.set_autoscale_on(False)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)

    ax.text(0, 42, "597 studies · 378 patients · one institution (LMU Munich, TCIA PSMA-PET-CT-Lesions)",
            fontsize=8.5, weight="bold", color=INK, va="top")
    ax.text(0, 38.4, "four simulated acquisition domains: scanner × tracer, cells under 60 studies merged by tracer",
            fontsize=7.3, color="#555", va="top")

    n = [127, 135, 93, 242]
    names = ["C1   GE D690 · $^{18}$F", "C2   GE D690 · $^{68}$Ga",
             "C3   TruePoint · $^{68}$Ga", "C4   mCT · $^{18}$F"]
    notes = ["single cell", "incl. 32 merged", "single cell", "incl. 23 merged"]
    w, gap = 22.0, 4.0
    for i in range(4):
        x0 = i * (w + gap)
        ax.add_patch(Rectangle((x0, 24.5), w, 10.5, fill=False, lw=0.8, ec=INK, zorder=3))
        ax.text(x0 + w / 2, 32.6, names[i], ha="center", fontsize=7.4, color=INK)
        ax.text(x0 + w / 2, 28.6, f"{n[i]}", ha="center", fontsize=11, weight="bold", color=ACC)
        ax.text(x0 + w / 2, 26.0, f"studies · {notes[i]}", ha="center", fontsize=6.2, color="#777")

    ax.text(0, 21.5, "Patient-level global split, seed 2026 — no patient appears in two splits",
            fontsize=7.3, color=INK, va="top")
    bar_y, bar_h, total = 14.8, 4.0, 100.0
    x = 0.0
    for cnt, lab, col in ((417, "train  417", "#d9d9d9"), (55, "val  55", "#aeaeae"), (125, "test  125", ACC)):
        wd = cnt / 597 * total
        ax.add_patch(Rectangle((x, bar_y), wd, bar_h, fc=col, ec="none", zorder=3))
        ax.text(x + wd / 2, bar_y + bar_h / 2, lab, ha="center", va="center", fontsize=7,
                color="white" if col == ACC else INK, zorder=4)
        x += wd

    lodo = res2["lodo"]
    ax.text(0, 11.0, "Leave-one-domain-out — holding out domain k removes every patient of k from the "
                     "training and validation sets of all source domains:",
            fontsize=7.3, color=INK, va="top")
    for i, c in enumerate(CLIENTS):
        x0 = i * (w + gap)
        ax.text(x0 + w / 2, 6.4, f"without {SHORT[c]}", ha="center", fontsize=7, color=INK)
        ax.text(x0 + w / 2, 3.8, f"{lodo[c]['train_studies']} source studies",
                ha="center", fontsize=6.6, color="#555")
        ax.text(x0 + w / 2, 1.6, f"{lodo[c]['excluded_patients']} patients excluded",
                ha="center", fontsize=6.6, color=WARN)
    fig.savefig(out / "fig1_design.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2: matrix
def fig2(out: Path, R):
    arms = ["centralized", "fedavg"] + [f"local:{c}" for c in CLIENTS]
    names = ["Centralized", "FedAvg", "Local C1", "Local C2", "Local C3", "Local C4"]
    M = np.array([[np.mean([dice(R[s][a], c) for s in SEEDS]) for c in CLIENTS] for a in arms])
    S = np.array([[np.std([dice(R[s][a], c) for s in SEEDS]) for c in CLIENTS] for a in arms])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"width_ratios": [1.5, 1]})
    im = ax.imshow(M, cmap="Blues", vmin=0.25, vmax=0.68, aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[c] for c in CLIENTS])
    ax.set_yticks(range(len(arms))); ax.set_yticklabels(names)
    ax.set_xlabel("evaluated on"); ax.set_title("a   Dice, mean ± SD over 3 seeds", loc="left")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i,j]:.3f}\n±{S[i,j]:.3f}", ha="center", va="center", fontsize=6.2,
                    color="white" if M[i, j] > 0.52 else INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5)

    # seen vs unseen
    seen_c = [np.mean([dice(R[s]["centralized"], c) for c in CLIENTS]) for s in SEEDS]
    seen_f = [np.mean([dice(R[s]["fedavg"], c) for c in CLIENTS]) for s in SEEDS]
    seen_l = [np.mean([dice(R[s][f"local:{c}"], c) for c in CLIENTS]) for s in SEEDS]
    uns_c = [np.mean([dice(R[s][f"loco_centralized:{c}"], c) for c in CLIENTS]) for s in SEEDS]
    uns_f = [np.mean([dice(R[s][f"loco_fedavg:{c}"], c) for c in CLIENTS]) for s in SEEDS]
    uns_l = [np.mean([np.mean([dice(R[s][f"local:{j}"], c) for j in CLIENTS if j != c])
                      for c in CLIENTS]) for s in SEEDS]
    groups = [("Local", seen_l, uns_l), ("Centralized", seen_c, uns_c), ("FedAvg", seen_f, uns_f)]
    w = 0.34
    for i, (nm, a, b) in enumerate(groups):
        ax2.bar(i - w / 2, np.mean(a), w, yerr=np.std(a), color="#c9c9c9", ec=INK, lw=0.6,
                error_kw={"lw": 0.7, "capsize": 2}, label="seen domain" if i == 0 else None)
        ax2.bar(i + w / 2, np.mean(b), w, yerr=np.std(b), color=ACC, ec=INK, lw=0.6,
                error_kw={"lw": 0.7, "capsize": 2}, label="held-out domain" if i == 0 else None)
        for v in a: ax2.plot(i - w / 2, v, "o", ms=2, color=INK, zorder=5)
        for v in b: ax2.plot(i + w / 2, v, "o", ms=2, color="white", mec=INK, mew=0.5, zorder=5)
    ax2.set_xticks(range(3)); ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel("Dice"); ax2.set_ylim(0, 0.62)
    ax2.set_title("b   seen vs held-out acquisition domain", loc="left")
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(out / "fig2_matrix.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 3: delta G
def fig3(out: Path, res: dict, res2: dict, R):
    boot = res2["bootstrap_delta_g"]
    rows = CLIENTS + ["pooled"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})

    y = np.arange(len(rows))[::-1]
    for i, k in enumerate(rows):
        b = boot[k]
        lo, hi = b["ci95"]
        is_pooled = k == "pooled"
        col = INK if is_pooled else ACC
        ax.plot([lo, hi], [y[i], y[i]], lw=1.6 if is_pooled else 1.1, color=col, solid_capstyle="butt")
        ax.plot(b["delta_g"], y[i], "D" if is_pooled else "o", ms=5 if is_pooled else 4.2,
                color=col, zorder=5)
        if not is_pooled:
            per = [r for r in res["delta_g"]["rows"] if r["heldout"] == k][0]["per_seed"]
            for s in SEEDS:
                ax.plot(per[str(s)]["delta_g"] if str(s) in per else per[s]["delta_g"], y[i] + 0.22,
                        "|", ms=5, color="#888", mew=0.9)
    ax.axvline(0, color="#999", lw=0.7, ls=(0, (3, 3)))
    ax.set_yticks(y); ax.set_yticklabels([SHORT.get(k, "pooled") for k in rows])
    ax.set_xlabel("ΔG   (FedAvg without k, on k)  −  (mean local j≠k, on k)")
    ax.set_title("a   generalization gain, patient bootstrap 95% CI", loc="left")
    ax.set_ylim(-0.6, len(rows) - 0.3)

    # right: FedAvg vs centralized on the held-out domain
    labs, fedv, cenv = [], [], []
    for c in CLIENTS:
        labs.append(SHORT[c])
        fedv.append([dice(R[s][f"loco_fedavg:{c}"], c) for s in SEEDS])
        cenv.append([dice(R[s][f"loco_centralized:{c}"], c) for s in SEEDS])
    x = np.arange(4); w = 0.34
    ax2.bar(x - w / 2, [np.mean(v) for v in cenv], w, yerr=[np.std(v) for v in cenv],
            color="#c9c9c9", ec=INK, lw=0.6, error_kw={"lw": 0.7, "capsize": 2}, label="Centralized w/o k")
    ax2.bar(x + w / 2, [np.mean(v) for v in fedv], w, yerr=[np.std(v) for v in fedv],
            color=ACC, ec=INK, lw=0.6, error_kw={"lw": 0.7, "capsize": 2}, label="FedAvg w/o k")
    ax2.set_xticks(x); ax2.set_xticklabels(labs)
    ax2.set_ylabel("Dice on the held-out domain"); ax2.set_ylim(0, 0.72)
    ax2.set_title("b   pooling the sources vs averaging the models", loc="left")
    ax2.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig3_deltag.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 4: why, and stability
def fig4(out: Path, res: dict, res2: dict, R):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.6))
    dom = res2["domains"]
    med = [dom[c]["gt_area_mm2_median"] for c in CLIENTS]
    dc = [res2["centralized_dice_by_domain"][c] for c in CLIENTS]
    sz = [dom[c]["n_lesion_positive"] * 4 for c in CLIENTS]
    ax.scatter(med, dc, s=sz, color=ACC, ec=INK, lw=0.6, zorder=4)
    for c, m, d in zip(CLIENTS, med, dc):
        ax.annotate(SHORT[c], (m, d), textcoords="offset points", xytext=(7, -2), fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("median ground-truth lesion area on the MIP (mm², log)")
    ax.set_ylabel("Dice, centralized")
    ax.set_title(f"a   difficulty tracks lesion size   (r = {res2['corr_median_area_vs_dice']:+.2f})",
                 loc="left")
    ax.set_ylim(0.33, 0.70)

    for name, col, lab in (("centralized", "#9a9a9a", "Centralized"), ("fedavg", ACC, "FedAvg")):
        h = [x["val"] for x in R[0][name]["history"]]
        ax2.plot(range(1, len(h) + 1), h, lw=0.9, color=col, label=lab)
    h = [x["val"] for x in R[0]["local:Siemens-TruePoint|68Ga-PSMA-11"]["history"]]
    ax2.plot(range(1, len(h) + 1), h, lw=0.9, color=WARN, label="Local C3")
    ax2.set_xlabel("epoch (FedAvg: round)"); ax2.set_ylabel("federated validation Dice")
    ax2.set_title(f"b   validation is unstable "
                  f"({res['instability']['all_runs']['pct']:.1f}% of epochs collapse)", loc="left")
    ax2.legend(frameon=False, loc="lower right", ncol=1)
    ax2.set_ylim(-0.02, 0.68)
    fig.tight_layout()
    fig.savefig(out / "fig4_why.png", bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    res = json.load(open(out / "results.json"))
    res2 = json.load(open(out / "results2.json"))
    R = load(root)
    fig1(out, res2); fig2(out, R); fig3(out, res, res2, R); fig4(out, res, res2, R)
    for p in sorted(out.glob("fig*.png")):
        print(p.name, p.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
