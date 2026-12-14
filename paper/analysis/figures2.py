"""The remaining manuscript figures (2, 5, 6, 7, 8, 9, 10)."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "figure.dpi": 400,
})

CL = ["GE-D690|18F-PSMA-1007", "GE-D690|68Ga-PSMA-11",
      "Siemens-TruePoint|68Ga-PSMA-11", "Siemens-mCT|18F-PSMA-1007"]
SH = {CL[0]: "C1", CL[1]: "C2", CL[2]: "C3", CL[3]: "C4"}
SEEDS = [0, 1, 2]
INK, ACC, WARN, GREY = "#1a1a1a", "#1f6f8b", "#b5651d", "#9a9a9a"


def dice(r, c):
    v = r["test"][c]
    return v["dice"] if isinstance(v, dict) else v


def gt_area(c):
    if not c["positive"]:
        return 0.0
    d, fp, fn = c["dice"], c["fpv"], c["fnv"]
    return fn if d >= 1 - 1e-9 else fn + d * (fp + fn) / (2 * (1 - d))


# ---------------------------------------------------------------- Fig 2 dataset
def fig2b(root, out, res2):
    fig = plt.figure(figsize=(7.1, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.35, 1.0], wspace=0.42)

    ax = fig.add_subplot(gs[0])
    M = np.array([[127, 103], [23, 93], [219, 32]])
    im = ax.imshow(M, cmap="Greys", vmin=0, vmax=260)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["$^{18}$F-PSMA-1007", "$^{68}$Ga-PSMA-11"])
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["GE D690", "TruePoint", "mCT Flow"])
    for i in range(3):
        for j in range(2):
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 150 else INK,
                    weight="bold" if M[i, j] >= 60 else "normal")
    for (i, j) in ((1, 0), (2, 1)):
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=WARN, lw=1.6, ls=(0, (2, 1.4))))
    ax.set_title("a   scanner × tracer, raw cells", loc="left")
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax2 = fig.add_subplot(gs[1])
    R0 = json.load(open(root / "results_main" / "runs" / "centralized__s0.json"))
    data = [[gt_area(c) for c in R0["cases"] if c["test_client"] == k and c["positive"]] for k in CL]
    parts = ax2.violinplot([np.log10(np.array(d) + 1) for d in data], showextrema=False, widths=0.8)
    for b in parts["bodies"]:
        b.set_facecolor(ACC); b.set_alpha(0.45); b.set_edgecolor(INK); b.set_linewidth(0.6)
    for i, d in enumerate(data, 1):
        ld = np.log10(np.array(d) + 1)
        ax2.plot(np.random.default_rng(i).normal(i, 0.055, len(ld)), ld, "o", ms=1.9,
                 color=INK, alpha=0.55, zorder=4)
        ax2.plot([i - .3, i + .3], [np.median(ld)] * 2, "-", color=WARN, lw=1.6, zorder=5)
    ax2.axhline(np.log10(201), color=GREY, lw=0.7, ls=(0, (3, 3)))
    ax2.text(4.45, np.log10(201) + 0.06, "200 mm²", fontsize=6.4, color=GREY, ha="right")
    ax2.set_xticks(range(1, 5)); ax2.set_xticklabels([SH[c] for c in CL])
    ax2.set_yticks([1, 2, 3, 4]); ax2.set_yticklabels(["10", "100", "1k", "10k"])
    ax2.set_ylabel("lesion area on the MIP (mm²)")
    ax2.set_title("b   ground-truth lesion burden, test split", loc="left")

    ax3 = fig.add_subplot(gs[2])
    dom = res2["domains"]
    labs = ["test studies", "lesion-positive", "patients"]
    vals = np.array([[dom[c]["n_test_studies"], dom[c]["n_lesion_positive"], dom[c]["n_patients"]]
                     for c in CL])
    x = np.arange(4); w = 0.26
    for i, (lab, col) in enumerate(zip(labs, ["#d4d4d4", ACC, "#6a6a6a"])):
        ax3.bar(x + (i - 1) * w, vals[:, i], w, color=col, ec=INK, lw=0.5, label=lab)
    ax3.set_xticks(x); ax3.set_xticklabels([SH[c] for c in CL])
    ax3.set_title("c   held-out test sets", loc="left")
    ax3.legend(frameon=False, loc="upper left", handlelength=1.1)
    fig.savefig(out / "fig2_dataset.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 5 case distributions
def fig5(out, res3):
    fig, ax = plt.subplots(figsize=(7.1, 2.5))
    d = res3["case_distributions"]
    pos = []
    for i, c in enumerate(CL):
        for j, arm in enumerate(("centralized", "fedavg")):
            v = d[arm][c]["values"]
            p = i * 2.6 + j * 0.85
            pos.append(p)
            bp = ax.boxplot([v], positions=[p], widths=0.6, patch_artist=True, showfliers=False,
                            medianprops={"color": WARN, "lw": 1.4},
                            boxprops={"facecolor": "#e8eef1" if j == 0 else "#cfe0e7",
                                      "edgecolor": INK, "lw": 0.6},
                            whiskerprops={"color": INK, "lw": 0.6}, capprops={"color": INK, "lw": 0.6})
            ax.plot(np.random.default_rng(i * 2 + j).normal(p, 0.07, len(v)), v, "o", ms=1.5,
                    color=INK, alpha=0.32, zorder=1)
    ax.set_xticks([i * 2.6 + 0.42 for i in range(4)])
    ax.set_xticklabels([f"{SH[c]}\ncentralized   FedAvg" for c in CL])
    ax.set_ylabel("per-study Dice"); ax.set_ylim(-0.03, 1.02)
    ax.set_title("Per-study Dice on lesion-positive test studies, three seeds pooled", loc="left")
    fig.savefig(out / "fig5_cases.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 6 the correction
def fig6(root, out, res2, res3, cases):
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.6), gridspec_kw={"wspace": 0.52})

    ax = axs[0]
    med = [res2["domains"][c]["gt_area_mm2_median"] for c in CL]
    dc = [res2["centralized_dice_by_domain"][c] for c in CL]
    ax.scatter(med, dc, s=70, color=ACC, ec=INK, lw=0.6, zorder=4)
    for c, m, dd in zip(CL, med, dc):
        ax.annotate(SH[c], (m, dd), textcoords="offset points", xytext=(7, -3), fontsize=7.5)
    ax.set_xscale("log"); ax.set_xlabel("domain median lesion area (mm²)")
    ax.set_xticks([500, 1000, 2000, 4000]); ax.set_xticklabels(["500", "1k", "2k", "4k"])
    ax.minorticks_off()
    ax.set_ylabel("domain Dice, centralized")
    ax.set_title("a   by domain (n = 4)\n     r = +0.87", loc="left", fontsize=8)
    ax.set_ylim(0.33, 0.70)

    ax = axs[1]
    R0 = json.load(open(root / "results_main" / "runs" / "centralized__s0.json"))
    for c, col in zip(CL, ["#7fb3c8", "#b5651d", "#5a8a5a", "#1f6f8b"]):
        xs = [gt_area(x) for x in R0["cases"] if x["test_client"] == c and x["positive"]]
        ys = [x["dice"] for x in R0["cases"] if x["test_client"] == c and x["positive"]]
        ax.plot(xs, ys, "o", ms=2.6, color=col, alpha=0.8, label=SH[c], mew=0)
        lx = np.log10(np.array(xs) + 1)
        k = np.polyfit(lx, ys, 1)
        g = np.linspace(lx.min(), lx.max(), 20)
        ax.plot(10 ** g, np.polyval(k, g), "-", color=col, lw=1.0, alpha=0.9)
    ax.set_xscale("log"); ax.set_xlabel("study lesion area (mm²)")
    ax.set_ylabel("per-study Dice")
    ax.set_title("b   by study (n = 327)\n     r = −0.12, every domain negative", loc="left", fontsize=8)
    ax.legend(frameon=False, ncol=2, handlelength=0.9, columnspacing=0.9, loc="lower left")

    ax = axs[2]
    st = res3["delta_g_by_area"]
    y = np.arange(len(st))[::-1]
    for i, s_ in enumerate(st):
        lo, hi = s_["ci95"]
        ax.plot([lo, hi], [y[i]] * 2, lw=1.4, color=ACC, solid_capstyle="butt")
        ax.plot(s_["dg"], y[i], "o", ms=4.6, color=ACC)
    ax.axvline(0, color=GREY, lw=0.7, ls=(0, (3, 3)))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s_['stratum']}\n{s_['median_area']:.0f} mm²  n={s_['n_studies']}" for s_ in st], fontsize=7)
    ax.set_xlabel("ΔG"); ax.set_title("c   gain by lesion size\n     tertiles of study lesion area", loc="left", fontsize=8)
    ax.yaxis.tick_right()
    ax.set_ylim(-0.6, len(st) - 0.4)
    fig.savefig(out / "fig6_size.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 7 qualitative
def fig7(out, npz):
    d = np.load(npz, allow_pickle=True)
    ids, imgs, msks = d["ids"], d["images"].astype(np.float32), d["masks"]
    pc, pf, cls, pos = d["prob_centralized"].astype(np.float32), d["prob_fedavg"].astype(np.float32), d["clients"], d["positive"]
    unit = float(d["unit"][0])

    def box(m, img):
        ys, xs = np.where(img > 0.02)
        y0, y1 = max(0, ys.min() - 8), min(img.shape[0], ys.max() + 9)
        x0, x1 = max(0, xs.min() - 8), min(img.shape[1], xs.max() + 9)
        return y0, y1, x0, x1

    def contour(mask):
        from scipy.ndimage import binary_dilation, binary_erosion
        m = mask > 0
        return binary_dilation(m) & ~binary_erosion(m)

    # one row per selected study: image, +GT, +centralized, +FedAvg
    # three studies per domain were exported in best / median / worst order by centralized Dice;
    # show the best and the worst of each domain, then a lesion-free study
    sel = [0, 2, 3, 5, 6, 8, 9, 11, 12]
    sel = [i for i in sel if i < len(ids)]
    n = len(sel)
    fig, axs = plt.subplots(4, n, figsize=(7.1, 4.3), gridspec_kw={"wspace": 0.03, "hspace": 0.03})
    rows = ["coronal SUV MIP", "expert annotation", "centralized", "FedAvg"]
    for col, i in enumerate(sel):
        im = imgs[i]
        y0, y1, x0, x1 = box(msks[i], im)
        crop = np.clip(im[y0:y1, x0:x1], 0, 1)
        gtc = contour(msks[i][y0:y1, x0:x1])
        for r in range(4):
            ax = axs[r, col]
            ax.imshow(crop, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
            if r == 1:
                ov = np.zeros(crop.shape + (4,)); ov[gtc] = (0.85, 0.66, 0.36, 1)
                ax.imshow(ov, interpolation="nearest")
            if r in (2, 3):
                p = (pc if r == 2 else pf)[i][y0:y1, x0:x1] >= 0.5
                ov = np.zeros(crop.shape + (4,))
                ov[contour(p)] = (0.12, 0.44, 0.55, 1)
                ov[gtc] = (0.85, 0.66, 0.36, 0.85)
                ax.imshow(ov, interpolation="nearest")
                inter = (p & (msks[i][y0:y1, x0:x1] > 0)).sum()
                den = p.sum() + (msks[i][y0:y1, x0:x1] > 0).sum()
                dsc = 2 * inter / den if den else float("nan")
                ax.text(0.04, 0.015, ("—" if np.isnan(dsc) else f"Dice {dsc:.2f}"),
                        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.4,
                        color="white", bbox={"facecolor": "black", "alpha": 0.55,
                                             "edgecolor": "none", "pad": 1.1})
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#cccccc"); sp.set_linewidth(0.5)
            if col == 0:
                ax.set_ylabel(rows[r], fontsize=6.8, rotation=90, labelpad=2)
        a = msks[i].sum() * unit
        axs[0, col].set_title(f"{SH[str(cls[i])]}" + ("" if pos[i] else " · clean") +
                              (f"\n{a:,.0f} mm²" if pos[i] else "\nno lesion"), fontsize=6.6, pad=2)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color="#d9a85d", lw=2, label="expert annotation"),
                        Line2D([], [], color="#1f6f8b", lw=2, label="model, threshold 0.5")],
               frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.025), fontsize=7.2)
    fig.savefig(out / "fig7_examples.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 8 threshold
def fig8(out, npz):
    d = np.load(npz, allow_pickle=True)
    sw = json.loads(str(d["sweep"]))
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.3), gridspec_kw={"wspace": 0.38})
    for arm, col, lab in (("centralized", GREY, "Centralized"), ("fedavg", ACC, "FedAvg")):
        r = [x for x in sw if x["arm"] == arm]
        t = [x["threshold"] for x in r]
        axs[0].plot(t, [x["dice_pos"] for x in r], "-o", ms=3, lw=1.1, color=col, label=lab)
        axs[1].plot(t, [x["fp_area_neg"] for x in r], "-o", ms=3, lw=1.1, color=col)
        axs[2].plot(t, [100 * x["frac_neg_with_fp"] for x in r], "-o", ms=3, lw=1.1, color=col)
    for ax, ttl, yl in ((axs[0], "a   Dice, lesion-positive studies", "Dice"),
                        (axs[1], "b   false-positive area, clean scans", "mm²"),
                        (axs[2], "c   clean scans with any false positive", "%")):
        ax.set_xlabel("decision threshold"); ax.set_ylabel(yl); ax.set_title(ttl, loc="left")
        ax.axvline(0.5, color=WARN, lw=0.8, ls=(0, (3, 2)))
    axs[0].set_ylim(0.50, 0.56); axs[0].legend(frameon=False, loc="lower center")
    axs[2].set_ylim(0, 100)
    fig.savefig(out / "fig8_threshold.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 9 curves
def fig9(out, curves, res):
    groups = [("centralized", "Centralized"), ("fedavg", "FedAvg"),
              ("local:", "Local (4 domains)"), ("loco_fedavg:", "FedAvg without k"),
              ("loco_centralized:", "Centralized without k")]
    fig, axs = plt.subplots(1, 5, figsize=(7.1, 2.0), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (pre, ttl) in zip(axs, groups):
        ks = [k for k in curves if k.split("__s")[0].startswith(pre)]
        for k in ks:
            ax.plot(range(1, len(curves[k]) + 1), curves[k], lw=0.55, color=ACC, alpha=0.55)
        ax.set_title(f"{ttl}\n{len(ks)} runs", fontsize=7.2, loc="left")
        ax.set_xlabel("epoch"); ax.set_ylim(-0.02, 0.72); ax.set_xticks([0, 40, 80])
    axs[0].set_ylabel("federated validation Dice")
    inst = res["instability"]["all_runs"]
    axs[4].text(0.97, 0.06, f"{inst['collapsed']} of {inst['epochs']} epochs\nbelow 0.01 "
                            f"({inst['pct']:.1f}%)", transform=axs[4].transAxes,
                ha="right", va="bottom", fontsize=6.6, color=WARN)
    fig.savefig(out / "fig9_curves.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 10 FLamby
def fig10(root, out):
    rows = list(csv.DictReader(open(root / "results" / "smoke_flamby" / "cindex_long.csv")))
    fam = defaultdict(lambda: defaultdict(list))
    for r in rows:
        nm = r["name"]
        if r["test_center"] == "pooled":
            continue
        key = "local" if nm.startswith("local") else nm.split(":")[0]
        fam[key][int(r["seed"])].append(float(r["cindex"]))
    pooled = {k: [np.mean(v[s]) for s in sorted(v)] for k, v in fam.items()}
    order = [("centralized", "Centralized"), ("fedavg", "FedAvg"),
             ("loco_fedavg", "FedAvg without k"), ("local", "Single centre")]
    order = [(k, l) for k, l in order if k in pooled]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.3})
    for i, (k, lab) in enumerate(order):
        v = pooled[k]
        ax.bar(i, np.mean(v), 0.6, yerr=np.std(v), color=ACC if "Fed" in lab else "#c9c9c9",
               ec=INK, lw=0.6, error_kw={"lw": 0.7, "capsize": 2})
        for x in v:
            ax.plot(i, x, "o", ms=2.4, color=INK, zorder=5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([l for _, l in order], rotation=18, ha="right")
    ax.axhline(0.5, color=GREY, lw=0.7, ls=(0, (3, 3)))
    ax.set_ylabel("pooled test C-index"); ax.set_ylim(0.4, 0.85)
    ax.set_title("a   Fed-TCGA-BRCA, six real centres", loc="left")

    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["name"] in ("centralized", "fedavg") and r["heldout"] == "" and r["test_center"] != "pooled":
            per[r["name"]][int(r["test_center"])].append(float(r["cindex"]))
    cs = sorted(per["centralized"])
    w = 0.36
    ax2.bar(np.array(cs) - w / 2, [np.mean(per["centralized"][c]) for c in cs], w,
            yerr=[np.std(per["centralized"][c]) for c in cs], color="#c9c9c9", ec=INK, lw=0.6,
            error_kw={"lw": 0.7, "capsize": 2}, label="Centralized")
    ax2.bar(np.array(cs) + w / 2, [np.mean(per["fedavg"][c]) for c in cs], w,
            yerr=[np.std(per["fedavg"][c]) for c in cs], color=ACC, ec=INK, lw=0.6,
            error_kw={"lw": 0.7, "capsize": 2}, label="FedAvg")
    ax2.set_xticks(cs); ax2.set_xlabel("test centre"); ax2.set_ylabel("C-index")
    ax2.axhline(0.5, color=GREY, lw=0.7, ls=(0, (3, 3)))
    ax2.set_title("b   per centre", loc="left"); ax2.legend(frameon=False, ncol=2)
    fig.savefig(out / "fig10_flamby.png", bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path(sys.argv[1]); out = Path(sys.argv[2])
    res = json.load(open(out / "results.json"))
    res2 = json.load(open(out / "results2.json"))
    res3 = json.load(open(out / "results3.json"))
    cases = json.load(open(out / "cases_delta_g.json"))
    curves = json.load(open(out / "curves.json"))
    npz = root / "paper_inference.npz"
    fig2b(root, out, res2); fig5(out, res3); fig6(root, out, res2, res3, cases)
    fig7(out, npz); fig8(out, npz); fig9(out, curves, res); fig10(root, out)
    for p in sorted(out.glob("fig*.png")):
        print(p.name, p.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
