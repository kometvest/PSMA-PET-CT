"""Case-level analyses: the claim that federation helps where there is headroom, tested at n=109
instead of n=4, plus per-arm error distributions, inter-arm agreement and the FLamby benchmark.

  python3 analyze3.py <data_dir> <out_dir>
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CL = ["GE-D690|18F-PSMA-1007", "GE-D690|68Ga-PSMA-11",
      "Siemens-TruePoint|68Ga-PSMA-11", "Siemens-mCT|18F-PSMA-1007"]
SH = {CL[0]: "C1", CL[1]: "C2", CL[2]: "C3", CL[3]: "C4"}
SEEDS = [0, 1, 2]


def gt_area(c):
    if not c["positive"]:
        return 0.0
    d, fp, fn = c["dice"], c["fpv"], c["fnv"]
    if d >= 1.0 - 1e-9:
        return fn
    return fn + d * (fp + fn) / (2.0 * (1.0 - d))


def main():
    root = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    R = defaultdict(dict)
    for f in sorted((root / "results_main" / "runs").glob("*.json")):
        d = json.load(open(f))
        R[d["seed"]][d["name"]] = d
    pat = {r["study_id"]: r["patient_id"] for r in csv.DictReader(open(root / "data" / "splits.csv"))}

    res = {}

    # ---------------------------------------------------------------- case-level delta G
    # For each lesion-positive test case of domain k: FedAvg-without-k minus the mean of the
    # local models that never saw k. Averaged over seeds first, so one value per study.
    rows = []
    for k in CL:
        fed_by_sid, loc_by_sid, area_by_sid = defaultdict(list), defaultdict(list), {}
        for s in SEEDS:
            for c in R[s][f"loco_fedavg:{k}"]["cases"]:
                if c["test_client"] == k and c["positive"]:
                    fed_by_sid[c["study_id"]].append(c["dice"])
                    area_by_sid.setdefault(c["study_id"], gt_area(c))
            for j in CL:
                if j == k:
                    continue
                for c in R[s][f"local:{j}"]["cases"]:
                    if c["test_client"] == k and c["positive"]:
                        loc_by_sid[c["study_id"]].append(c["dice"])
        for sid in sorted(set(fed_by_sid) & set(loc_by_sid)):
            rows.append({"study_id": sid, "patient": pat[sid], "domain": k,
                         "area": area_by_sid[sid],
                         "fed": float(np.mean(fed_by_sid[sid])),
                         "loc": float(np.mean(loc_by_sid[sid])),
                         "dg": float(np.mean(fed_by_sid[sid]) - np.mean(loc_by_sid[sid]))})
    res["n_cases"] = len(rows)

    areas = np.array([r["area"] for r in rows])
    cut = [np.percentile(areas, 33.3), np.percentile(areas, 66.7)]
    res["area_tertile_cuts_mm2"] = [float(c) for c in cut]

    rng = np.random.default_rng(7)

    def boot_mean(vals, pats, B=10000):
        groups = defaultdict(list)
        for v, p in zip(vals, pats):
            groups[p].append(v)
        keys = list(groups)
        per = np.array([np.mean(groups[p]) for p in keys])
        idx = rng.integers(0, len(keys), size=(B, len(keys)))
        dr = per[idx].mean(axis=1)
        return float(per.mean()), float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5)), len(keys)

    strata = []
    for name, sel in (("small", areas <= cut[0]),
                      ("medium", (areas > cut[0]) & (areas <= cut[1])),
                      ("large", areas > cut[1])):
        sub = [r for r, m in zip(rows, sel) if m]
        m, lo, hi, npat = boot_mean([r["dg"] for r in sub], [r["patient"] for r in sub])
        strata.append({"stratum": name, "n_studies": len(sub), "n_patients": npat,
                       "median_area": float(np.median([r["area"] for r in sub])),
                       "fed": float(np.mean([r["fed"] for r in sub])),
                       "loc": float(np.mean([r["loc"] for r in sub])),
                       "dg": m, "ci95": [lo, hi]})
    res["delta_g_by_area"] = strata

    # correlation between lesion area and the gain, and between area and attainable Dice
    res["corr_logarea_dg"] = float(np.corrcoef(np.log10(areas + 1), [r["dg"] for r in rows])[0, 1])
    res["corr_logarea_fed"] = float(np.corrcoef(np.log10(areas + 1), [r["fed"] for r in rows])[0, 1])
    res["cases"] = rows

    # ---------------------------------------------------------------- per-arm case distributions
    dist = {}
    for arm in ("centralized", "fedavg"):
        per_dom = {}
        for c_ in CL:
            v = []
            for s in SEEDS:
                v += [x["dice"] for x in R[s][arm]["cases"] if x["test_client"] == c_ and x["positive"]]
            per_dom[c_] = {"n": len(v), "median": float(np.median(v)),
                           "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75)),
                           "frac_below_0_2": float(np.mean([x < 0.2 for x in v])),
                           "frac_above_0_7": float(np.mean([x > 0.7 for x in v])),
                           "values": [float(x) for x in v]}
        dist[arm] = per_dom
    res["case_distributions"] = dist

    # ---------------------------------------------------------------- do the arms fail together?
    agree = []
    for s in SEEDS:
        a = {x["study_id"]: x["dice"] for x in R[s]["centralized"]["cases"] if x["positive"]}
        b = {x["study_id"]: x["dice"] for x in R[s]["fedavg"]["cases"] if x["positive"]}
        ids = sorted(set(a) & set(b))
        agree.append(float(np.corrcoef([a[i] for i in ids], [b[i] for i in ids])[0, 1]))
    res["centralized_fedavg_case_correlation"] = [float(x) for x in agree]
    # studies nobody segments: mean Dice under 0.1 across both pooled arms and all seeds
    both = defaultdict(list)
    for s in SEEDS:
        for arm in ("centralized", "fedavg"):
            for x in R[s][arm]["cases"]:
                if x["positive"]:
                    both[x["study_id"]].append(x["dice"])
    hopeless = [k for k, v in both.items() if np.mean(v) < 0.1]
    res["studies_below_0_1"] = {"n": len(hopeless), "of": len(both),
                                "median_area": float(np.median([
                                    gt_area(x) for s in [0] for arm in ["centralized"]
                                    for x in R[s][arm]["cases"] if x["study_id"] in hopeless]))}

    # ---------------------------------------------------------------- validation curves, all runs
    curves = {}
    for s in SEEDS:
        for n, d in R[s].items():
            curves[f"{n}__s{s}"] = [float(x["val"]) for x in d["history"]]
    json.dump(curves, open(out / "curves.json", "w"))

    # ---------------------------------------------------------------- FLamby
    fl = {}
    p = root / "results" / "smoke_flamby" / "cindex_long.csv"
    if p.exists():
        rowsf = list(csv.DictReader(open(p)))
        res["flamby_columns"] = list(rowsf[0].keys())
        res["flamby_rows"] = len(rowsf)
        fl["raw_head"] = rowsf[:3]
    res["flamby"] = fl

    json.dump({k: v for k, v in res.items() if k != "cases"}, open(out / "results3.json", "w"),
              indent=1, default=float)
    json.dump(rows, open(out / "cases_delta_g.json", "w"), default=float)

    L = []
    L.append("TABLE 6  Case-level ΔG stratified by ground-truth lesion area (tertiles)\n")
    L.append("stratum".ljust(12) + f"{'studies':>9s}{'patients':>10s}{'median area':>14s}"
             f"{'FedAvg w/o k':>14s}{'local j≠k':>12s}{'ΔG':>9s}{'95% CI':>22s}")
    for s_ in strata:
        L.append(s_["stratum"].ljust(12) + f"{s_['n_studies']:9d}{s_['n_patients']:10d}"
                 f"{s_['median_area']:14.0f}{s_['fed']:14.3f}{s_['loc']:12.3f}{s_['dg']:+9.3f}"
                 + f"   [{s_['ci95'][0]:+.3f}, {s_['ci95'][1]:+.3f}]")
    L.append(f"\ntertile cuts: {cut[0]:.0f} and {cut[1]:.0f} mm²   (n = {len(rows)} lesion-positive "
             f"held-out studies)")
    L.append(f"corr(log10 lesion area, ΔG)          = {res['corr_logarea_dg']:+.3f}")
    L.append(f"corr(log10 lesion area, FedAvg Dice) = {res['corr_logarea_fed']:+.3f}")
    L.append("")
    L.append("Case-level Dice distribution, pooled arms (3 seeds pooled)\n")
    L.append("arm/domain".ljust(22) + f"{'n':>5s}{'median':>9s}{'IQR':>20s}{'<0.2':>8s}{'>0.7':>8s}")
    for arm in ("centralized", "fedavg"):
        for c_ in CL:
            d = dist[arm][c_]
            L.append(f"{arm} {SH[c_]}".ljust(22) + f"{d['n']:5d}{d['median']:9.3f}"
                     + f"{f'[{d[chr(113)+chr(49)]:.3f}, {d[chr(113)+chr(51)]:.3f}]':>20s}"
                     + f"{d['frac_below_0_2']*100:7.0f}%{d['frac_above_0_7']*100:7.0f}%")
    L.append("")
    L.append(f"per-study Dice correlation between centralized and FedAvg: "
             f"{np.mean(agree):.3f} (seeds {[round(x,3) for x in agree]})")
    L.append(f"studies with mean Dice < 0.1 across both pooled arms: {res['studies_below_0_1']['n']} "
             f"of {res['studies_below_0_1']['of']}, median lesion area "
             f"{res['studies_below_0_1']['median_area']:.0f} mm²")
    txt = "\n".join(L)
    (out / "summary3.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
