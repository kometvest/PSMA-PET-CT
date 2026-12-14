"""Second pass: why the domains differ, and patient-level uncertainty on the main result.

Ground-truth lesion area is not stored per case, but it is recoverable. For one study, with
i = |G ∩ P|, the record gives FN = |G| - i, FP = |P| - i and Dice = 2i / (|G| + |P|), so

    i = Dice * (FP + FN) / (2 * (1 - Dice))      and      |G| = FN + i

which is exact for Dice < 1. That lets the per-domain difficulty analysis use real lesion burden.

  python3 analyze2.py <data_dir> <out_dir>
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CLIENTS = [
    "GE-D690|18F-PSMA-1007",
    "GE-D690|68Ga-PSMA-11",
    "Siemens-TruePoint|68Ga-PSMA-11",
    "Siemens-mCT|18F-PSMA-1007",
]
SHORT = {CLIENTS[0]: "C1 GE/18F", CLIENTS[1]: "C2 GE/68Ga",
         CLIENTS[2]: "C3 TruePoint/68Ga", CLIENTS[3]: "C4 mCT/18F"}
SEEDS = [0, 1, 2]


def gt_area(case: dict) -> float | None:
    """Ground-truth lesion area in mm², recovered from Dice, FP and FN."""
    d, fp, fn = case["dice"], case["fpv"], case["fnv"]
    if not case["positive"]:
        return 0.0
    if d >= 1.0 - 1e-9:
        return fn  # perfect overlap: FP = FN = 0, area is degenerate; treated as FN
    i = d * (fp + fn) / (2.0 * (1.0 - d))
    return fn + i


def ms(xs):
    a = np.asarray(list(xs), float)
    return float(a.mean()), float(a.std(ddof=0))


def main() -> None:
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    runs = root / "results_main" / "runs"

    R = defaultdict(dict)
    for f in sorted(runs.glob("*.json")):
        d = json.load(open(f))
        R[d["seed"]][d["name"]] = d

    splits = {r["study_id"]: r for r in csv.DictReader(open(root / "data" / "splits.csv"))}
    pat = {s: r["patient_id"] for s, r in splits.items()}

    res = {}

    # ------------------------------------------------- per-domain test-set characteristics
    dom = {}
    ref = R[0]["centralized"]["cases"]
    for c in CLIENTS:
        cs = [k for k in ref if k["test_client"] == c]
        pos = [k for k in cs if k["positive"]]
        areas = np.array([gt_area(k) for k in pos], float)
        dom[c] = {
            "n_test_studies": len(cs),
            "n_lesion_positive": len(pos),
            "n_lesion_negative": len(cs) - len(pos),
            "n_patients": len({pat[k["study_id"]] for k in cs}),
            "gt_area_mm2_median": float(np.median(areas)),
            "gt_area_mm2_iqr": [float(np.percentile(areas, 25)), float(np.percentile(areas, 75))],
            "gt_area_mm2_mean": float(areas.mean()),
            "frac_small_lesions": float(np.mean(areas < 200)),   # under 200 mm² on the MIP
        }
    res["domains"] = dom

    # correlation between a domain's median lesion area and how well it is segmented
    med = np.array([dom[c]["gt_area_mm2_median"] for c in CLIENTS])
    dice_c = np.array([np.mean([R[s]["centralized"]["test"][c]["dice"]
                                if isinstance(R[s]["centralized"]["test"][c], dict)
                                else R[s]["centralized"]["test"][c] for s in SEEDS]) for c in CLIENTS])
    small = np.array([dom[c]["frac_small_lesions"] for c in CLIENTS])
    res["corr_median_area_vs_dice"] = float(np.corrcoef(med, dice_c)[0, 1])
    res["corr_frac_small_vs_dice"] = float(np.corrcoef(small, dice_c)[0, 1])
    res["centralized_dice_by_domain"] = {c: float(dice_c[i]) for i, c in enumerate(CLIENTS)}

    # ------------------------------------------------- patient-level bootstrap on delta G
    rng = np.random.default_rng(2026)
    B = 10000
    boot = {}
    for c in CLIENTS:
        # per patient in the held-out domain: mean Dice of FedAvg-without-k and of the local models
        per_pat_fed, per_pat_loc = defaultdict(list), defaultdict(list)
        for s in SEEDS:
            for case in R[s][f"loco_fedavg:{c}"]["cases"]:
                if case["test_client"] == c and case["positive"]:
                    per_pat_fed[pat[case["study_id"]]].append(case["dice"])
            for j in CLIENTS:
                if j == c:
                    continue
                for case in R[s][f"local:{j}"]["cases"]:
                    if case["test_client"] == c and case["positive"]:
                        per_pat_loc[pat[case["study_id"]]].append(case["dice"])
        pats = sorted(set(per_pat_fed) & set(per_pat_loc))
        fed = np.array([np.mean(per_pat_fed[p]) for p in pats])
        loc = np.array([np.mean(per_pat_loc[p]) for p in pats])
        diff = fed - loc
        idx = rng.integers(0, len(pats), size=(B, len(pats)))
        draws = diff[idx].mean(axis=1)
        boot[c] = {
            "n_patients": len(pats),
            "delta_g": float(diff.mean()),
            "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "frac_draws_positive": float((draws > 0).mean()),
        }
    # pooled over all held-out domains, resampling patients within each domain
    allp = []
    for c in CLIENTS:
        allp.append(c)
    pooled_diffs, pooled_pats = [], []
    for c in CLIENTS:
        per_pat_fed, per_pat_loc = defaultdict(list), defaultdict(list)
        for s in SEEDS:
            for case in R[s][f"loco_fedavg:{c}"]["cases"]:
                if case["test_client"] == c and case["positive"]:
                    per_pat_fed[pat[case["study_id"]]].append(case["dice"])
            for j in CLIENTS:
                if j == c:
                    continue
                for case in R[s][f"local:{j}"]["cases"]:
                    if case["test_client"] == c and case["positive"]:
                        per_pat_loc[pat[case["study_id"]]].append(case["dice"])
        ps = sorted(set(per_pat_fed) & set(per_pat_loc))
        pooled_diffs.append(np.array([np.mean(per_pat_fed[p]) - np.mean(per_pat_loc[p]) for p in ps]))
        pooled_pats.append(ps)
    draws = np.empty(B)
    for b in range(B):
        vals = []
        for d_ in pooled_diffs:
            idx = rng.integers(0, len(d_), size=len(d_))
            vals.append(d_[idx].mean())
        draws[b] = float(np.mean(vals))
    boot["pooled"] = {
        "n_patients": int(sum(len(p) for p in pooled_pats)),
        "delta_g": float(np.mean([d_.mean() for d_ in pooled_diffs])),
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "frac_draws_positive": float((draws > 0).mean()),
    }
    res["bootstrap_delta_g"] = boot

    # ------------------------------------------------- patients spanning several clients
    by_pat = defaultdict(set)
    for s, r in splits.items():
        by_pat[r["patient_id"]].add(r["client"])
    res["patients_spanning_clients"] = sum(1 for v in by_pat.values() if len(v) > 1)
    res["n_patients_total"] = len(by_pat)

    # LODO exclusion sizes actually used
    excl = {}
    for c in CLIENTS:
        b = R[0][f"loco_fedavg:{c}"]["budget"]
        excl[c] = {"train_studies": b["train_studies"], "excluded_patients": b["excluded_patients"]}
    res["lodo"] = excl

    json.dump(res, open(out / "results2.json", "w"), indent=1, default=float)

    L = []
    L.append("TABLE 4  Held-out test sets and lesion burden (recovered ground-truth MIP area)\n")
    L.append("domain".ljust(22) + f"{'studies':>9s}{'pos':>6s}{'neg':>6s}{'patients':>10s}"
             f"{'median area':>14s}{'IQR':>22s}{'<200 mm²':>10s}{'Dice':>8s}")
    for c in CLIENTS:
        d = dom[c]
        L.append(SHORT[c].ljust(22) + f"{d['n_test_studies']:9d}{d['n_lesion_positive']:6d}"
                 f"{d['n_lesion_negative']:6d}{d['n_patients']:10d}{d['gt_area_mm2_median']:14.0f}"
                 f"{str([round(x) for x in d['gt_area_mm2_iqr']]):>22s}"
                 f"{d['frac_small_lesions']*100:9.0f}%{res['centralized_dice_by_domain'][c]:8.3f}")
    L.append(f"\ncorrelation(median lesion area, centralized Dice) = {res['corr_median_area_vs_dice']:+.3f}")
    L.append(f"correlation(fraction of lesions < 200 mm², centralized Dice) = {res['corr_frac_small_vs_dice']:+.3f}")
    L.append("")
    L.append("TABLE 5  ΔG with patient-level bootstrap (10,000 resamples)\n")
    L.append("held-out".ljust(22) + f"{'patients':>10s}{'ΔG':>10s}{'95% CI':>24s}{'P(ΔG>0)':>10s}")
    for c in CLIENTS + ["pooled"]:
        b = boot[c]
        nm = SHORT.get(c, "Pooled")
        L.append(nm.ljust(22) + f"{b['n_patients']:10d}{b['delta_g']:+10.3f}"
                 f"{f'[{b[chr(99)+chr(105)+chr(57)+chr(53)][0]:+.3f}, {b[chr(99)+chr(105)+chr(57)+chr(53)][1]:+.3f}]':>24s}"
                 f"{b['frac_draws_positive']:10.3f}")
    L.append("")
    L.append(f"patients appearing in more than one client: {res['patients_spanning_clients']} "
             f"of {res['n_patients_total']}")
    L.append("LODO source training studies after exclusion:")
    for c in CLIENTS:
        L.append(f"  without {SHORT[c]:22s} {excl[c]['train_studies']:4d} studies, "
                 f"{excl[c]['excluded_patients']} patients excluded")
    txt = "\n".join(L)
    (out / "summary2.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
