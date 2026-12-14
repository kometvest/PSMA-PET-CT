"""Build every number the manuscript reports, straight from the 42 run records.

Nothing here is typed in by hand: each table is recomputed from results_main/runs/*.json so the
paper and the artefacts on disk cannot drift apart.

  python3 analyze.py <runs_dir> <out_dir>
"""
from __future__ import annotations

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
SHORT = {
    "GE-D690|18F-PSMA-1007": "C1 GE/18F",
    "GE-D690|68Ga-PSMA-11": "C2 GE/68Ga",
    "Siemens-TruePoint|68Ga-PSMA-11": "C3 TruePoint/68Ga",
    "Siemens-mCT|18F-PSMA-1007": "C4 mCT/18F",
}
SEEDS = [0, 1, 2]
PIXEL_MM2 = 4.0  # 2 mm x 2 mm resampled MIP pixel


def dice(run: dict, client: str) -> float:
    v = run["test"].get(client)
    return v["dice"] if isinstance(v, dict) else v


def metric(run: dict, client: str, key: str):
    v = run["test"].get(client)
    return v.get(key) if isinstance(v, dict) else None


def ms(xs) -> tuple[float, float]:
    a = np.asarray(list(xs), dtype=float)
    return float(a.mean()), float(a.std(ddof=0))


def fmt(m: float, s: float, nd: int = 3) -> str:
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def main() -> None:
    runs_dir = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)

    R: dict[int, dict[str, dict]] = defaultdict(dict)
    for f in sorted(runs_dir.glob("*.json")):
        d = json.load(open(f))
        R[d["seed"]][d["name"]] = d
    assert all(len(R[s]) == 14 for s in SEEDS), {s: len(R[s]) for s in SEEDS}

    res: dict = {"n_runs": sum(len(v) for v in R.values()), "seeds": SEEDS}

    # ---------------------------------------------------------------- 1. results matrix
    rows = []
    arm_names = ["centralized", "fedavg"] + [f"local:{c}" for c in CLIENTS]
    for name in arm_names:
        cells = {}
        for c in CLIENTS:
            cells[c] = ms(dice(R[s][name], c) for s in SEEDS)
        allm = ms(float(np.mean([dice(R[s][name], c) for c in CLIENTS])) for s in SEEDS)
        if name.startswith("local:"):
            own = name.split(":", 1)[1]
            unseen = ms(
                float(np.mean([dice(R[s][name], c) for c in CLIENTS if c != own])) for s in SEEDS
            )
            own_cell = ms(dice(R[s][name], own) for s in SEEDS)
        else:
            unseen = ms(
                float(np.mean([dice(R[s][f"loco_{'fedavg' if name=='fedavg' else 'centralized'}:{c}"], c)
                               for c in CLIENTS]))
                for s in SEEDS
            )
            own_cell = None
        rows.append({"arm": name, "cells": cells, "mean_all": allm, "unseen": unseen, "own": own_cell})
    res["matrix"] = rows

    # ---------------------------------------------------------------- 2. delta G
    dg_rows = []
    for c in CLIENTS:
        per_seed = {}
        for s in SEEDS:
            fed = dice(R[s][f"loco_fedavg:{c}"], c)
            others = [dice(R[s][f"local:{j}"], c) for j in CLIENTS if j != c]
            cen = dice(R[s][f"loco_centralized:{c}"], c)
            per_seed[s] = {"fedavg": fed, "local_mean": float(np.mean(others)),
                           "delta_g": fed - float(np.mean(others)), "centralized": cen,
                           "gap_central_minus_fed": cen - fed}
        agg = {k: ms(per_seed[s][k] for s in SEEDS)
               for k in ("fedavg", "local_mean", "delta_g", "centralized", "gap_central_minus_fed")}
        dg_rows.append({"heldout": c, "per_seed": per_seed, "agg": agg})
    # mean over domains, computed per seed then averaged
    dg_overall = ms(float(np.mean([r["per_seed"][s]["delta_g"] for r in dg_rows])) for s in SEEDS)
    gap_overall = ms(float(np.mean([r["per_seed"][s]["gap_central_minus_fed"] for r in dg_rows])) for s in SEEDS)
    fed_overall = ms(float(np.mean([r["per_seed"][s]["fedavg"] for r in dg_rows])) for s in SEEDS)
    loc_overall = ms(float(np.mean([r["per_seed"][s]["local_mean"] for r in dg_rows])) for s in SEEDS)
    cen_overall = ms(float(np.mean([r["per_seed"][s]["centralized"] for r in dg_rows])) for s in SEEDS)
    res["delta_g"] = {"rows": dg_rows, "mean_delta_g": dg_overall, "mean_gap": gap_overall,
                      "mean_fedavg": fed_overall, "mean_local": loc_overall, "mean_centralized": cen_overall}

    # how often is delta G positive across the 12 (domain, seed) pairs
    pairs = [(r["heldout"], s, r["per_seed"][s]["delta_g"]) for r in dg_rows for s in SEEDS]
    res["delta_g_positive_pairs"] = sum(1 for *_, g in pairs if g > 0)
    res["delta_g_pairs"] = len(pairs)

    # ---------------------------------------------------------------- 3. secondary metrics
    def area_stats(run: dict, clients=None, positive_only=None):
        fp, fn, dc = [], [], []
        for case in run["cases"]:
            if clients and case["test_client"] not in clients:
                continue
            if positive_only is True and not case["positive"]:
                continue
            if positive_only is False and case["positive"]:
                continue
            fp.append(case["fpv"])
            fn.append(case["fnv"])
            if case["positive"]:
                dc.append(case["dice"])
        return fp, fn, dc

    sec = {}
    for label, getter in (
        ("centralized", lambda s: R[s]["centralized"]),
        ("fedavg", lambda s: R[s]["fedavg"]),
    ):
        fpm, fnm = [], []
        for s in SEEDS:
            fp, fn, _ = area_stats(getter(s), positive_only=True)
            fpm.append(np.mean(fp))
            fnm.append(np.mean(fn))
        sec[label] = {"fp_mm2": ms(fpm), "fn_mm2": ms(fnm)}
    # local arms, each scored on its own domain and on the others
    own_fp, own_fn, oth_fp, oth_fn = [], [], [], []
    for s in SEEDS:
        a, b, c_, d_ = [], [], [], []
        for cl in CLIENTS:
            run = R[s][f"local:{cl}"]
            fp, fn, _ = area_stats(run, clients={cl}, positive_only=True)
            a += list(fp); b += list(fn)
            fp2, fn2, _ = area_stats(run, clients=set(CLIENTS) - {cl}, positive_only=True)
            c_ += list(fp2); d_ += list(fn2)
        own_fp.append(np.mean(a)); own_fn.append(np.mean(b))
        oth_fp.append(np.mean(c_)); oth_fn.append(np.mean(d_))
    sec["local_own"] = {"fp_mm2": ms(own_fp), "fn_mm2": ms(own_fn)}
    sec["local_other"] = {"fp_mm2": ms(oth_fp), "fn_mm2": ms(oth_fn)}
    # leave-one-domain-out federated, scored on the held-out domain
    lf_fp, lf_fn = [], []
    for s in SEEDS:
        a, b = [], []
        for cl in CLIENTS:
            fp, fn, _ = area_stats(R[s][f"loco_fedavg:{cl}"], clients={cl}, positive_only=True)
            a += list(fp); b += list(fn)
        lf_fp.append(np.mean(a)); lf_fn.append(np.mean(b))
    sec["loco_fedavg_heldout"] = {"fp_mm2": ms(lf_fp), "fn_mm2": ms(lf_fn)}
    res["secondary"] = sec

    # ---------------------------------------------------------------- 4. lesion-negative studies
    neg = {}
    for label, name in (("centralized", "centralized"), ("fedavg", "fedavg")):
        vals, nz = [], []
        for s in SEEDS:
            fp, _, _ = area_stats(R[s][name], positive_only=False)
            vals.append(np.mean(fp))
            nz.append(float(np.mean([x > 0 for x in fp])))
        neg[label] = {"fp_mm2": ms(vals), "frac_with_any_fp": ms(nz), "n": len(fp)}
    res["lesion_negative"] = neg

    # ---------------------------------------------------------------- 5. per-domain difficulty
    diff = {}
    for c in CLIENTS:
        cases = [k for k in R[0]["centralized"]["cases"] if k["test_client"] == c]
        pos = [k for k in cases if k["positive"]]
        gt_area = [k["fnv"] + (k["dice"] * 0 + 0) for k in pos]  # placeholder, replaced below
        diff[c] = {"n_test": len(cases), "n_positive": len(pos)}
    res["domain_counts"] = diff

    # ---------------------------------------------------------------- 6. training budget
    bud = {}
    for name in ["centralized", "fedavg"] + [f"local:{c}" for c in CLIENTS] + \
                [f"loco_fedavg:{c}" for c in CLIENTS] + [f"loco_centralized:{c}" for c in CLIENTS]:
        b = R[0][name]["budget"]
        bud[name] = {k: b[k] for k in ("steps", "examples", "epochs", "batch_size", "train_studies",
                                       "excluded_patients")}
    res["budget"] = bud
    res["wall_seconds_per_seed"] = {s: sum(R[s][n]["train_seconds"] for n in R[s]) for s in SEEDS}

    # ---------------------------------------------------------------- 7. validation instability
    inst = {}
    for name in ("centralized", "fedavg"):
        collapses, finals, bests = [], [], []
        for s in SEEDS:
            h = [x["val"] for x in R[s][name]["history"]]
            collapses.append(sum(1 for v in h if v < 0.01))
            bests.append(max(h))
            finals.append(h[-1])
        inst[name] = {"epochs_collapsed_to_zero": collapses, "best_val": ms(bests), "final_val": ms(finals)}
    # across every run in the matrix
    tot_ep, tot_zero = 0, 0
    for s in SEEDS:
        for n, d in R[s].items():
            h = [x["val"] for x in d["history"]]
            tot_ep += len(h)
            tot_zero += sum(1 for v in h if v < 0.01)
    inst["all_runs"] = {"epochs": tot_ep, "collapsed": tot_zero, "pct": 100 * tot_zero / tot_ep}
    res["instability"] = inst

    json.dump(res, open(out / "results.json", "w"), indent=1, default=float)

    # ---------------------------------------------------------------- printed summary
    L = []
    L.append(f"runs: {res['n_runs']}  seeds: {SEEDS}\n")
    L.append("TABLE 1  Dice, mean ± SD over 3 seeds\n")
    head = "training \\ test".ljust(26) + "".join(f"{SHORT[c]:>20s}" for c in CLIENTS) + f"{'mean':>16s}{'unseen':>16s}"
    L.append(head)
    for r in rows:
        nm = r["arm"].replace("local:", "Local ")
        nm = SHORT.get(nm.replace("Local ", ""), nm)
        nm = ("Local " + SHORT[r["arm"].split(":", 1)[1]]) if r["arm"].startswith("local:") else r["arm"].capitalize()
        L.append(nm.ljust(26) + "".join(f"{fmt(*r['cells'][c]):>20s}" for c in CLIENTS)
                 + f"{fmt(*r['mean_all']):>16s}{fmt(*r['unseen']):>16s}")
    L.append("")
    L.append("TABLE 2  Generalization to a held-out acquisition domain\n")
    L.append("held-out".ljust(22) + f"{'FedAvg w/o k':>18s}{'Local j≠k':>18s}{'ΔG':>18s}"
             f"{'Central w/o k':>18s}{'Central−FedAvg':>18s}")
    for r in dg_rows:
        a = r["agg"]
        L.append(SHORT[r["heldout"]].ljust(22) + f"{fmt(*a['fedavg']):>18s}{fmt(*a['local_mean']):>18s}"
                 f"{fmt(*a['delta_g']):>18s}{fmt(*a['centralized']):>18s}{fmt(*a['gap_central_minus_fed']):>18s}")
    L.append("mean".ljust(22) + f"{fmt(*fed_overall):>18s}{fmt(*loc_overall):>18s}{fmt(*dg_overall):>18s}"
             f"{fmt(*cen_overall):>18s}{fmt(*gap_overall):>18s}")
    L.append(f"\nΔG > 0 in {res['delta_g_positive_pairs']} of {res['delta_g_pairs']} (domain, seed) pairs")
    L.append("")
    L.append("TABLE 3  Secondary metrics on lesion-positive studies (MIP areas, mm²)\n")
    L.append("arm".ljust(28) + f"{'FP area':>18s}{'FN area':>18s}")
    for k, lab in (("centralized", "Centralized"), ("fedavg", "FedAvg"),
                   ("local_own", "Local, own domain"), ("local_other", "Local, other domains"),
                   ("loco_fedavg_heldout", "FedAvg w/o k, on k")):
        L.append(lab.ljust(28) + f"{fmt(*sec[k]['fp_mm2'], 0):>18s}{fmt(*sec[k]['fn_mm2'], 0):>18s}")
    L.append("")
    L.append("Lesion-negative studies (n=%d per seed)" % neg["centralized"]["n"])
    for k in ("centralized", "fedavg"):
        L.append(f"  {k:14s} FP area {fmt(*neg[k]['fp_mm2'], 0)} mm²   "
                 f"fraction with any FP {fmt(*neg[k]['frac_with_any_fp'], 3)}")
    L.append("")
    L.append("Validation instability")
    L.append(f"  epochs that collapsed to zero Dice: {inst['all_runs']['collapsed']} of "
             f"{inst['all_runs']['epochs']} ({inst['all_runs']['pct']:.1f}%)")
    for k in ("centralized", "fedavg"):
        L.append(f"  {k:12s} best val {fmt(*inst[k]['best_val'])}  final val {fmt(*inst[k]['final_val'])}"
                 f"  zero-epochs per seed {inst[k]['epochs_collapsed_to_zero']}")
    L.append("")
    L.append("Budget (seed 0)")
    for k in ("centralized", "fedavg"):
        b = bud[k]
        L.append(f"  {k:12s} steps {b['steps']:6d}  examples {b['examples']:7d}  studies {b['train_studies']}")
    L.append(f"  wall-clock training per seed: " +
             ", ".join(f"{res['wall_seconds_per_seed'][s]/3600:.2f} h" for s in SEEDS))

    txt = "\n".join(L)
    (out / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
