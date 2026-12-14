# FedPSMA — leave-one-domain-out federated lesion segmentation on PSMA PET/CT

Code, experiment records and analysis for the preprint:

> **A leave-one-domain-out evaluation of federated lesion segmentation across simulated PSMA PET/CT acquisition domains.** Minseo Kim, Asperitas Inc.

597 whole-body PSMA PET/CT studies from 378 patients are partitioned into four *simulated
acquisition domains* defined by scanner model and radiotracer. A 2D U-Net is trained on coronal
SUV maximum-intensity projections under single-domain, centralized, FedAvg and leave-one-domain-out
regimes — 14 configurations at three seeds, 42 runs in all.

**The four clients are acquisition domains constructed inside one institution's data. They are not
hospitals.** The federated procedure is simulated in a single process. This repository measures
robustness to acquisition shift; it demonstrates no privacy property and no multi-institutional
deployment.

## Headline result

ΔG = +0.043 Dice (95% CI +0.027 to +0.059; patient-level bootstrap over 88 held-out patients),
where ΔG is the gain on a held-out acquisition domain from federating the remaining domains rather
than training on one alone. Positive in 10 of 12 domain–seed pairs. Parameter averaging matched or
exceeded data pooling. The gain did not depend on lesion burden.

## What is here, and what is not

| | |
|---|---|
| ✅ `fedpsma/`, `scripts/`, `configs/`, `tests/` | the pipeline, end to end |
| ✅ `results_main/runs/` | **all 42 run records** — realised budget, per-client test metrics, per-case metrics, full validation history |
| ✅ `data/splits.csv`, `data/metadata.csv`, `data/audit/` | the frozen patient-level splits and the acquisition audit |
| ✅ `docs/EXPERIMENT_PROTOCOL_v1.md`, `CHANGELOG.md` | the protocol frozen before the first full-data run, and every amendment |
| ✅ `paper/` | manuscript, figures and the scripts that regenerate every table and figure from the run records |
| ❌ imaging | distributed by TCIA, not mirrored here — see below |
| ❌ projections and checkpoints | too large for git; deposited separately |

## Data

Raw imaging is the **PSMA-PET-CT-Lesions** collection of The Cancer Imaging Archive, CC BY 4.0:
<https://doi.org/10.7937/R7EP-3X37>. Cite Jeblick et al., *Scientific Data* 13:1023 (2026),
doi:10.1038/s41597-026-07821-z.

Derived data sufficient to reproduce the experiments without re-deriving the projections — the 597
maximum-intensity projections with projected annotations, and the checkpoints of the pooled arms —
are deposited separately; the DOI is listed in the preprint.

## Reproducing

```bash
pip install -r requirements.txt
python scripts/01_tcia_audit.py                 # metadata-only audit, no images
python scripts/02_download_studies.py           # TCIA download
python scripts/03_convert_dicom.py              # SUV / CT / SEG to NIfTI
python scripts/04_make_mips.py                  # 2 mm coronal SUV MIPs, 960 x 352
python scripts/05_make_clients.py               # domains and patient-level splits
python scripts/06_run_experiments.py --set train.epochs=80 train.batch_size=8
```

The matrix takes about 4 hours per seed on an Apple-silicon laptop using the Metal backend.
Runs are resumable: finished runs are skipped.

Every table and figure in the manuscript is recomputed from `results_main/runs/` by
`paper/analysis/`; none was transcribed by hand.

```bash
python paper/analysis/analyze.py  results_main/runs out   # matrix, delta-G, secondary metrics
python paper/analysis/analyze2.py .                  out   # domain characteristics, bootstrap
python paper/analysis/analyze3.py .                  out   # case-level analysis
python paper/analysis/figures.py  .                  out
python paper/analysis/figures2.py .                  out
```

## A note on reading the results

A domain-level correlation between median lesion area and segmentation accuracy (r = +0.87, n = 4)
does **not** hold per study (r = −0.12, n = 327; negative within every domain). The aggregate form is
reported in the manuscript together with its failure to replicate. Designs with few clients produce
this inversion easily.

## Licence

Code: MIT. Derived metadata in `data/`: CC BY 4.0, attributing the source collection.

## Citation

See `CITATION.cff`.
