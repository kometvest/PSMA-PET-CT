# Experiment protocol v1 — frozen before the first full-data run

**Date:** 2026-11-04 · **Applies to:** Phase 1 (2D coronal SUV MIP lesion segmentation)
**Rule:** anything below changes only with an entry in `CHANGELOG.md` saying what changed and why.
One line is deliberately left open (training epochs) and is decided by the measurement in §4.

## 1. What is being tested

In a controlled PSMA PET/CT acquisition-domain simulation, does federating heterogeneous source
domains improve lesion-segmentation generalization to a held-out acquisition domain, relative to
single-source training, and how close does it stay to centralized training?

The data comes from one institution (LMU Munich, TCIA PSMA-PET-CT-Lesions). The four clients are
**simulated acquisition domains** built from scanner × tracer, not hospitals. Nothing here
demonstrates multi-institutional federation, and an in-process simulation proves no privacy
property. Those sentences go in every report of these results.

## 2. Data, clients and splits (frozen)

597 studies, 378 patients. Four simulated clients, minimum 60 studies, small cells merged by tracer:

| Client | Studies | Train | Val | Test | Patients |
|---|---:|---:|---:|---:|---:|
| GE-D690 \| 18F-PSMA-1007 | 127 | 83 | 11 | 33 | 105 |
| GE-D690 \| 68Ga-PSMA-11 | 135 | 98 | 13 | 24 | 112 |
| Siemens-TruePoint \| 68Ga-PSMA-11 | 93 | 64 | 10 | 19 | 74 |
| Siemens-mCT \| 18F-PSMA-1007 | 242 | 172 | 21 | 49 | 164 |
| **Total** | **597** | **417** | **55** | **125** | **378** |

Splits are patient-level and global (70/10/20, seed 2026), stored in `data/splits.csv`. Client names
label merged groups; two of them mix scanners within one tracer, so a client is tracer-dominant,
not a pure scanner domain. Report the raw cells alongside the merge policy.

**LODO invariant.** For held-out domain k, every patient appearing anywhere in k is removed from the
training *and* validation sets of all source clients: (P_train ∪ P_val) ∩ P_heldout = ∅. 71 of 378
patients span more than one client, so this is not optional. Audited source train+val after
exclusion: 336 / 302 / 365 / 250 (removing 42 / 59 / 33 / 29 studies that would otherwise leak).
The held-out domain's predefined test split is never touched during development.

## 3. Model, loss, preprocessing (frozen)

- Input: 2 mm coronal SUV MIP, 960 × 352, `log1p(clip(SUV, 0, 50)) / log1p(50)`. The 2 mm grid is
  upsampling of the projection, not an increase in PET resolution — say so in Methods.
- Model: 2D U-Net, base 16 channels, four levels, GroupNorm (not BatchNorm: its running statistics
  are client-specific and averaging them across heterogeneous clients is a known FL failure mode),
  output bias initialised to −4.6 (≈1% foreground prior). 1,942,289 parameters.
- Loss: BCE + soft Dice computed **per image** and averaged over the batch. The earlier batch-global
  form let one large lesion dominate its batch; per-study foreground fraction here spans ~0.01%–7%.
- Augmentation: left-right flip, intensity scale 0.9–1.1, training split only.
- Optimizer: Adam, lr 1e-3. Federated clients restart their optimizer each round; centralized and
  local arms keep one optimizer throughout. This asymmetry is inherent to FedAvg and is disclosed.

## 4. Training budget and fairness

Measured on the project Mac (Apple Silicon, MPS), 960 × 352 input:

| Batch | Time per step | Throughput | Inference |
|---:|---:|---:|---:|
| 16 | 1015 ms | 15.8 studies/s | 19.4 ms / study |
| 8 | 517 ms | 15.5 studies/s | 18.3 ms / study |

Throughput is flat in batch size, so wall-clock time depends on epochs × dataset size and **not** on
batch size: a smaller batch buys more optimizer updates at the same cost. Full matrix (14 runs ×
3 seeds) costs 8.0 h at 40 epochs / batch 16 and 15.9 h at 80 epochs / batch 8.

- **Primary budget: equal local epochs per arm**, which equals equal examples processed. FedAvg
  spends ~2% more optimizer steps than centralized purely from per-client batch rounding
  (4,320 vs 4,240 at 80 epochs / batch 8); this is reported, not corrected.
- **Batch size: 8** (pending one measurement at batch 4; adopt 4 only if throughput holds).
- **Epochs: 80** — frozen 2026-12-13 by the prescribed measurement (`results_plateau120/`, a single
  centralized run at 120 epochs, seed 0, batch 8). Best validation Dice reached 0.5410 by epoch 31,
  0.5752 by epoch 66 and 0.5769 by epoch 119: the last 53 epochs bought 0.0017, which is 2% of the
  epoch-to-epoch noise (SD 0.068 over epochs 80-120). A 9-epoch centred mean enters its flat band at
  about epoch 80 (0.4929 / 0.5062 / 0.5132 / 0.4997 / 0.4915 at epochs 80/90/100/110/120, a spread of
  0.022) after dipping between epochs 30 and 70, so 80 is the smallest budget past which the curve is
  flat rather than still recovering. Centralized converges on 417 studies per epoch; the local and
  leave-one-domain-out arms see fewer, so the margin between 66 and 80 is deliberate. Pre-sanity
  defaults (40 epochs / batch 16) are not used.
- Every run manifest records `budget`: optimizer steps, examples, device, epochs, batch size, lr,
  training studies and patients excluded by LODO. Arms are compared on what they actually spent.

## 5. Model selection, threshold, metrics

- Selection: best epoch/round by **federated validation Dice** — the sample-weighted mean over the
  training clients' own validation sets, with LODO exclusions applied. Test data is never used for
  selection, and the held-out domain contributes nothing to it.
- Threshold: 0.5, fixed in advance. Any alternative is chosen on validation only and declared before
  the test set is read. The sanity-run threshold sweep was diagnostic and does not transfer.
- Primary metric: Dice per study, averaged over lesion-positive studies (autoPET convention).
  Empty-ground-truth studies are excluded from the Dice mean and reported separately through
  false-positive area — 58 of 597 studies are lesion-free and they are kept in evaluation.
- Secondary: false-positive and false-negative lesion **area** in mm² on the MIP. Never call this a
  3D lesion volume.
- Generalization: ΔG(k) = Dice(FedAvg trained without k, on k) − mean over j≠k of Dice(Local j, on k).
  Reported per held-out domain, computed per seed, then averaged. A leave-one-domain-out
  centralized-source arm separates "federation" from "more than one source domain".
- Uncertainty: 3 seeds (0, 1, 2); report mean ± SD per domain and the per-domain n. Bootstrap
  confidence intervals resample **patients**, not studies. No significance tests on four domains.

## 6. What a finished result set contains

`results/runs/*.json` per run (spec, seed, budget, per-client test metrics, per-case metrics,
validation history), checkpoints for the pooled arms, `REPORT.md` with the results matrix, the ΔG
table and the figures, plus the config and seeds used. A reader outside the team must be able to
reproduce the main table from the README alone.

## 7. Reporting rules

1. Null and negative results are reported as observed. No arm is required to win.
2. The 90%-of-centralized figure is an engineering health check, not a hypothesis and not clinical
   equivalence.
3. Known confounds appear in the results section, not only in the limitations: tracer-dominant
   client definitions, FedAvg optimizer-state restarts, MIP projection ambiguity (overlapping
   anatomy, physiological uptake, occluded lesions), and small held-out domains.
4. Training-set memorization (the September sanity runs) is never presented as generalization.
