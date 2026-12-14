# Results  [SYNTHETIC DATA]

> **SYNTHETIC DATA — pipeline verification only.** These numbers say the code runs and the evaluation logic is wired correctly. They say nothing about PSMA PET.

Seeds: [0, 1, 2] · clients: 5 · metric: Dice on 2D coronal MIPs (Phase 1). Test studies per client: GE-D690|18F-PSMA-1007: 15, GE-D690|68Ga-PSMA-11: 9, Siemens-TruePoint|68Ga-PSMA-11: 7, Siemens-mCT|18F-PSMA-1007: 22, Siemens-mCT|68Ga-PSMA-11: 6

## 1. Results matrix — Dice (mean ± SD over seeds)

Rows = how the model was trained; columns = whose test set it was scored on. *Unseen domain(s)*: Local rows = mean over the other clients' test sets; Centralized/FedAvg rows = mean over leave-one-domain-out runs scored on the held-out domain.

| Training \ Test | GE-D690\|18F-PSMA-1007 | GE-D690\|68Ga-PSMA-11 | Siemens-TruePoint\|68Ga-PSMA-11 | Siemens-mCT\|18F-PSMA-1007 | Siemens-mCT\|68Ga-PSMA-11 | Mean (all test sets) | Unseen domain(s) |
|---|---|---|---|---|---|---|---|
| Local GE-D690\|18F-PSMA-1007 | 0.793 ± 0.009 | 0.549 ± 0.056 | 0.483 ± 0.085 | 0.837 ± 0.035 | 0.672 ± 0.006 | 0.667 ± 0.019 | 0.635 ± 0.026 |
| Local GE-D690\|68Ga-PSMA-11 | 0.605 ± 0.044 | 0.558 ± 0.030 | 0.514 ± 0.050 | 0.625 ± 0.046 | 0.622 ± 0.018 | 0.585 ± 0.014 | 0.591 ± 0.012 |
| Local Siemens-TruePoint\|68Ga-PSMA-11 | 0.152 ± 0.031 | 0.246 ± 0.023 | 0.332 ± 0.044 | 0.197 ± 0.035 | 0.195 ± 0.053 | 0.225 ± 0.017 | 0.198 ± 0.031 |
| Local Siemens-mCT\|18F-PSMA-1007 | 0.806 ± 0.014 | 0.672 ± 0.023 | 0.560 ± 0.032 | 0.868 ± 0.024 | 0.756 ± 0.022 | 0.732 ± 0.008 | 0.698 ± 0.004 |
| Local Siemens-mCT\|68Ga-PSMA-11 | 0.582 ± 0.058 | 0.565 ± 0.042 | 0.509 ± 0.072 | 0.632 ± 0.030 | 0.600 ± 0.038 | 0.578 ± 0.047 | 0.572 ± 0.049 |
| Centralized | 0.853 ± 0.023 | 0.787 ± 0.006 | 0.706 ± 0.025 | 0.916 ± 0.006 | 0.862 ± 0.018 | 0.825 ± 0.010 | 0.798 ± 0.011 |
| FedAvg | 0.776 ± 0.004 | 0.711 ± 0.013 | 0.605 ± 0.028 | 0.820 ± 0.003 | 0.773 ± 0.034 | 0.737 ± 0.012 | 0.701 ± 0.026 |

## 2. Primary outcome — ΔG on the unseen domain

ΔG(k) = Dice[FedAvg trained without k → k] − mean over j≠k of Dice[Local j → k]. Computed per seed, then mean ± SD. Positive = federation generalizes better than going it alone.

| Held-out domain k | FedAvg w/o k → k | Local j≠k → k (mean) | **ΔG** | Centralized w/o k → k | Gap unseen | Gap seen (Central − FedAvg on k) |
|---|---|---|---|---|---|---|
| GE-D690\|18F-PSMA-1007 | 0.773 ± 0.007 | 0.536 ± 0.009 | 0.236 ± 0.015 | 0.825 ± 0.018 | 0.053 ± 0.016 | 0.077 ± 0.019 |
| GE-D690\|68Ga-PSMA-11 | 0.675 ± 0.027 | 0.508 ± 0.011 | 0.167 ± 0.037 | 0.784 ± 0.004 | 0.108 ± 0.028 | 0.076 ± 0.009 |
| Siemens-TruePoint\|68Ga-PSMA-11 | 0.577 ± 0.047 | 0.516 ± 0.033 | 0.060 ± 0.047 | 0.658 ± 0.039 | 0.082 ± 0.083 | 0.102 ± 0.019 |
| Siemens-mCT\|18F-PSMA-1007 | 0.750 ± 0.036 | 0.573 ± 0.025 | 0.177 ± 0.052 | 0.883 ± 0.005 | 0.133 ± 0.032 | 0.096 ± 0.009 |
| Siemens-mCT\|68Ga-PSMA-11 | 0.730 ± 0.028 | 0.561 ± 0.019 | 0.168 ± 0.035 | 0.841 ± 0.016 | 0.112 ± 0.043 | 0.089 ± 0.017 |
| **Mean over domains** | 0.701 ± 0.026 | 0.539 ± 0.006 | 0.162 ± 0.030 | 0.798 ± 0.011 | 0.097 ± 0.033 | 0.088 ± 0.005 |

![ΔG](figures/delta_g.png)

![Dice by domain](figures/dice_by_domain.png)

## 3. Secondary metrics (autoPET-style, on MIPs so they are areas, not volumes)

| Arm | Dice | FP area (mm²) | FN area (mm²) |
|---|---|---|---|
| Centralized | 0.825 ± 0.010 | 5 ± 2 | 102 ± 16 |
| FedAvg | 0.737 ± 0.012 | 52 ± 28 | 163 ± 46 |
| Local (own domain) | 0.630 ± 0.018 | 166 ± 63 | 374 ± 35 |
| Local (other domains) | 0.539 ± 0.006 | 230 ± 17 | 501 ± 14 |
| FedAvg w/o k → k | 0.701 ± 0.026 | 36 ± 6 | 216 ± 46 |

![Examples](figures/fedavg_examples.png)

## Reading guide

- Dice is averaged over lesion-positive test studies only (autoPET convention); FP area over all.
- Small clients give noisy per-client numbers; read the SD, not just the mean.
- Clients are scanner × tracer domains from ONE institution. Say *acquisition-domain shift*, not *multi-hospital*, when presenting.
