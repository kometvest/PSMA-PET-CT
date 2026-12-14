# FLamby Fed-TCGA-BRCA smoke test

Seeds: [0, 1, 2]. Linear Cox model, Adam lr 0.1, batch 8, 30 epochs (FedAvg: 30 rounds x 1 local epoch). Age scaled by 1/100.

## Pooled test C-index (mean ± SD over seeds; 'local' = average of the 6 local models)

| family | mean | std |
|---|---|---|
| centralized | 0.775 | 0.042 |
| fedavg | 0.771 | 0.004 |
| local | 0.659 | 0.018 |
| loco_fedavg | 0.758 | 0.006 |

## Per-center test C-index (mean over seeds)

| row | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| centralized | 0.824 | 0.576 | 0.809 | 0.493 | 0.936 | 0.667 |
| fedavg | 0.857 | 0.621 | 0.91 | 0.597 | 0.759 | 1 |
| local (own center) | 0.679 | 0.53 | 0.873 | 0.625 | 0.887 | 1 |

## FedAvg trained without center k, tested on k

| test_center | mean | std |
|---|---|---|
| 0 | 0.829 | 0.005 |
| 1 | 0.682 | 0.039 |
| 2 | 0.867 | 0.014 |
| 3 | 0.514 | 0.012 |
| 4 | 0.667 | 0.012 |
| 5 | 1 | 0 |

Pass criteria: every arm runs; centralized and FedAvg pooled C-index clearly above 0.5 and within a few points of each other. Small centers (5: 11 test patients) are noisy by design.
