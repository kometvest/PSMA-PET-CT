# Changelog

Any change to a frozen decision in `PROJECT_FREEZE_v0.1.md` gets an entry here: what changed, why, and who agreed.

## v0.3.1 — 2026-11-04 (budget accounting, memory, timing probe)

- `MipDataset` stores masks as uint8 instead of float32 and casts at use. Every split of all 597
  studies is held in RAM at once, so this cuts roughly 0.8 GB to 0.2 GB - it matters on a Mac
  where the GPU shares that memory. `scripts/06d_single_case_overfit.py` casts its target to float.
- Optimizer steps and examples are now counted (`train_local(..., counters=...)`) and written into
  every run manifest as `budget`, together with device, epochs, batch size, learning rate, the
  number of training studies and how many patients the LODO rule excluded. Arms no longer have to
  be assumed comparable - what each one actually spent is on record. Measured example: at 4 epochs
  with batch 4 and 2 clients, FedAvg takes 24 optimizer steps where centralized takes 20, purely
  from per-client batch rounding.
- `scripts/06e_timing_probe.py` added: times one training step and one inference on the current
  machine, then prices the whole frozen matrix (14 runs x 3 seeds) from `splits.csv`, including the
  per-epoch validation passes. Runs without the imaging data; `--real` times actual MIPs.
  Use it to choose the training budget: `--epochs 80 --batch-size 8` costs the alternative.
- `scripts/06_run_experiments.py` checks its inputs before building anything: missing MIP
  directory (usually an unmounted external drive) or missing MIP files now stop the run
  immediately with the path and the count, instead of a FileNotFoundError raised after a few
  hundred files have been read.
- Backups: `fl.py.bak-20261104`, `06d_single_case_overfit.py.bak-20261104`,
  `06_run_experiments.py.bak-20261104`.

## v0.3.0 — 2026-11-04 (production loss + device)

- `dice_bce_loss` now computes soft Dice **per image** and averages over the batch. The previous
  batch-global form let one large-lesion study dominate its batch: with a 4-pixel lesion batched
  next to a 576-pixel one, completely missing the small lesion cost 0.009 of loss under the old
  form and 0.068 under the new one. Verified numerically identical to the per-image loss used in
  `scripts/06a_overfit_sanity.py`, so the 300-epoch sanity result (training Dice 0.8706) was
  obtained with the formula now in production.
- Device selection is now CUDA -> MPS -> CPU via `pick_device()`, logged at the start of every run,
  with `PYTORCH_ENABLE_MPS_FALLBACK=1` set at import. Apple Silicon no longer falls back to CPU.
- Four regression tests added (`tests/test_core.py`): batch loss equals the mean of its images'
  losses (fails on the old batch-global form), foreground on an empty mask is penalised,
  batch-of-one produces a finite non-zero gradient, and device preference order.
- Backups of the pre-change files kept as `*.bak-20261104`.
- Still open: training budget and hyperparameters are unchanged pre-sanity defaults
  (40 epochs / batch 16); no full-data experiment has been run.

## v0.1.0 — 2026-09-19

- First prototype: TCIA audit, DICOM → SUV/CTres/SEG conversion, MIP preprocessing, acquisition-domain clients, patient-level splits, 2D U-Net, FedAvg/FedProx engine, frozen experiment matrix, ΔG report.
- FL engine checked on FLamby Fed-TCGA-BRCA and matched against a Flower simulation.
- Synthetic PSMA-like dataset for end-to-end runs without the 117 GB download.
- Phase 1 moved from "fallback" to "first": 2D MIPs come before any 3D model.
- Wording: "virtual hospitals" replaced by "simulated clients (acquisition domains)" in code, figures, and docs.

### 2026-09-19 — Patient-disjoint LODO leakage fix

- Updated leave-one-domain-out (LODO) experiments so that all patients represented

  in the held-out acquisition-domain client are excluded from source-domain

  training and validation.

- Reason: 71/378 patients (18.8%) span more than one final simulated client,

  creating a potential longitudinal patient-leakage path.

- Standard centralized, local, FedAvg, and FedProx arms are unchanged.

- Existing test suite after modification: 14 passed, 1 skipped, 0 failed.

## 2026-12-13 — epoch budget frozen at 80

`docs/EXPERIMENT_PROTOCOL_v1.md` §4 left the training-epoch budget open and specified how to close
it: one centralized run at 120 epochs on a single seed, then take the smallest budget past which the
validation curve is flat. That run is `results_plateau120/runs/centralized__s0.json` (120 epochs,
batch 8, seed 0, 42.5 min, 6,360 optimizer steps over 50,040 examples).

Decision: **80 epochs**, batch 8, for every arm.

- Running best validation Dice: 0.5410 (ep 31), 0.5512 (ep 56), 0.5752 (ep 66), 0.5769 (ep 119).
  Everything after epoch 66 is worth 0.0017.
- The raw curve is unstable — individual epochs land anywhere from 0.21 to 0.58 — so the decision is
  read off a 9-epoch centred mean, which rises to ~0.51 by epoch 20, falls back to ~0.44 near epoch
  50, and only settles into a flat band (0.49-0.51) from epoch 80 on.
- This instability is itself a result: selection by best validation epoch is load-bearing, and it is
  reported rather than smoothed away with a learning-rate schedule added after the fact.
- The optional batch-4 throughput measurement in §4 was not run, so batch 8 stands as written.

Test Dice of that plateau run, at the best-validation checkpoint and threshold 0.5, was 0.503 /
0.407 / 0.535 / 0.639 across the four clients. It is a single seed of one arm and is not a result;
it is recorded here so the number cannot reappear later as if it were new.
