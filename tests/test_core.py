"""Unit tests for the parts where a silent bug would invalidate results.

Run:  python -m pytest -q
"""
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import torch
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.clients import assign_clients, patient_level_split  # noqa: E402
from fedpsma.dicom_io import (F18_HALF_LIFE_S, GA68_HALF_LIFE_S, seg_frames_to_image, resample_to,  # noqa: E402
                              suv_bw_factor, tracer_from_header)
from fedpsma.experiments import build_plan, pick_device  # noqa: E402
from fedpsma.fl import run_fedavg, weighted_average  # noqa: E402
from fedpsma.metrics import (concordance_index, dice, false_negative_volume,  # noqa: E402
                             false_positive_volume, summarize, case_metrics)
from fedpsma.preprocess import make_mip  # noqa: E402
from fedpsma.seg import dice_bce_loss  # noqa: E402


# --------------------------------------------------------------------------- metrics
def test_dice_basic_and_empty():
    a = np.zeros((10, 10), bool)
    b = a.copy()
    a[2:4, 2:4] = True
    b[2:4, 2:5] = True
    assert dice(a, b) == pytest.approx(2 * 4 / (4 + 6))
    assert math.isnan(dice(a, np.zeros_like(a)))  # no GT -> excluded


def test_fp_fn_component_logic():
    gt = np.zeros((20, 20), bool)
    gt[1:3, 1:3] = True          # lesion 1 (4 px) - hit
    gt[10:13, 10:13] = True      # lesion 2 (9 px) - missed
    pred = np.zeros_like(gt)
    pred[1:3, 1:4] = True        # touches lesion 1 (6 px) -> not FP
    pred[16:18, 16:18] = True    # isolated blob (4 px) -> FP
    assert false_positive_volume(pred, gt, unit=2.0) == 8.0
    assert false_negative_volume(pred, gt, unit=2.0) == 18.0


def test_summarize_autopet_convention():
    gt_pos = np.zeros((5, 5), bool)
    gt_pos[1, 1] = True
    cases = [case_metrics(gt_pos, gt_pos, 1.0), case_metrics(np.ones((5, 5), bool), np.zeros((5, 5), bool), 1.0)]
    s = summarize(cases)
    assert s["n"] == 2 and s["n_pos"] == 1
    assert s["dice"] == 1.0                    # negative case excluded from Dice
    assert s["fpv"] == pytest.approx(25 / 2)   # FP averaged over all cases


def test_cindex_matches_bruteforce():
    rng = np.random.default_rng(0)
    t = rng.integers(1, 50, 40).astype(float)
    e = rng.random(40) < 0.6
    s = rng.normal(size=40)
    num = den = 0.0
    for i, j in combinations(range(40), 2):
        for a, b in ((i, j), (j, i)):
            if e[a] and t[a] < t[b]:
                den += 1
                num += 1.0 if s[a] > s[b] else 0.5 if s[a] == s[b] else 0.0
    assert concordance_index(t, s, e) == pytest.approx(num / den)


# --------------------------------------------------------------------------- FL engine
def test_weighted_average():
    a = {"w": torch.tensor([0.0, 4.0]), "n": torch.tensor(3)}
    b = {"w": torch.tensor([4.0, 0.0]), "n": torch.tensor(9)}
    out = weighted_average([a, b], [1, 3])
    assert torch.allclose(out["w"], torch.tensor([3.0, 1.0]))
    assert out["n"].item() == 3  # integer buffers are not averaged


def test_fedavg_learns_shared_linear_model():
    torch.manual_seed(0)
    w_true = torch.tensor([[2.0, -1.0]])
    loaders = {}
    for k, shift in enumerate([-1.0, 0.0, 1.0]):  # three clients with shifted inputs
        x = torch.randn(64, 2) + shift
        loaders[k] = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, x @ w_true.T), batch_size=16)
    state, hist = run_fedavg(lambda: torch.nn.Linear(2, 1, bias=False), loaders, rounds=40, local_epochs=1,
                             lr=0.05, loss_fn=torch.nn.functional.mse_loss, log=lambda *a: None)
    assert torch.allclose(state["weight"], w_true, atol=0.05)
    assert len(hist) == 40


def test_plan_counts():
    plan = build_plan(["A", "B", "C"], ["centralized", "local", "fedavg", "loco_fedavg"])
    assert len(plan) == 1 + 3 + 1 + 3
    loco = [p for p in plan if p["arm"] == "loco_fedavg"]
    assert all(p["heldout"] not in p["train"] for p in loco)


# --------------------------------------------------------------------------- clients & splits
def _meta():
    rows = []
    cells = {("S1", "F"): 50, ("S2", "F"): 40, ("S1", "G"): 35, ("S3", "G"): 30, ("S3", "F"): 6}
    i = 0
    for (sc, tr), n in cells.items():
        for _ in range(n):
            rows.append({"study_id": f"s{i}", "patient_id": f"p{i // 2}", "study_date": "20200101",
                         "scanner": sc, "tracer": tr, "lesion_positive": i % 7 != 0})
            i += 1
    return pd.DataFrame(rows)


def test_small_cell_merges_into_same_tracer():
    meta, mapping = assign_clients(_meta(), ["scanner", "tracer"], 20, "tracer")
    row = mapping[(mapping.scanner == "S3") & (mapping.tracer == "F")].iloc[0]
    assert row.client == "S1|F"  # largest client with the same tracer
    assert meta.client.nunique() == 4


def test_patient_split_has_no_leakage_and_right_sizes():
    meta, _ = assign_clients(_meta(), ["scanner", "tracer"], 20, "tracer")
    out = patient_level_split(meta, {"train": 0.7, "val": 0.1, "test": 0.2}, seed=1)
    assert out.groupby("patient_id").split.nunique().max() == 1
    frac = out.drop_duplicates("patient_id").split.value_counts(normalize=True)
    assert abs(frac["train"] - 0.7) < 0.08 and abs(frac["test"] - 0.2) < 0.08


# --------------------------------------------------------------------------- DICOM header logic
def _pet_header(half_life, dose_mbq=200.0, inj="100000", series="110000", weight=80.0):
    ds = Dataset()
    ds.Units = "BQML"
    ds.DecayCorrection = "START"
    ds.PatientWeight = weight
    ds.SeriesDate = "20200101"
    ds.SeriesTime = series
    item = Dataset()
    item.RadionuclideHalfLife = half_life
    item.RadionuclideTotalDose = dose_mbq * 1e6
    item.RadiopharmaceuticalStartTime = inj
    ds.RadiopharmaceuticalInformationSequence = Sequence([item])
    return ds


def test_suv_factor_and_tracer():
    f, info = suv_bw_factor(_pet_header(F18_HALF_LIFE_S))
    expected = 80_000 / (200e6 * math.exp(-math.log(2) * 3600 / F18_HALF_LIFE_S))
    assert f == pytest.approx(expected)
    assert info["uptake_min"] == pytest.approx(60)
    assert tracer_from_header(_pet_header(F18_HALF_LIFE_S))["tracer"] == "18F-PSMA-1007"
    assert tracer_from_header(_pet_header(GA68_HALF_LIFE_S))["tracer"] == "68Ga-PSMA-11"


def test_suv_uptake_wraps_midnight():
    _, info = suv_bw_factor(_pet_header(GA68_HALF_LIFE_S, inj="235000", series="004500"))
    assert info["uptake_min"] == pytest.approx(55)


def test_seg_frames_land_on_the_right_pet_voxels():
    # PET grid: 8 x 6 x 5 voxels of 2 mm, origin (0,0,0), identity direction
    pet = sitk.Image([8, 6, 5], sitk.sitkFloat32)
    pet.SetSpacing((2.0, 2.0, 2.0))
    # SEG drawn at 1 mm in-plane on slices z=2 mm and z=4 mm (i.e. PET slices 1 and 2), sparse frames
    ds = Dataset()
    shared = Dataset()
    po, pm = Dataset(), Dataset()
    po.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    pm.PixelSpacing = [1.0, 1.0]
    pm.SpacingBetweenSlices = 2.0
    shared.PlaneOrientationSequence = Sequence([po])
    shared.PixelMeasuresSequence = Sequence([pm])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    frames = np.zeros((2, 12, 16), np.uint8)
    frames[0, 4:6, 6:8] = 1      # y 4-5 mm, x 6-7 mm -> PET voxel (x=3, y=2)
    frames[1, 4:6, 6:8] = 1
    pf = []
    for z in (2.0, 4.0):
        f, pp = Dataset(), Dataset()
        pp.ImagePositionPatient = [0.0, 0.0, z]
        f.PlanePositionSequence = Sequence([pp])
        pf.append(f)
    ds.PerFrameFunctionalGroupsSequence = Sequence(pf)
    mask = sitk.GetArrayFromImage(resample_to(seg_frames_to_image(ds, frames), pet, nearest=True))
    assert mask.shape == (5, 6, 8)
    hits = set(zip(*np.nonzero(mask)))
    assert hits == {(1, 2, 3), (2, 2, 3)}


# --------------------------------------------------------------------------- MIP orientation
def test_mip_orientation_head_up_patient_right_left():
    arr = np.zeros((40, 10, 20), np.float32)   # (z inferior->superior, y, x right->left) in LPS
    arr[35, 5, 2] = 30.0                        # superior, patient-right hot spot
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((4.0, 4.0, 4.0))
    seg = sitk.GetImageFromArray((arr > 0).astype(np.uint8))
    seg.CopyInformation(img)
    mip, msk, info = make_mip(img, seg, 4.0, 48, 24, 50.0)
    r, c = np.unravel_index(np.argmax(mip), mip.shape)
    assert r == 40 - 1 - 35                    # head at the top
    assert c == 2 + (24 - 20) // 2             # patient right on image left (after centre padding)
    assert msk[r, c] == 1 and info["lesion_px"] == 1


# --------------------------------------------------------------------------- loss: per-image Dice
def _mask(h, w, box):
    m = torch.zeros(1, 1, h, w)
    y0, y1, x0, x1 = box
    m[..., y0:y1, x0:x1] = 1.0
    return m


def test_dice_bce_loss_averages_dice_per_image():
    """A batch's loss equals the mean of its images' losses.

    The earlier batch-global Dice failed this: one 576-pixel lesion swamped a 4-pixel one,
    so a completely missed small lesion barely moved the loss.
    """
    small, big = _mask(32, 32, (2, 4, 2, 4)), _mask(32, 32, (4, 28, 4, 28))
    missed_small = torch.full((1, 1, 32, 32), -3.0)                 # predicts nothing
    good_big = torch.where(big > 0, 3.0, -3.0)                      # predicts the big lesion
    combined = dice_bce_loss(torch.cat([missed_small, good_big]), torch.cat([small, big]))
    separate = 0.5 * (dice_bce_loss(missed_small, small) + dice_bce_loss(good_big, big))
    assert combined.item() == pytest.approx(separate.item(), abs=1e-6)


def test_dice_bce_loss_penalises_foreground_on_an_empty_mask():
    empty = torch.zeros(1, 1, 16, 16)
    quiet = torch.full((1, 1, 16, 16), -6.0)
    noisy = quiet.clone()
    noisy[..., :4, :4] = 2.0
    assert dice_bce_loss(noisy, empty).item() > dice_bce_loss(quiet, empty).item()


def test_dice_bce_loss_batch_of_one_gives_a_finite_gradient():
    target = _mask(16, 16, (4, 8, 4, 8))
    logits = torch.zeros(1, 1, 16, 16, requires_grad=True)
    loss = dice_bce_loss(logits, target)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


# --------------------------------------------------------------------------- device selection
def test_pick_device_prefers_cuda_then_mps_then_cpu(monkeypatch):
    from fedpsma import experiments as ex

    class Backend:
        available = True

        @classmethod
        def is_available(cls):
            return cls.available

    monkeypatch.setattr(ex.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(ex.torch.backends, "mps", Backend, raising=False)
    assert pick_device(log=lambda *a: None) == "mps"
    Backend.available = False
    assert pick_device(log=lambda *a: None) == "cpu"
    monkeypatch.setattr(ex.torch.cuda, "is_available", lambda: True)
    assert pick_device(log=lambda *a: None) == "cuda"
