"""End-to-end check of DICOM -> SUV / CTres / SEG conversion on synthetic DICOM written to disk.

Builds a PET series (Bq/ml with a different RescaleSlope per slice), a CT series on a finer
grid, and a real DICOM SEG created with highdicom from the PET slices. Then runs
fedpsma.dicom_io.convert_study and checks SUV values, tracer, and mask placement voxel-by-voxel.
This is the part of the real-data path we can verify without TCIA access.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.dicom_io import F18_HALF_LIFE_S, convert_study, list_dicom_files  # noqa: E402

hd = pytest.importorskip("highdicom")

PET_SOP = "1.2.840.10008.5.1.4.1.1.128"
CT_SOP = "1.2.840.10008.5.1.4.1.1.2"


def _slice(modality, sop_class, study_uid, series_uid, frame_uid, z, k, pixels, spacing, slope, extra):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.preamble = b"\0" * 128
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.PatientID, ds.PatientName, ds.PatientBirthDate, ds.PatientSex = "TEST001", "Test^Patient", "19500101", "M"
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, frame_uid
    ds.StudyDate = ds.SeriesDate = "20200101"
    ds.StudyTime = "100000"
    ds.StudyID, ds.AccessionNumber, ds.ReferringPhysicianName = "1", "1", ""
    ds.SeriesNumber, ds.InstanceNumber = 1 if modality == "PT" else 2, k + 1
    ds.Manufacturer, ds.ManufacturerModelName = "GE MEDICAL SYSTEMS", "Discovery 690"
    ds.ImagePositionPatient = [0.0, 0.0, float(z)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [spacing, spacing]
    ds.SliceThickness = spacing
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelRepresentation = 0 if modality == "PT" else 1
    ds.RescaleSlope, ds.RescaleIntercept = slope, 0 if modality == "PT" else -1024
    for key, val in extra.items():
        setattr(ds, key, val)
    ds.PixelData = pixels.astype(np.uint16 if modality == "PT" else np.int16).tobytes()
    return ds


def _write_series(folder, modality, sop, uids, vol, spacing, slopes, extra):
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for k in range(vol.shape[0]):
        ds = _slice(modality, sop, *uids, z=k * spacing, k=k, pixels=vol[k], spacing=spacing,
                    slope=slopes[k], extra=extra)
        path = folder / f"{k:04d}.dcm"
        ds.save_as(path, enforce_file_format=True)
        out.append(ds)
    return out


def test_convert_study_suv_and_seg(tmp_path):
    rng = np.random.default_rng(0)
    study, frame = generate_uid(), generate_uid()
    # PET: 12 slices of 16 x 20 at 4 mm; activity in Bq/ml with a hot sphere
    z, y, x = np.mgrid[:12, :16, :20]
    act = 2000 + 1000 * rng.random((12, 16, 20))
    lesion = (z - 6) ** 2 + (y - 8) ** 2 + (x - 5) ** 2 <= 4
    act[lesion] = 40000
    slopes = [0.5 + 0.1 * k for k in range(12)]  # per-slice rescale, as real PET exports do
    stored = np.stack([np.round(act[k] / slopes[k]) for k in range(12)])
    rph = Dataset()
    rph.RadionuclideHalfLife = F18_HALF_LIFE_S
    rph.RadionuclideTotalDose = 250e6
    rph.RadiopharmaceuticalStartTime = "100000"
    rph.Radiopharmaceutical = "PSMA-1007"
    pet_extra = {"Units": "BQML", "DecayCorrection": "START", "SeriesTime": "112000", "PatientWeight": 75.0,
                 "RadiopharmaceuticalInformationSequence": Sequence([rph])}
    pt_dir = tmp_path / "PT"
    pet_ds = _write_series(pt_dir, "PT", PET_SOP, (study, generate_uid(), frame), stored, 4.0, slopes, pet_extra)

    # CT: 24 slices of 32 x 40 at 2 mm (different grid), HU = stored - 1024
    ct = np.full((24, 32, 40), 1024 + 40, np.int16)
    ct_dir = tmp_path / "CT"
    _write_series(ct_dir, "CT", CT_SOP, (study, generate_uid(), frame), ct, 2.0, [1.0] * 24, {})

    # DICOM SEG drawn on the PET slices (highdicom writes a standards-conformant BINARY SEG)
    desc = hd.seg.SegmentDescription(
        segment_number=1, segment_label="lesion",
        segmented_property_category=hd.sr.CodedConcept("49755003", "SCT", "Morphologically Altered Structure"),
        segmented_property_type=hd.sr.CodedConcept("108369006", "SCT", "Neoplasm"),
        algorithm_type=hd.seg.SegmentAlgorithmTypeValues.MANUAL)
    seg = hd.seg.Segmentation(
        source_images=pet_ds, pixel_array=lesion.astype(np.uint8),
        segmentation_type=hd.seg.SegmentationTypeValues.BINARY, segment_descriptions=[desc],
        series_instance_uid=generate_uid(), series_number=3, sop_instance_uid=generate_uid(), instance_number=1,
        manufacturer="test", manufacturer_model_name="test", software_versions="0", device_serial_number="0")
    seg_path = tmp_path / "SEG_0" / "seg.dcm"
    seg_path.parent.mkdir()
    seg.save_as(seg_path)

    out = tmp_path / "nifti"
    qc = convert_study(pt_dir, ct_dir, list_dicom_files(tmp_path / "SEG_0")[0], out)

    factor = 75_000 / (250e6 * math.exp(-math.log(2) * 80 * 60 / F18_HALF_LIFE_S))
    suv = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "SUV.nii.gz")))
    expected = stored * np.array(slopes)[:, None, None] * factor
    assert np.allclose(suv, expected, rtol=1e-4)
    assert qc["tracer"] == "18F-PSMA-1007" and qc["uptake_min"] == pytest.approx(80)
    assert qc["scanner_model"] == "Discovery 690"

    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "SEG.nii.gz")))
    assert mask.shape == lesion.shape
    assert np.array_equal(mask.astype(bool), lesion)

    ctres = sitk.ReadImage(str(out / "CTres.nii.gz"))
    assert ctres.GetSize() == (20, 16, 12)
    assert np.allclose(sitk.GetArrayFromImage(ctres)[2:-2, 2:-2, 2:-2], 40, atol=1e-3)
