"""Offline test of the TCIA audit logic with a fake NBIA client (the live API is exercised on the user's machine)."""
import io
import sys
from pathlib import Path

import pandas as pd
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedpsma.audit import audit_flags, build_study_table, contingency, fetch_pet_headers  # noqa: E402
from fedpsma.dicom_io import F18_HALF_LIFE_S, GA68_HALF_LIFE_S  # noqa: E402


def _pet_bytes(pid, study_uid, series_uid, model, half_life):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.128"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = Dataset()
    ds.file_meta = meta
    ds.preamble = b"\0" * 128
    ds.PatientID, ds.StudyInstanceUID, ds.SeriesInstanceUID = pid, study_uid, series_uid
    ds.StudyDate = ds.SeriesDate = "20200101"
    ds.SeriesTime = "110000"
    ds.Manufacturer, ds.ManufacturerModelName = "X", model
    ds.Units, ds.DecayCorrection, ds.PatientWeight = "BQML", "START", 80
    item = Dataset()
    item.RadionuclideHalfLife, item.RadionuclideTotalDose, item.RadiopharmaceuticalStartTime = half_life, 2e8, "100000"
    ds.RadiopharmaceuticalInformationSequence = Sequence([item])
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


class FakeClient:
    def __init__(self, blobs):
        self.blobs = blobs

    def get_sop_uids(self, series_uid):
        return ["1.2.3"]

    def get_single_image(self, series_uid, sop_uid):
        return self.blobs[series_uid]


def test_audit_pipeline(tmp_path):
    rows, blobs = [], {}
    spec = [("P1", "Discovery 690", F18_HALF_LIFE_S), ("P1", "Biograph128_mCT", GA68_HALF_LIFE_S),
            ("P2", "Discovery 690", F18_HALF_LIFE_S), ("P3", "Biograph64-4R TruePoint", GA68_HALF_LIFE_S)]
    for pid, model, hl in spec:
        st, pt, ct, seg = (generate_uid() for _ in range(4))
        blobs[pt] = _pet_bytes(pid, st, pt, model, hl)
        rows += [{"PatientID": pid, "StudyInstanceUID": st, "SeriesInstanceUID": pt, "Modality": "PT"},
                 {"PatientID": pid, "StudyInstanceUID": st, "SeriesInstanceUID": ct, "Modality": "CT"},
                 {"PatientID": pid, "StudyInstanceUID": st, "SeriesInstanceUID": seg, "Modality": "SEG"}]
    series = pd.DataFrame(rows)
    headers = fetch_pet_headers(FakeClient(blobs), series[series.Modality == "PT"], tmp_path / "h", workers=2,
                                log=lambda *a: None)
    aliases = {"discovery 690": "GE-D690", "mct": "Siemens-mCT", "truepoint": "Siemens-TruePoint"}
    studies = build_study_table(series, headers, aliases)
    assert len(studies) == 4 and studies.suv_ok.all()
    assert set(studies.scanner) == {"GE-D690", "Siemens-mCT", "Siemens-TruePoint"}
    t = contingency(studies, "scanner", "tracer")
    assert t.loc["GE-D690", "18F-PSMA-1007"] == 2 and t.loc["Total", "Total"] == 4
    f = audit_flags(studies)
    assert f["patients_with_multiple_studies"] == 1 and f["patients_spanning_multiple_cells"] == 1
    assert f["studies_without_seg"] == 0
