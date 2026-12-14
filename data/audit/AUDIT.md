# Feasibility audit — PSMA-PET-CT-Lesions

Metadata-only: one PET DICOM header per study. Lesion status is filled in later by 04_make_mips.py.

## Studies per scanner × tracer (THE number that decides the client design)

| scanner | 18F-PSMA-1007 | 68Ga-PSMA-11 | Total |
|---|---|---|---|
| GE-D690 | 127 | 103 | 230 |
| Siemens-TruePoint | 23 | 93 | 116 |
| Siemens-mCT | 219 | 32 | 251 |
| Total | 369 | 228 | 597 |

## Patients per scanner × tracer

A patient with studies in two cells is counted in both, so the Total row can exceed the patient count.

| scanner | 18F-PSMA-1007 | 68Ga-PSMA-11 | Total |
|---|---|---|---|
| GE-D690 | 105 | 84 | 189 |
| Siemens-TruePoint | 21 | 74 | 95 |
| Siemens-mCT | 155 | 31 | 186 |
| Total | 281 | 189 | 470 |

## Client mapping under the current config (min_client_studies=60, merge_priority=tracer)

| scanner | tracer | n | client | reason |
|---|---|---|---|---|
| Siemens-mCT | 18F-PSMA-1007 | 219 | Siemens-mCT\|18F-PSMA-1007 | >= 60 studies |
| GE-D690 | 18F-PSMA-1007 | 127 | GE-D690\|18F-PSMA-1007 | >= 60 studies |
| GE-D690 | 68Ga-PSMA-11 | 103 | GE-D690\|68Ga-PSMA-11 | >= 60 studies |
| Siemens-TruePoint | 68Ga-PSMA-11 | 93 | Siemens-TruePoint\|68Ga-PSMA-11 | >= 60 studies |
| Siemens-mCT | 68Ga-PSMA-11 | 32 | GE-D690\|68Ga-PSMA-11 | merged (< 60) into largest client with same tracer |
| Siemens-TruePoint | 18F-PSMA-1007 | 23 | Siemens-mCT\|18F-PSMA-1007 | merged (< 60) into largest client with same tracer |

## Red flags

- studies: **597**
- patients: **378**
- patients with multiple studies: **164**
- patients spanning multiple cells: **85**
- studies unknown tracer: **0**
- studies suv not computable: **0**
- studies without ct: **0**
- studies without seg: **0**
- studies with multiple pet: **0**

## Header QC

- Radiopharmaceutical free text seen: ['', 'PSMA']
- Scanner model strings seen: ['Biograph 64-4R TruePoint', 'Biograph mCT Flow 20', 'Discovery 690']
- SUV not computable (see suv_error in studies.csv): 0
- Uptake time (min): median 64, IQR 55–75

## Go/No-Go inputs (Sep 25)

- [ ] Every client has enough studies for a patient-level 70/10/20 split (>= ~12 test studies)
- [ ] Patients spanning several cells are few enough that patient-level splitting stays balanced
- [ ] SUV computable for (nearly) all studies
- [ ] 5–10 sample studies convert cleanly (02 → 03 → 04), masks align on the previews
