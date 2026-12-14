# Data card

Studies: 597 · patients: 378 · lesion-positive studies: 539

Clients are simulated acquisition domains (scanner × tracer) inside one institution's data. They are not hospitals.

## Studies per scanner × tracer

| scanner | 18F-PSMA-1007 | 68Ga-PSMA-11 | Total |
|---|---|---|---|
| GE-D690 | 127 | 103 | 230 |
| Siemens-TruePoint | 23 | 93 | 116 |
| Siemens-mCT | 219 | 32 | 251 |
| Total | 369 | 228 | 597 |

## Client mapping

| scanner | tracer | n | client | reason |
|---|---|---|---|---|
| Siemens-mCT | 18F-PSMA-1007 | 219 | Siemens-mCT\|18F-PSMA-1007 | >= 60 studies |
| GE-D690 | 18F-PSMA-1007 | 127 | GE-D690\|18F-PSMA-1007 | >= 60 studies |
| GE-D690 | 68Ga-PSMA-11 | 103 | GE-D690\|68Ga-PSMA-11 | >= 60 studies |
| Siemens-TruePoint | 68Ga-PSMA-11 | 93 | Siemens-TruePoint\|68Ga-PSMA-11 | >= 60 studies |
| Siemens-mCT | 68Ga-PSMA-11 | 32 | GE-D690\|68Ga-PSMA-11 | merged (< 60) into largest client with same tracer |
| Siemens-TruePoint | 18F-PSMA-1007 | 23 | Siemens-mCT\|18F-PSMA-1007 | merged (< 60) into largest client with same tracer |

## Split per client (patient-level; no patient appears in two splits)

| client | test | train | val | lesion_pos_% | patients |
|---|---|---|---|---|---|
| GE-D690\|18F-PSMA-1007 | 33 | 83 | 11 | 85 | 105 |
| GE-D690\|68Ga-PSMA-11 | 24 | 98 | 13 | 88.1 | 112 |
| Siemens-TruePoint\|68Ga-PSMA-11 | 19 | 64 | 10 | 91.4 | 74 |
| Siemens-mCT\|18F-PSMA-1007 | 49 | 172 | 21 | 93.8 | 164 |
