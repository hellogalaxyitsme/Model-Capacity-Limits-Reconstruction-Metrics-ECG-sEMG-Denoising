# Dataset Access and Provenance

All cohorts analyzed in this codebase are publicly available, de-identified physiological datasets. Download each dataset directly from its official host and place it under `data/raw/` (outside version control).

| Cohort | Version | Modality | Official Archive |
| :--- | :--- | :--- | :--- |
| QT Database (QTDB) | v1.0.0 | ECG (250 Hz, 105 records) | https://physionet.org/content/qtdb/1.0.0/ |
| MIT-BIH Noise Stress Test Database (NSTDB) | v1.0.0 | ECG/sEMG artifacts (360 Hz) | https://physionet.org/content/nstdb/1.0.0/ |
| MIT-BIH Arrhythmia Database | v1.0.0 | ECG (360 Hz, DS1/DS2) | https://physionet.org/content/mitdb/1.0.0/ |
| MIT-BIH Normal Sinus Rhythm Database (NSRD) | v1.0.0 | Cardiac noise for sEMG | https://physionet.org/content/nsrdb/1.0.0/ |
| PTB-XL | v1.0.3 | 12-lead ECG (500 Hz) | https://physionet.org/content/ptb-xl/1.0.3/ |
| PhysioNet/CinC Challenge 2017 | v1.0.0 | Single-lead ECG (300 Hz) | https://physionet.org/content/challenge-2017/1.0.0/ |
| CPSC2018 (via PhysioNet/CinC 2020) | v1.0.2 | 12-lead ECG (500 Hz) | https://physionet.org/content/challenge-2020/1.0.2/ |
| NinaPro DB2 | Exercise 1 & 2 | 12-ch sEMG (2 kHz, 40 subj.) | https://ninapro.hevs.ch/ |
| GRABMyo | v1.1.0 | 16 forearm / 12 wrist sEMG | https://physionet.org/content/grabmyo/1.1.0/ |

## Split Provenance Notes

- **QTDB--MIT-BIH overlap:** Fifteen QTDB records (`sel100`, `sel102`, `sel103`, `sel104`, `sel114`, `sel116`, `sel117`, `sel123`, `sel213`, `sel221`, `sel223`, `sel230`, `sel231`, `sel232`, `sel233`) originate from MIT-BIH Arrhythmia recordings. Pass `--exclude-mitbih` to `scripts/prepare_ecg_qtdb_nstdb_continuous.py` to exclude all 15 MIT-BIH-derived records from continuous denoiser training and validation for zero parent-record overlap with MIT-BIH DS1/DS2.
- **NinaPro DB2 cross-fold downstream models:** Subject-disjoint Fold A (subjects 1--20) evaluates subjects 21--40, and Fold B (subjects 21--40) evaluates subjects 1--20; all 6 checkpoints per width transfer zero-shot to the 43 unseen GRABMyo subjects.
