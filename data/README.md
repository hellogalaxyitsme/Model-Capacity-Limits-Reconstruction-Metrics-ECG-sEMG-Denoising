# Data Layout

Raw datasets are not distributed with this repository. Download each public corpus from its official archive:

- **QTDB v1.0.0**, **MIT-BIH NSTDB v1.0.0**, **MIT-BIH Arrhythmia Database v1.0.0**, **MIT-BIH Normal Sinus Rhythm Database v1.0.0**, **PTB-XL v1.0.3**, **PhysioNet/CinC Challenge 2017 v1.0.0**, **CPSC2018** (via PhysioNet/CinC 2020 v1.0.2), and **GRABMyo v1.1.0**: https://physionet.org/
- **NinaPro DB2**: https://ninapro.hevs.ch/

Recommended local directory structure:

```text
data/
  raw/
    qt-database-1.0.0/
    mit-bih-noise-stress-test-database-1.0.0/
    mit-bih-arrhythmia-database-1.0.0/
    mit-bih-normal-sinus-rhythm-database-1.0.0/
    ptb-xl-1.0.3/
    cinc2017/
    cpsc2018/
    NinaPro_DB2/
    grabmyo-1.1.0/
  prepared/
    qtdb_nstdb_deepfilter_{bw,em,ma}_nv1/
    qtdb_nstdb_continuous_mixed_nv1_nomitbih/
    ninapro_db2_{ecg,moa,pli}/
    ninapro_db2_mixed_fold{A,B}/
  literature/
    ecg_bw_published_results.csv
    emg_trustemg_published_results.csv
```

Each prepared pack contains `train.npy`, `val.npy`, `test.npy` (storing segment-SD-normalized `Y`, `X`, `A`, `sigma_y`, and `snr_db`), `{split}_sources.csv`, and `build_summary.json` with SHA-256 checksums.
