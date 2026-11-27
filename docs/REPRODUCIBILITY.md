# Reproducibility Guide

This guide documents the experimental protocols, controlled baselines, downstream evaluators, and statistical aggregation pipelines provided in `scripts/`.

## 1. Controlled Capacity Sweeps

All controlled DSConv widths (`base` in `{1, 2, 3, 4, 5, 6, 8, 10, 12, 16}` for ECG; additionally `{24, 32}` for sEMG) and all controlled neural baselines (`LinearFIRDenoiser`, `TinyTCNDenoiser`, `PatchTransformerDenoiser`, `DRNN`, `DeepFilter LANLD`, `FCN-DAE`, and `EEGDN Complex CNN`) share a unified training loop (`src/ecg_emg_denoise_benchmark/training/engine.py`) with SNR-weighted Charbonnier loss (`losses.py`), AdamW (`lr=1e-3`, `weight_decay=1e-4`), 25 epochs with 3-epoch linear warm-up and cosine decay, and validation-SDR checkpoint selection.

- **Beat-based ECG (`scripts/prepare_ecg_qtdb_nstdb.py`):** Replicates the 14-record QTDB test split and disjoint NSTDB channel-half splits (`nv1` primary, `nv2` channel-swapped replication), plus nested training-noise-pool restrictions (`--train-noise-fraction 0.5` or `0.25`).
- **Continuous-window ECG (`scripts/prepare_ecg_qtdb_nstdb_continuous.py`):** Record-level train/validation/test split over 512-sample continuous windows with uniform `{bw, em, ma}` sampling. Use `--exclude-mitbih` to remove all 15 MIT-BIH-derived QTDB records from train/val.
- **sEMG (`scripts/prepare_emg_ninapro_db2.py`):** Subject-disjoint train (subjects 1--25), validation (26--30), and test (31--40) splits for cardiac interference (`ecg`), motion artifact (`moa`), and drifting power-line interference (`pli`), plus two subject-disjoint mixed-artifact folds (Fold A: 1--20; Fold B: 21--40).

## 2. Classical and Diffusion Baselines

- **Classical filters (`scripts/evaluate_classical_ecg_emg_baselines.py`):** Evaluates zero-phase Butterworth high-pass/bandpass, 200/600 ms cascade median subtraction, Symlet-4 / Daubechies-4 wavelet soft-thresholding, fixed 60 Hz harmonic notch, and peak-tracked 58--62 Hz adaptive notch filtering directly on the held-out test packs.
- **Conditional diffusion (`scripts/run_descod_ecg.py`):** Trains and evaluates DeScoD-ECG (1-shot and 10-shot averaging) using its upstream 400-epoch diffusion schedule (`third_party/descod_ecg/`).

## 3. Downstream Regimes and Statistical Aggregation

- **Matched adaptation (`denoised/denoised` vs. `raw/raw`):** `evaluate_ecg_ptbxl.py`, `train_ecg_ptbxl_xresnet.py`, `evaluate_ecg_cinc2017.py`, `evaluate_ecg_cpsc2018.py`, `evaluate_ecg_mitbih_downstream.py`, `evaluate_ecg_qtdb_delineation.py`, `evaluate_emg_gesture.py`, `evaluate_emg_gesture_cnn.py`, and `evaluate_emg_grabmyo.py`.
- **Drop-in deployment (`raw`-trained, `denoised`-tested):** `scripts/evaluate_dropin_downstream.py`.
- **Capacity & equivalence aggregation:** `scripts/analyze_ecg_capacity.py`, `scripts/analyze_emg_capacity.py`, `scripts/analyze_emg_controls.py`, `scripts/analyze_capacity_harmonized.py`, and `scripts/analyze_source_cluster_bootstrap.py`.
- **Downstream & metric--utility inference:** `scripts/analyze_ecg_downstream.py`, `scripts/analyze_ecg_ptbxl_neural.py`, `scripts/analyze_ecg_cpsc2018_replication.py`, `scripts/analyze_emg_gesture.py`, `scripts/analyze_emg_grabmyo.py`, `scripts/analyze_ecg_metric_utility.py`, `scripts/analyze_emg_metric_utility.py`, `scripts/analyze_emg_metric_utility_width_fe.py`, and `scripts/analyze_emg_feature_stabilization.py`.
- **Compute & ONNX profiling:** `scripts/profile_model_complexity.py` and `scripts/evaluate_onnx_export_compatibility.py`.
