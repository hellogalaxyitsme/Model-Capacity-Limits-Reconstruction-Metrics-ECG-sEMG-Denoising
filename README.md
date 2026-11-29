# Model Capacity and the Limits of Reconstruction Metrics in ECG and sEMG Denoising

This repository provides the reproducible mixture-generation, controlled capacity training, classical and neural baseline benchmarking, downstream clinical electrocardiography (ECG) and myoelectric surface electromyography (sEMG) evaluation, compute profiling, and hierarchical statistical inference code accompanying our study on model capacity and reconstruction metric limits in ECG and sEMG denoising.

Raw physiological recordings, trained model checkpoints, and large intermediate run directories are not distributed here.

## Repository Layout

```text
src/ecg_emg_denoise_benchmark/  Core DSConv backbone, controlled baselines, losses, metrics, loaders
third_party/descod_ecg/         DeScoD-ECG diffusion architecture (upstream research license)
scripts/                        Dataset prep, training, classical/neural baselines, downstream, stats
configs/templates/              Minimal local-path YAML templates for reproducible runs
data/README.md                  Expected local directory layout and prepared pack schema
data/literature/                Published reference metrics for literature context comparisons
docs/DATA_ACCESS.md             Public physiological cohort links, versions, and split rules
docs/REPRODUCIBILITY.md         End-to-end training, downstream, and statistical inference commands
results/README.md               Expected output layout for regenerated CSV/JSON summaries
```

## Included Analyses

- **Controlled capacity sweeps:** Depthwise-separable convolutional (DSConv) U-Net width ladder spanning 392 to 40,262 parameters in ECG (`base1`--`base16`) and 392 to 153,718 parameters in sEMG (`base1`--`base32`) under a fixed SNR-weighted Charbonnier loss and training recipe.
- **Benchmark-protocol and optimization controls:** Beat-based vs. continuous-window mixed-noise QTDB+NSTDB ECG comparisons, nested training-noise-pool restrictions (100%, 50%, 25%), channel-swapped noise replication, 75-epoch and learning-rate controls, and two-way pigeonhole source-cluster bootstraps.
- **Classical, controlled neural, and diffusion baselines:** Artifact-specific classical digital filters (Butterworth high-pass/bandpass, cascade median subtraction, wavelet soft-thresholding, fixed and peak-tracked adaptive notch), seven same-pipeline neural baselines (learned FIR, tiny TCN, Patch-Transformer sweep, DRNN, DeepFilter LANLD, FCN-DAE, 8.46M CNN), and conditional diffusion (DeScoD-ECG).
- **Downstream clinical ECG evaluation:** Unmodified clinical cohorts across PTB-XL (deterministic 12-lead logistic regression and `xresnet1d101`), CPSC2018, PhysioNet/CinC 2017, MIT-BIH Arrhythmia DS1/DS2 (with optional `--exclude-mitbih` zero-overlap QTDB continuous training), and QTDB fiducial delineation, plus drop-in (`raw`-trained, `denoised`-tested) controls.
- **Downstream myoelectric sEMG evaluation:** Within-subject gesture classification on NinaPro DB2 (TD-LDA, TD-SVM, and 1D-CNN across clean and contaminated SNRs) and zero-shot transfer to unseen real GRABMyo recordings (forearm and wrist placements).
- **Metric--utility and mechanistic analyses:** Within-unit fixed-effects regressions with five small-cluster inference methods (CR1, CR2/Satterthwaite, Webb wild cluster bootstrap, two-stage $t$/Wilcoxon), two-way subject-plus-width fixed-effects decomposition, and Hudgins time-domain feature-stabilization and Fisher separability analysis.
- **Deployment profiling:** Single-thread CPU latency, MACs, parameter footprint, and ONNX export numerical parity verification.

## Not Included

- Raw physiological recordings from PhysioNet (QTDB, NSTDB, MIT-BIH Arrhythmia, NSRD, PTB-XL, CinC 2017, CPSC2018, GRABMyo) or NinaPro DB2.
- Trained model weights, checkpoints, and large intermediate `.npy` packs.
- Manuscript sources, figure-generation scripts, or citation files.

## Environment

The core codebase targets Python 3.10 or newer. GPU acceleration (PyTorch with CUDA) is recommended for neural training and diffusion runs; classical baselines and statistical aggregation run on CPU.

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\Activate.ps1    # Windows PowerShell
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

For ONNX export verification:

```bash
python -m pip install ".[onnx]"
```

## Quickstart Commands

### 1. Prepare Semi-Synthetic Benchmark Packs

```bash
python scripts/prepare_ecg_qtdb_nstdb.py \
  --qtdb-dir data/raw/qt-database-1.0.0 \
  --nstdb-dir data/raw/mit-bih-noise-stress-test-database-1.0.0 \
  --noise bw --noise-version 1 \
  --out-dir data/prepared/qtdb_nstdb_deepfilter_bw_nv1

python scripts/prepare_ecg_qtdb_nstdb_continuous.py \
  --qtdb-dir data/raw/qt-database-1.0.0 \
  --nstdb-dir data/raw/mit-bih-noise-stress-test-database-1.0.0 \
  --exclude-mitbih \
  --out-dir data/prepared/qtdb_nstdb_continuous_mixed_nv1_nomitbih

python scripts/prepare_emg_ninapro_db2.py \
  --db2-dir data/raw/NinaPro_DB2 \
  --nsrd-dir data/raw/mit-bih-normal-sinus-rhythm-database-1.0.0 \
  --nstdb-dir data/raw/mit-bih-noise-stress-test-database-1.0.0 \
  --task ecg \
  --out-dir data/prepared/ninapro_db2_ecg
```

### 2. Train Controlled Widths and Baselines

```bash
python scripts/train_denoiser.py \
  --config configs/templates/ecg_beat_controlled.yaml \
  --set data=data/prepared/qtdb_nstdb_deepfilter_bw_nv1 \
  --set output_dir=runs/ecg/ecg_bw_cb_base6_seed42 \
  --set base=6 --set seed=42

python scripts/evaluate_classical_ecg_emg_baselines.py \
  --prep-root data/prepared \
  --out-dir results/classical_baselines

python scripts/run_descod_ecg.py \
  --data data/prepared/qtdb_nstdb_deepfilter_bw_nv1 \
  --seed 42 --shots 1,10 \
  --out-dir runs/ecg/ecg_bw_descod_seed42
```

### 3. Run Downstream Clinical ECG, Myoelectric sEMG, and Statistical Analyses

```bash
python scripts/evaluate_ecg_ptbxl.py --ptbxl-dir data/raw/ptb-xl --denoiser-runs runs/ecg_continuous --out-dir results/ptbxl
python scripts/train_ecg_ptbxl_xresnet.py --ptbxl-dir data/raw/ptb-xl --denoiser-runs runs/ecg_continuous --out-dir results/ptbxl_xresnet
python scripts/evaluate_ecg_cinc2017.py --cinc-dir data/raw/cinc2017 --denoiser-runs runs/ecg_continuous --out-dir results/cinc2017
python scripts/evaluate_ecg_cpsc2018.py --cpsc-dir data/raw/cpsc2018 --denoiser-runs runs/ecg_continuous --out-dir results/cpsc2018
python scripts/evaluate_ecg_mitbih_downstream.py --mitbih-dir data/raw/mit-bih-arrhythmia --denoiser-runs runs/ecg_continuous --out-dir results/mitbih
python scripts/evaluate_ecg_classical_downstream.py --ptbxl-dir data/raw/ptb-xl --cinc-dir data/raw/cinc2017 --out-dir results/ecg_classical_downstream
python scripts/evaluate_emg_gesture.py --db2-dir data/raw/NinaPro_DB2 --nsrd-dir data/raw/nsrd --nstdb-dir data/raw/nstdb --denoiser-runs runs/emg_mixed --out-dir results/db2_gesture
python scripts/evaluate_emg_dropin_and_smoothing_controls.py --db2-dir data/raw/NinaPro_DB2 --nsrd-dir data/raw/nsrd --nstdb-dir data/raw/nstdb --denoiser-runs runs/emg_mixed --out-dir results/db2_dropin_smoothing
python scripts/evaluate_emg_grabmyo.py --grabmyo-dir data/raw/grabmyo --denoiser-runs runs/emg_mixed --out-dir results/grabmyo

python scripts/analyze_emg_metric_utility.py --acc results/db2_gesture/emg_gesture_per_subject.csv --recon results/db2_gesture/emg_gesture_recon.csv --out-dir results/emg_mu
python scripts/analyze_emg_metric_utility_width_fe.py --acc results/db2_gesture/emg_gesture_per_subject.csv --recon results/db2_gesture/emg_gesture_recon.csv --out-dir results/emg_mu_wfe
python scripts/analyze_emg_feature_stabilization.py --db2-dir data/raw/NinaPro_DB2 --nsrd-dir data/raw/nsrd --nstdb-dir data/raw/nstdb --denoiser-runs runs/emg_mixed --out-dir results/emg_feat_stab
```

See [`docs/DATA_ACCESS.md`](docs/DATA_ACCESS.md) and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for complete dataset provenance and aggregation workflows.

## Licensing

Original benchmark, training, downstream, and statistical analysis code in this repository is distributed under the root [`LICENSE`](LICENSE). Third-party DeScoD-ECG architecture files under `third_party/descod_ecg/` remain subject to their upstream license (`third_party/descod_ecg/LICENSE.txt` and `third_party/descod_ecg/NOTICE.md`).
