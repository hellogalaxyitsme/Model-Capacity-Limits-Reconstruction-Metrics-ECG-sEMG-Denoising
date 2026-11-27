# DeScoD-ECG (third-party code)

Source: github.com/HuayuLiArizona/Score-based-ECG-Denoising (branch `main`, downloaded 2026-11-24).
Paper: H. Li, G. Ditzler, J. Roveda, A. Li, "DeScoD-ECG: Deep Score-Based Diffusion Model for ECG Baseline
Wander and Noise Removal", IEEE J. Biomed. Health Inform. (2023), doi:10.1109/JBHI.2023.3237712.

Licence: see `LICENSE.txt` (© 2023 Arizona Board of Regents on behalf of the University of Arizona;
research use only, no commercial use). The notice must be kept with any copy.

Files and modifications:
- `main_model.py`: unchanged.
- `denoising_model_small.py`: two unused imports commented out (`torchsummary`, `leaf_audio_pytorch`);
  they are referenced only in a commented line and in the file's `__main__` block. No other change.
- Training and evaluation are reimplemented in `scripts/run_descod_ecg.py`, following the original
  `utils.train` (Adam, StepLR(150, 0.1), gradient clipping 1.0, validation every epoch, best model by
  validation loss) and `utils.evaluate` (average of N sampled reconstructions), with `config/base.yaml`
  values (feats 80, 400 epochs, batch 96, lr 1e-3, 50 diffusion steps, quad schedule 1e-4..0.5).
