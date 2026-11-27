#!/usr/bin/env python3
"""Conventional artifact-specific filtering baselines for ECG (QTDB+NSTDB) and sEMG (NinaPro DB2).

Evaluates classical zero-phase digital filters and wavelet shrinkage directly on the exact
held-out test packs used for neural capacity sweeps, computing the identical reconstruction
metrics (ECG: CC, SDR, T-RRMSE, S-RRMSE, SSD, MAD, PRD_DF, COS; sEMG: CC, SDR, SNR_imp,
PRD, ARV_RMSE, MF_RMSE). CPU-only, zero GPU usage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, iirnotch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ecg_emg_denoise_benchmark.eval.metrics import compute_denoising_metrics  # noqa: E402
from evaluate_emg_metrics import emg_metrics  # noqa: E402


# ---------- ECG Classical Filters (fs = 360 Hz, T = 512) ----------

def ecg_hp05(Y: np.ndarray, fs: float = 360.0) -> np.ndarray:
    b, a = butter(4, 0.5 / (0.5 * fs), btype="highpass")
    return filtfilt(b, a, Y, axis=1)


def ecg_bp_05_40(Y: np.ndarray, fs: float = 360.0) -> np.ndarray:
    b, a = butter(4, [0.5 / (0.5 * fs), 40.0 / (0.5 * fs)], btype="bandpass")
    return filtfilt(b, a, Y, axis=1)


def ecg_median_bw(Y: np.ndarray, fs: float = 360.0) -> np.ndarray:
    # de Chazal cascade median baseline subtraction (200 ms -> 600 ms)
    k1 = int(round(0.2 * fs)) | 1
    k2 = int(round(0.6 * fs)) | 1
    out = np.empty_like(Y)
    for i in range(len(Y)):
        base = median_filter(median_filter(Y[i], size=k1, mode="nearest"), size=k2, mode="nearest")
        out[i] = Y[i] - base
    return out


def dwt_soft_1d(Y: np.ndarray, wavelet: str = "sym4", level: int = 4) -> np.ndarray:
    out = np.empty_like(Y)
    n = Y.shape[1]
    for i in range(len(Y)):
        coeffs = pywt.wavedec(Y[i], wavelet, level=level, mode="symmetric")
        # Robust noise sigma from finest detail subband (Donoho-Johnstone universal threshold)
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745 + 1e-12
        thr = sigma * np.sqrt(2.0 * np.log(n))
        new_c = [coeffs[0]] + [pywt.threshold(c, thr, mode="soft") for c in coeffs[1:]]
        rec = pywt.waverec(new_c, wavelet, mode="symmetric")
        out[i] = rec[:n]
    return out


def ecg_hp05_dwt(Y: np.ndarray, fs: float = 360.0) -> np.ndarray:
    return dwt_soft_1d(ecg_hp05(Y, fs=fs), wavelet="sym4", level=4)


def ecg_deepfilter_metrics(X_mv: np.ndarray, Xhat_mv: np.ndarray) -> dict[str, float]:
    diff = X_mv - Xhat_mv
    ssd = np.sum(diff ** 2, axis=1)
    mad = np.max(np.abs(diff), axis=1)
    mu_all = float(Xhat_mv.mean())
    denom = np.sqrt(np.sum((Xhat_mv - mu_all) ** 2, axis=1)) + 1e-12
    prd_df = 100.0 * np.sqrt(ssd) / denom
    cos = np.sum(X_mv * Xhat_mv, axis=1) / (
        np.sqrt(np.sum(X_mv ** 2, axis=1) * np.sum(Xhat_mv ** 2, axis=1)) + 1e-12
    )
    return {
        "SSD": float(np.mean(ssd)),
        "MAD": float(np.mean(mad)),
        "PRD_DF": float(np.mean(prd_df)),
        "COS": float(np.mean(cos)),
    }


# ---------- sEMG Classical Filters (fs = 1000 Hz, T = 2000) ----------

def emg_bp20_450_notch60(Y: np.ndarray, fs: float = 1000.0) -> np.ndarray:
    b_bp, a_bp = butter(4, [20.0 / (0.5 * fs), 450.0 / (0.5 * fs)], btype="bandpass")
    z = filtfilt(b_bp, a_bp, Y, axis=1)
    for f0 in (60.0, 120.0, 180.0):
        b_n, a_n = iirnotch(f0 / (0.5 * fs), Q=30.0)
        z = filtfilt(b_n, a_n, z, axis=1)
    return z


def emg_hp30_notch60(Y: np.ndarray, fs: float = 1000.0) -> np.ndarray:
    b_hp, a_hp = butter(4, 30.0 / (0.5 * fs), btype="highpass")
    z = filtfilt(b_hp, a_hp, Y, axis=1)
    b_n, a_n = iirnotch(60.0 / (0.5 * fs), Q=30.0)
    return filtfilt(b_n, a_n, z, axis=1)


def emg_adaptive_notch_pli(Y: np.ndarray, fs: float = 1000.0) -> np.ndarray:
    # Per-segment spectral peak-tracked narrowband notch in 58-62 Hz (ideal classical PLI filter)
    n = Y.shape[1]
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mask = (freqs >= 58.0) & (freqs <= 62.0)
    f_band = freqs[mask]
    out = np.empty_like(Y)
    for i in range(len(Y)):
        spec = np.abs(np.fft.rfft(Y[i]))[mask]
        f0 = float(f_band[int(np.argmax(spec))])
        b_n, a_n = iirnotch(f0 / (0.5 * fs), Q=30.0)
        out[i] = filtfilt(b_n, a_n, Y[i])
    return out


def emg_dwt_db4(Y: np.ndarray) -> np.ndarray:
    return dwt_soft_1d(Y, wavelet="db4", level=4)


def run_ecg(prep_root: Path, out_dir: Path) -> None:
    filters = [
        ("HP_0.5Hz", ecg_hp05),
        ("Median_200_600ms", ecg_median_bw),
        ("BP_0.5_40Hz", ecg_bp_05_40),
        ("DWT_Sym4", lambda y: dwt_soft_1d(y, "sym4", 4)),
        ("HP0.5_DWT_Sym4", ecg_hp05_dwt),
    ]
    rows = []
    for task in ("bw", "em", "ma"):
        pack_path = prep_root / f"qtdb_nstdb_deepfilter_{task}_nv1" / "test.npy"
        if not pack_path.exists():
            print(f"[SKIP] Missing {pack_path}")
            continue
        pack = np.load(pack_path, allow_pickle=True).item()
        Y = pack["Y"].astype(np.float64)
        X = pack["X"].astype(np.float64)
        sigma = pack["sigma_y"].astype(np.float64)[:, None]
        X_mv = X * sigma
        for name, fn in filters:
            Xhat = fn(Y)
            m = compute_denoising_metrics(X.astype(np.float32), Xhat.astype(np.float32), fs=360.0)
            dfm = ecg_deepfilter_metrics(X_mv, Xhat * sigma)
            row = {
                "task": task, "baseline": name, "n_segments": len(Y),
                "CC": float(m["CC"]), "SDR": float(m["SDR"]),
                "T_RRMSE": float(m["T_RRMSE"]), "S_RRMSE": float(m["S_RRMSE"]),
                **dfm,
            }
            rows.append(row)
            print(f"[ECG {task}] {name:16s} | CC={row['CC']:.4f} SDR={row['SDR']:+.2f} SSD={row['SSD']:.2f} PRD_DF={row['PRD_DF']:.1f}")
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "ecg_classical_baselines.csv", index=False)


def run_emg(prep_root: Path, out_dir: Path) -> None:
    filters = [
        ("BP20_450_Notch60", emg_bp20_450_notch60),
        ("HP30_Notch60", emg_hp30_notch60),
        ("AdaptiveNotch_PLI", emg_adaptive_notch_pli),
        ("DWT_DB4", emg_dwt_db4),
    ]
    rows = []
    for task in ("ecg", "moa", "pli"):
        pack_path = prep_root / f"ninapro_db2_{task}" / "test.npy"
        if not pack_path.exists():
            print(f"[SKIP] Missing {pack_path}")
            continue
        pack = np.load(pack_path, allow_pickle=True).item()
        Y = pack["Y"].astype(np.float64)
        X = pack["X"].astype(np.float64)
        snr_in = pack["snr_db"].astype(np.float64)
        for name, fn in filters:
            Xhat = fn(Y)
            m = compute_denoising_metrics(X.astype(np.float32), Xhat.astype(np.float32), fs=1000.0)
            em = emg_metrics(X, Xhat)
            snr_out = 10.0 * np.log10(np.sum(X ** 2, axis=1) / (np.sum((X - Xhat) ** 2, axis=1) + 1e-20))
            snr_imp = float(np.mean(snr_out - snr_in))
            row = {
                "task": task, "baseline": name, "n_segments": len(Y),
                "CC": float(m["CC"]), "SDR": float(m["SDR"]), "SNR_imp": snr_imp,
                "T_RRMSE": float(m["T_RRMSE"]), "S_RRMSE": float(m["S_RRMSE"]),
                "PRD": float(np.mean(em["PRD"])),
                "ARV_RMSE": float(np.mean(em["ARV_RMSE"])),
                "MF_RMSE": float(np.mean(em["MF_RMSE"])),
            }
            rows.append(row)
            print(f"[sEMG {task}] {name:18s} | CC={row['CC']:.4f} SDR={row['SDR']:+.2f} dSNR={row['SNR_imp']:+.2f} MF={row['MF_RMSE']:.2f}")
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "emg_classical_baselines.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--modality", choices=["all", "ecg", "emg"], default="all")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.modality in ("all", "ecg"):
        run_ecg(a.prep_root, a.out_dir)
    if a.modality in ("all", "emg"):
        run_emg(a.prep_root, a.out_dir)


if __name__ == "__main__":
    main()
