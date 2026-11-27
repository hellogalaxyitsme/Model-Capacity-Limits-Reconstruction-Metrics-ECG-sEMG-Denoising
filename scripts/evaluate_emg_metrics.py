#!/usr/bin/env python3
"""Per-segment evaluation of a trained run on a NinaPro DB2 sEMG pack (shared metrics + sEMG metrics).

Writes into the run directory:
  per_segment_metrics.csv.gz one row per test segment: subject, noise type/source, target and realised
                              input SNR; shared metrics in normalised units (CC, RMSE, T_RRMSE, S_RRMSE, SDR,
                              eval/metrics.py definitions), SNR_IMP_dB (= SDR - input SNR); sEMG metrics on
                              the max-|x|-normalised scale (TrustEMG-Net Sec. III-E): RMSE_emg, PRD (%),
                              ARV_RMSE (ARV over non-overlapping 200-sample windows), MF_RMSE (Hz; mean
                              frequency of the STFT magnitude over 10-500 Hz in non-overlapping 200-ms
                              windows; segments are already restricted to active periods).
  emg_metrics_summary.csv mean/SD overall and per target SNR, for the model and the noisy input.
Fails if its mean CC differs from the engine's summary.json by more than 1e-4.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecg_emg_denoise_benchmark.data import load_synthetic_split  # noqa: E402
from ecg_emg_denoise_benchmark.eval.metrics import cc_np, psd_np, rmse_np, s_rrmse_from_psd_np, sdr_db_np, t_rrmse_np  # noqa: E402
from ecg_emg_denoise_benchmark.models.factory import build_model_from_config  # noqa: E402

JNE_KEYS = ["CC", "RMSE", "T_RRMSE", "S_RRMSE", "SDR"]
EMG_KEYS = ["RMSE_emg", "PRD", "ARV_RMSE", "MF_RMSE"]
FS = 1000
WIN = 200


def arv(x: np.ndarray) -> np.ndarray:
    n = (x.shape[1] // WIN) * WIN
    return np.abs(x[:, :n]).reshape(len(x), -1, WIN).mean(axis=2)


def mf(x: np.ndarray) -> np.ndarray:
    n = (x.shape[1] // WIN) * WIN
    seg = x[:, :n].reshape(len(x), -1, WIN)
    spec = np.abs(np.fft.rfft(seg * np.hanning(WIN), axis=2))
    f = np.fft.rfftfreq(WIN, 1 / FS)
    band = (f >= 10) & (f <= 500)
    s = spec[:, :, band]
    return (s * f[band]).sum(axis=2) / (s.sum(axis=2) + 1e-12)


def emg_metrics(x: np.ndarray, xh: np.ndarray) -> dict[str, np.ndarray]:
    d = x - xh
    return {"RMSE_emg": np.sqrt(np.mean(d ** 2, axis=1)),
            "PRD": np.sqrt(np.sum(d ** 2, axis=1) / np.sum(x ** 2, axis=1)) * 100,
            "ARV_RMSE": np.sqrt(np.mean((arv(x) - arv(xh)) ** 2, axis=1)),
            "MF_RMSE": np.sqrt(np.mean((mf(x) - mf(xh)) ** 2, axis=1))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((a.run_dir / "config.resolved.json").read_text())
    summ = json.loads((a.run_dir / "summary.json").read_text())
    data = Path(cfg["data"])
    p = load_synthetic_split(data, "test")
    Y, X, sig, lam = p["Y"], p["X"], p["sigma_y"], p["lambda"]
    snr_in = np.asarray(p["snr_db"], dtype=np.float64)
    model = build_model_from_config(cfg, Y.shape[1])
    ck = torch.load(a.run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state"])
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Y), 512):
            preds.append(model(torch.from_numpy(Y[i:i + 512])[:, None, :].to(dev))[:, 0, :].cpu().numpy())
    P = np.concatenate(preds)
    _, px = psd_np(X.astype(np.float32), fs=FS)
    _, ph = psd_np(P.astype(np.float32), fs=FS)
    jm = {"CC": cc_np(X, P), "RMSE": rmse_np(X, P), "T_RRMSE": t_rrmse_np(X, P),
          "S_RRMSE": s_rrmse_from_psd_np(px, ph), "SDR": sdr_db_np(X, P)}
    if abs(float(jm["CC"].mean()) - summ["test"]["CC"]) > 1e-4:
        raise SystemExit(f"CC mismatch vs engine: {jm['CC'].mean():.6f} vs {summ['test']['CC']:.6f}")
    clean, est, noisy = (A.astype(np.float64) * sig[:, None] for A in (X, P, Y))
    em, en = emg_metrics(clean, est), emg_metrics(clean, noisy)
    with open(data / "test_sources.csv") as fh:
        src = list(csv.DictReader(fh))
    with gzip.open(a.run_dir / "per_segment_metrics.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["segment_index", "subject", "noise_type", "noise_source", "noise_start", "target_snr_db",
                    "input_snr_db"] + JNE_KEYS + ["SNR_IMP_dB"] + EMG_KEYS + [f"{k}_noisy" for k in EMG_KEYS])
        for i in range(len(Y)):
            s = src[i]
            w.writerow([i, s["subject"], s["noise_type"], s["noise_source"], s["noise_start"], f"{lam[i]:.0f}",
                        f"{snr_in[i]:.7g}"] + [f"{jm[k][i]:.7g}" for k in JNE_KEYS] + [f"{jm['SDR'][i] - snr_in[i]:.7g}"]
                       + [f"{em[k][i]:.7g}" for k in EMG_KEYS] + [f"{en[k][i]:.7g}" for k in EMG_KEYS])
    rows = []
    for gname, mask in [("all", np.ones(len(Y), bool))] + [(f"snr{int(v)}", lam == v) for v in sorted(set(lam.tolist()))]:
        for who, m in (("model", {**em, "SNR_IMP_dB": jm["SDR"] - snr_in, "CC": jm["CC"]}), ("noisy_input", en)):
            row = {"group": gname, "input": who, "n": int(mask.sum())}
            for k, v in m.items():
                row[f"{k}_mean"], row[f"{k}_sd"] = float(v[mask].mean()), float(v[mask].std())
            rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("group", "input", "n"), k))
    with open(a.run_dir / "emg_metrics_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    if not a.quiet:
        for r in rows[:2]:
            print(r)


if __name__ == "__main__":
    main()
