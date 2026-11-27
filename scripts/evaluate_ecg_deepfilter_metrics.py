#!/usr/bin/env python3
"""Per-segment evaluation of a trained run on a QTDB+NSTDB pack (shared metrics + DeepFilter metrics).

Writes into the run directory:
  per_segment_metrics.csv.gz one row per test segment: source IDs (record, noise window, ratio),
                               shared metrics in normalized units (CC, RMSE, T_RRMSE, S_RRMSE, SDR;
                               identical definitions to eval/metrics.py), SNR improvement
                               (SDR - input SNR, dB) and DeepFilter metrics in mV
  deepfilter_metrics_summary.csv overall and per amplitude bin, mean and SD, model and noisy input

DeepFilter metric definitions copy DeepFilter utils/metrics.py:
  SSD = sum (y - y_hat)^2; MAD = max |y - y_hat|;
  PRD = 100 sqrt( sum (y_hat - y)^2 / sum (y_hat - mean(y_all))^2 ), mean over ALL test samples;
  COS_SIM = cosine similarity per segment. Amplitude bins: strict inequalities as in DeepFilter.
The script fails if its mean test CC differs from the engine's summary.json by more than 1e-4.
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
from ecg_emg_denoise_benchmark.eval.metrics import (  # noqa: E402
    cc_np, psd_np, rmse_np, s_rrmse_from_psd_np, sdr_db_np, t_rrmse_np)
from ecg_emg_denoise_benchmark.models.factory import build_model_from_config  # noqa: E402

BINS = [(0.2, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.0)]
DF_KEYS = ["SSD", "MAD", "PRD", "COS_SIM"]
JNE_KEYS = ["CC", "RMSE", "T_RRMSE", "S_RRMSE", "SDR"]


def deepfilter_metrics(y: np.ndarray, yh: np.ndarray, global_mean: float) -> dict[str, np.ndarray]:
    d = y - yh
    return {"SSD": np.sum(d ** 2, axis=1), "MAD": np.max(np.abs(d), axis=1),
            "PRD": np.sqrt(np.sum((yh - y) ** 2, axis=1) / np.sum((yh - global_mean) ** 2, axis=1)) * 100,
            "COS_SIM": np.sum(y * yh, axis=1) / (np.linalg.norm(y, axis=1) * np.linalg.norm(yh, axis=1))}


def jne_metrics(x: np.ndarray, xh: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    x, xh = x.astype(np.float32), xh.astype(np.float32)
    _, px = psd_np(x, fs=fs)
    _, ph = psd_np(xh, fs=fs)
    return {"CC": cc_np(x, xh), "RMSE": rmse_np(x, xh), "T_RRMSE": t_rrmse_np(x, xh),
            "S_RRMSE": s_rrmse_from_psd_np(px, ph), "SDR": sdr_db_np(x, xh)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((a.run_dir / "config.resolved.json").read_text())
    summ = json.loads((a.run_dir / "summary.json").read_text())
    data = Path(cfg["data"])
    fs = float(cfg.get("fs", 360))

    p = load_synthetic_split(data, "test")
    Y, X, sig, lam = p["Y"], p["X"], p["sigma_y"], p["lambda"]
    snr_in = np.asarray(p["snr_db"], dtype=np.float64)  # realised input SNR = 10 log10(sum x^2 / sum a^2)
    model = build_model_from_config(cfg, Y.shape[1])
    ck = torch.load(a.run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state"])
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Y), 1024):
            preds.append(model(torch.from_numpy(Y[i:i + 1024])[:, None, :].to(dev))[:, 0, :].cpu().numpy())
    P = np.concatenate(preds)

    jm = jne_metrics(X, P, fs)
    if abs(float(jm["CC"].mean()) - summ["test"]["CC"]) > 1e-4:
        raise SystemExit(f"CC mismatch vs engine: {jm['CC'].mean():.6f} vs {summ['test']['CC']:.6f}")
    clean, est, noisy = (A.astype(np.float64) * sig[:, None] for A in (X, P, Y))
    gm = float(clean.mean())
    dm, dn = deepfilter_metrics(clean, est, gm), deepfilter_metrics(clean, noisy, gm)

    with open(data / "test_sources.csv") as fh:
        src = list(csv.DictReader(fh))
    with gzip.open(a.run_dir / "per_segment_metrics.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["segment_index", "record", "noise_start_abs", "amplitude_ratio", "input_snr_db"]
                   + JNE_KEYS + ["SNR_IMP_dB"] + DF_KEYS)
        for i in range(len(Y)):
            w.writerow([i, src[i]["record"], src[i]["noise_start_abs"], f"{lam[i]:.2f}", f"{snr_in[i]:.7g}"]
                       + [f"{jm[k][i]:.7g}" for k in JNE_KEYS] + [f"{jm['SDR'][i] - snr_in[i]:.7g}"]
                       + [f"{dm[k][i]:.7g}" for k in DF_KEYS])

    rows = []
    groups = [("all", np.ones(len(Y), bool))] + [(f"{lo}<r<{hi}", (lam > lo + 1e-6) & (lam < hi - 1e-6))
                                                  for lo, hi in BINS]
    for gname, mask in groups:
        for who, m in (("model", dm), ("noisy_input", dn)):
            row = {"group": gname, "input": who, "n": int(mask.sum())}
            for k in DF_KEYS:
                row[f"{k}_mean"], row[f"{k}_sd"] = float(m[k][mask].mean()), float(m[k][mask].std())
            rows.append(row)
    with open(a.run_dir / "deepfilter_metrics_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if not a.quiet:
        for r in rows:
            print(f"{r['group']:>11} {r['input']:>11} n={r['n']:>5}  "
                  + "  ".join(f"{k}={r[f'{k}_mean']:.3f}({r[f'{k}_sd']:.3f})" for k in DF_KEYS))


if __name__ == "__main__":
    main()
