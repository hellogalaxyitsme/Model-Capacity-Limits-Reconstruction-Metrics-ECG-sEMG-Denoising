#!/usr/bin/env python3
"""QTDB delineation downstream evaluation .

14 DeepFilter test records (never used to train any denoiser), channel 1, 250 Hz.
Fixed pipeline per condition (raw; each continuous mixed-noise checkpoint): nk.ecg_clean (neurokit) -> nk.ecg_peaks
(neurokit) -> nk.ecg_delineate(method="dwt"). Reference: q1c manual annotations; onset '(' immediately
before and offset ')' immediately after the wave symbol ('p' P wave, 'N' QRS, 't' T wave).
Fiducials: P-onset, QRS-onset, QRS-offset, T-offset. Each annotated fiducial is matched to the
nearest detected fiducial of the same type within +/-150 ms. Endpoint per record: MAE (ms) per
fiducial, composite = mean over fiducials present in that record; detection rate as secondary.
Output: qtdb_delineation_per_record.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecg_emg_denoise_benchmark.ecg_downstream import checkpoint_dirs, denoise_signal, load_denoiser  # noqa: E402

TEST_RECORDS = ["sel123", "sel233", "sel302", "sel307", "sel820", "sel853", "sel16420", "sel16795",
                "sele0106", "sele0121", "sel32", "sel49", "sel14046", "sel15814"]
FIDS = {"P_on": ("p", "on", "ECG_P_Onsets"), "QRS_on": ("N", "on", "ECG_R_Onsets"),
        "QRS_off": ("N", "off", "ECG_R_Offsets"), "T_off": ("t", "off", "ECG_T_Offsets")}


def reference(ann) -> dict[str, np.ndarray]:
    sym, smp = ann.symbol, np.asarray(ann.sample)
    out = {k: [] for k in FIDS}
    for i, s in enumerate(sym):
        for k, (wave, side, _) in FIDS.items():
            if s != wave:
                continue
            if side == "on" and i > 0 and sym[i - 1] == "(":
                out[k].append(smp[i - 1])
            if side == "off" and i + 1 < len(sym) and sym[i + 1] == ")":
                out[k].append(smp[i + 1])
    return {k: np.asarray(v) for k, v in out.items()}


def evaluate(x: np.ndarray, fs: int, ref: dict) -> dict:
    import neurokit2 as nk
    clean = nk.ecg_clean(x, sampling_rate=fs, method="neurokit")
    _, info = nk.ecg_peaks(clean, sampling_rate=fs, method="neurokit")
    _, waves = nk.ecg_delineate(clean, info["ECG_R_Peaks"], sampling_rate=fs, method="dwt")
    tol = 0.150 * fs
    res, maes = {}, []
    for k, (_, _, key) in FIDS.items():
        det = np.asarray([v for v in waves.get(key, []) if v is not None and np.isfinite(v)], dtype=float)
        r = ref[k]
        res[f"{k}_n_ref"] = len(r)
        if len(r) == 0:
            res[f"{k}_mae_ms"] = np.nan; res[f"{k}_det_rate"] = np.nan
            continue
        if len(det) == 0:
            res[f"{k}_mae_ms"] = np.nan; res[f"{k}_det_rate"] = 0.0
            continue
        det.sort()
        idx = np.clip(np.searchsorted(det, r), 1, len(det) - 1) if len(det) > 1 else np.zeros(len(r), int)
        cand = np.stack([det[np.maximum(idx - 1, 0)], det[idx]]) if len(det) > 1 else det[idx][None, :]
        d = np.min(np.abs(cand - r[None, :]), axis=0)
        ok = d <= tol
        res[f"{k}_det_rate"] = float(ok.mean())
        res[f"{k}_mae_ms"] = float(d[ok].mean() / fs * 1000) if ok.any() else np.nan
        if ok.any():
            maes.append(res[f"{k}_mae_ms"])
    res["composite_mae_ms"] = float(np.mean(maes)) if maes else np.nan
    # Three-fiducial sensitivity: NeuroKit2 DWT QRS-onset markers fall on the P wave in some records,
    # so a 3-fiducial composite without QRS-onset is also reported (not a replacement for the primary).
    m3 = [res[f"{k}_mae_ms"] for k in ("P_on", "QRS_off", "T_off") if np.isfinite(res.get(f"{k}_mae_ms", np.nan))]
    res["composite3_mae_ms"] = float(np.mean(m3)) if m3 else np.nan
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qtdb-dir", type=Path, required=True)
    ap.add_argument("--denoiser-runs", type=Path, default=None)
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    recs = {}
    for r in TEST_RECORDS:
        sig, f = wfdb.rdsamp(str(a.qtdb_dir / r))
        recs[r] = (sig[:, 0].astype(np.float64), int(f["fs"]), reference(wfdb.rdann(str(a.qtdb_dir / r), "q1c")))
    conds = [{"condition": "raw", "width": None, "seed": None, "run_dir": None}]
    if a.denoiser_runs:
        conds += checkpoint_dirs(a.denoiser_runs, [int(w) for w in a.widths.split(",")], [int(s) for s in a.seeds.split(",")])
    rows = []
    for c in conds:
        model = load_denoiser(c["run_dir"], dev) if c["run_dir"] else None
        for r, (x, fs, ref) in recs.items():
            xx = x if model is None else denoise_signal(model, x, fs, dev)
            rows.append({"condition": c["condition"], "width": c["width"], "seed": c["seed"], "record": r,
                         **evaluate(xx, fs, ref)})
        d = pd.DataFrame(rows)
        print(f"{c['condition']}: composite MAE {d[d.condition == c['condition']]['composite_mae_ms'].mean():.2f} ms", flush=True)
        d.to_csv(a.out_dir / "qtdb_delineation_per_record.csv", index=False)


if __name__ == "__main__":
    main()
