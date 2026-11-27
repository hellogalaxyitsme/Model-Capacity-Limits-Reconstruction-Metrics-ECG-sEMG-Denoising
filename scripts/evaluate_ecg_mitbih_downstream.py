#!/usr/bin/env python3
"""MIT-BIH Arrhythmia downstream evaluation .

Conditions: raw (unmodified recordings) and each continuous mixed-noise denoiser checkpoint (denoised recordings).
For every condition and record (MLII lead, 360 Hz):
  downstream R-peak detection: NeuroKit2 ecg_clean + ecg_peaks, method "pantompkins1985"; reference = all
       beat annotations (AAMI N/S/V/F/Q symbols); one-to-one matching within +/-150 ms -> Se, PPV, F1.
  downstream HRV: SDNN and RMSSD (ms) over the record. Detected and reference peaks (annotated beat positions)
       both pass through nk.signal_fixpeaks(method="Kubios") and a 0.3-2.0 s interval filter; endpoint =
       absolute error . The frozen N-N reference is reported as nn_* columns.
  downstream AAMI beat classification (N, S, V, F; Q excluded), de Chazal-style features on the
       baseline-removed signal (median filters 200 ms then 600 ms) at reference beat positions:
       pre-RR, post-RR, local RR (mean of the 10 surrounding RR), average RR (mean RR within +/-5 min),
       10 QRS samples (R-50 ms..R+100 ms), 9 T samples (R+150 ms..R+500 ms). StandardScaler +
       shrinkage LDA (lsqr, auto shrinkage, equal priors), trained on DS1 and tested on DS2 with matched
       inputs (raw->raw, denoised->denoised with the same checkpoint).
Outputs (--out-dir): mitbih_per_record.csv (incl. per-record 4x4 confusion counts), mitbih_global.csv.
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecg_emg_denoise_benchmark.ecg_downstream import checkpoint_dirs, denoise_360, load_denoiser  # noqa: E402

FS = 360
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
AAMI = {**{s: "N" for s in "NLRej"}, **{s: "S" for s in "AaJS"}, **{s: "V" for s in "VE"}, "F": "F",
        **{s: "Q" for s in "/fQ"}}
CLASSES = ["N", "S", "V", "F"]
TOL = int(round(0.150 * FS))


def load_records(mit_dir: Path) -> dict:
    data = {}
    for r in DS1 + DS2:
        sig, f = wfdb.rdsamp(str(mit_dir / str(r)))
        ch = f["sig_name"].index("MLII")
        ann = wfdb.rdann(str(mit_dir / str(r)), "atr")
        keep = [i for i, s in enumerate(ann.symbol) if s in AAMI]
        data[r] = {"x": sig[:, ch].astype(np.float64), "samples": np.asarray(ann.sample)[keep],
                   "labels": np.array([AAMI[ann.symbol[i]] for i in keep])}
    return data


def match(ref: np.ndarray, det: np.ndarray) -> int:
    i = j = tp = 0
    while i < len(ref) and j < len(det):
        d = det[j] - ref[i]
        if abs(d) <= TOL:
            tp += 1; i += 1; j += 1
        elif d < 0:
            j += 1
        else:
            i += 1
    return tp


def hrv(rr_s: np.ndarray) -> tuple[float, float]:
    rr = rr_s[(rr_s >= 0.3) & (rr_s <= 2.0)] * 1000
    if len(rr) < 3:
        return np.nan, np.nan
    return float(np.std(rr, ddof=1)), float(np.sqrt(np.mean(np.diff(rr) ** 2)))


def beat_features(x: np.ndarray, samples: np.ndarray, labels: np.ndarray):
    base = median_filter(median_filter(x, size=71, mode="nearest"), size=215, mode="nearest")
    xf = x - base
    rr = np.diff(samples) / FS
    feats, labs, idx = [], [], []
    q_off = np.linspace(-0.050, 0.100, 10)
    t_off = np.linspace(0.150, 0.500, 9)
    for k in range(1, len(samples) - 1):
        if labels[k] == "Q":
            continue
        r = samples[k]
        if r - int(0.05 * FS) < 0 or r + int(0.5 * FS) >= len(x):
            continue
        pre, post = rr[k - 1], rr[k]
        local = rr[max(0, k - 5):k + 5].mean()
        t = samples / FS
        win = (t >= t[k] - 300) & (t <= t[k] + 300)
        avg = np.diff(samples[win]).mean() / FS if win.sum() > 2 else rr.mean()
        morph = np.concatenate([xf[r + np.round(q_off * FS).astype(int)], xf[r + np.round(t_off * FS).astype(int)]])
        feats.append(np.concatenate([[pre, post, local, avg], morph]))
        labs.append(labels[k]); idx.append(k)
    return np.asarray(feats), np.asarray(labs)


def per_record(args):
    import neurokit2 as nk
    rec, x, samples, labels = args
    clean = nk.ecg_clean(x, sampling_rate=FS, method="pantompkins1985")
    _, info = nk.ecg_peaks(clean, sampling_rate=FS, method="pantompkins1985")
    det = np.asarray(info["ECG_R_Peaks"], dtype=np.int64)
    tp = match(samples, det)
    se = tp / len(samples) if len(samples) else np.nan
    ppv = tp / len(det) if len(det) else np.nan
    f1 = 2 * tp / (len(samples) + len(det)) if (len(samples) + len(det)) else np.nan
    def fix(p):
        try:
            _, f_ = nk.signal_fixpeaks(p, sampling_rate=FS, iterative=True, method="Kubios")
            return np.asarray(f_, dtype=np.int64)
        except Exception:
            return np.asarray(p, dtype=np.int64)
    # Amendment (2026-11-24): the reference is the SAME HRV pipeline applied to the annotated beat
    # positions, so the error isolates detection; the N-N reference of the frozen text is kept as nn_* columns.
    nn_mask = (labels[:-1] == "N") & (labels[1:] == "N")
    sd_nn, rm_nn = hrv((np.diff(samples) / FS)[nn_mask])
    sd_ref, rm_ref = hrv(np.diff(fix(samples)) / FS)
    sd_det, rm_det = hrv(np.diff(fix(det)) / FS)
    feats, labs = beat_features(x, samples, labels)
    return rec, {"n_ref": len(samples), "n_det": len(det), "tp": tp, "se": se, "ppv": ppv, "f1": f1,
                 "sdnn_ref": sd_ref, "sdnn_det": sd_det, "sdnn_abs_err": abs(sd_det - sd_ref),
                 "rmssd_ref": rm_ref, "rmssd_det": rm_det, "rmssd_abs_err": abs(rm_det - rm_ref),
                 "nn_sdnn_ref": sd_nn, "nn_sdnn_abs_err": abs(sd_det - sd_nn),
                 "nn_rmssd_ref": rm_nn, "nn_rmssd_abs_err": abs(rm_det - rm_nn)}, feats, labs


def classify(train: list, test: dict):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xtr = np.concatenate([f for f, _ in train]); ytr = np.concatenate([l for _, l in train])
    present = [c for c in CLASSES if c in set(ytr)]
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                                                     priors=np.full(len(present), 1 / len(present))))
    clf.fit(Xtr, ytr)
    out = {}
    for rec, (f, l) in test.items():
        p = clf.predict(f)
        cm = np.zeros((4, 4), dtype=int)
        for yt, yp in zip(l, p):
            cm[CLASSES.index(yt), CLASSES.index(yp)] += 1
        out[rec] = cm
    return out


def macro_f1(cm: np.ndarray) -> tuple[float, list[float]]:
    f1s, rec = [], []
    for i in range(4):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan)
        rec.append(tp / cm[i, :].sum() if cm[i, :].sum() else np.nan)
    return float(np.nanmean(f1s)), rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mitdb-dir", type=Path, required=True)
    ap.add_argument("--denoiser-runs", type=Path, default=None, help="runs/ecg_b1a; omit for raw only")
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_records(a.mitdb_dir)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    conds = [{"condition": "raw", "width": None, "seed": None, "run_dir": None}]
    if a.denoiser_runs:
        conds += checkpoint_dirs(a.denoiser_runs, [int(w) for w in a.widths.split(",")], [int(s) for s in a.seeds.split(",")])
    rows, glob_rows = [], []
    for c in conds:
        if c["run_dir"] is None:
            sigs = {r: d["x"] for r, d in data.items()}
        else:
            model = load_denoiser(c["run_dir"], dev)
            sigs = {r: denoise_360(model, d["x"], dev) for r, d in data.items()}
        with Pool(a.workers) as pool:
            res = pool.map(per_record, [(r, sigs[r], data[r]["samples"], data[r]["labels"]) for r in DS1 + DS2])
        by = {r: (m, f, l) for r, m, f, l in res}
        cms = classify([(by[r][1], by[r][2]) for r in DS1], {r: (by[r][1], by[r][2]) for r in DS2})
        for r in DS1 + DS2:
            m = by[r][0]
            row = {"condition": c["condition"], "width": c["width"], "seed": c["seed"], "record": r,
                   "split": "DS1" if r in DS1 else "DS2", **m}
            if r in DS2:
                cm = cms[r]
                row["beat_n"] = int(cm.sum()); row["beat_acc"] = float(np.trace(cm) / cm.sum())
                for i, ci in enumerate(CLASSES):
                    for j, cj in enumerate(CLASSES):
                        row[f"cm_{ci}{cj}"] = int(cm[i, j])
            rows.append(row)
        total = sum(cms.values())
        mf1, recall = macro_f1(total)
        glob_rows.append({"condition": c["condition"], "width": c["width"], "seed": c["seed"], "macro_f1": mf1,
                          **{f"recall_{k}": v for k, v in zip(CLASSES, recall)},
                          "rpeak_f1_ds2_mean": float(np.mean([by[r][0]["f1"] for r in DS2]))})
        print(f"{c['condition']}: DS2 R-peak F1 {glob_rows[-1]['rpeak_f1_ds2_mean']:.4f}, beat macro-F1 {mf1:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(a.out_dir / "mitbih_per_record.csv", index=False)
        pd.DataFrame(glob_rows).to_csv(a.out_dir / "mitbih_global.csv", index=False)


if __name__ == "__main__":
    main()
