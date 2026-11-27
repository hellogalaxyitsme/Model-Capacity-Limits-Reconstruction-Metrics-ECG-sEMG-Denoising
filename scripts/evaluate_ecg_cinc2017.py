#!/usr/bin/env python3
"""PhysioNet/CinC 2017 downstream evaluation on unmodified recordings .

8,528 single-lead recordings, 300 Hz, labels from REFERENCE-v3.csv (primary) and
training2017/REFERENCE.csv (sensitivity). Conditions: raw; each continuous mixed-noise checkpoint (denoised at 360 Hz
by overlap-add and resampled back to 300 Hz). Fixed deterministic pipeline:
  features: NeuroKit2 ecg_clean/ecg_peaks (neurokit); RR features (rate, mean, SDNN, RMSSD, pNN50, CV,
  median |dRR|, fraction |dRR| > 50 ms, min/max RR, irregularity); median-beat template features
  (R and S amplitude, template SD, mean beat-template correlation, pre-QRS/P-region energy ratio);
  signal statistics (SD, skewness, kurtosis, relative Welch power 0.5-3/3-15/15-40/40-150 Hz,
  zero-crossing rate of the cleaned signal).
  classifier: median imputation + StandardScaler + class-balanced multinomial LogisticRegression;
  fixed StratifiedKFold(5, shuffle, random_state=42) on the v3 labels, identical for every condition;
  denoised/denoised vs raw/raw (features of train and test folds come from the same condition).
Outputs: cinc2017_predictions.csv (condition, record, labels, out-of-fold prediction per label set),
cinc2017_summary.csv (per-class F1, challenge F1 = mean of F1 over N, A, O).
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecg_emg_denoise_benchmark.ecg_downstream import checkpoint_dirs, denoise_signal, load_denoiser  # noqa: E402

FS = 300
FEATS = ["rate", "rr_mean", "sdnn", "rmssd", "pnn50", "rr_cv", "med_abs_drr", "frac_drr50", "rr_min", "rr_max",
         "irreg", "r_amp", "s_amp", "tmpl_sd", "beat_corr", "p_ratio", "sd", "skew", "kurt",
         "bp_0_3", "bp_3_15", "bp_15_40", "bp_40_150", "zcr"]


def features(x: np.ndarray) -> list[float]:
    import neurokit2 as nk
    out = dict.fromkeys(FEATS, np.nan)
    out["sd"], out["skew"], out["kurt"] = float(np.std(x)), float(skew(x)), float(kurtosis(x))
    f, p = welch(x, fs=FS, nperseg=min(len(x), 4 * FS))
    tot = p[(f >= 0.5)].sum() + 1e-12
    for k, (lo, hi) in {"bp_0_3": (0.5, 3), "bp_3_15": (3, 15), "bp_15_40": (15, 40), "bp_40_150": (40, 150)}.items():
        out[k] = float(p[(f >= lo) & (f < hi)].sum() / tot)
    try:
        clean = nk.ecg_clean(x, sampling_rate=FS, method="neurokit")
        out["zcr"] = float(np.mean(np.diff(np.sign(clean - clean.mean())) != 0))
        _, info = nk.ecg_peaks(clean, sampling_rate=FS, method="neurokit")
        r = np.asarray(info["ECG_R_Peaks"], dtype=int)
    except Exception:
        return [out[k] for k in FEATS]
    if len(r) >= 3:
        rr = np.diff(r) / FS
        drr = np.diff(rr)
        out.update(rate=len(r) / (len(x) / FS), rr_mean=rr.mean(), sdnn=rr.std(ddof=1),
                   rmssd=np.sqrt(np.mean(drr ** 2)) if len(drr) else np.nan,
                   pnn50=np.mean(np.abs(drr) > 0.05) if len(drr) else np.nan, rr_cv=rr.std(ddof=1) / rr.mean(),
                   med_abs_drr=np.median(np.abs(drr)) if len(drr) else np.nan,
                   frac_drr50=np.mean(np.abs(drr) > 0.05) if len(drr) else np.nan,
                   rr_min=rr.min(), rr_max=rr.max(), irreg=np.mean(np.abs(drr)) / rr.mean() if len(drr) else np.nan)
        pre, post = int(0.25 * FS), int(0.45 * FS)
        beats = np.stack([clean[i - pre:i + post] for i in r if i - pre >= 0 and i + post <= len(clean)]) \
            if any(i - pre >= 0 and i + post <= len(clean) for i in r) else None
        if beats is not None and len(beats) >= 2:
            t = np.median(beats, axis=0)
            out["r_amp"] = float(t[pre]); out["s_amp"] = float(t[pre:pre + int(0.1 * FS)].min())
            out["tmpl_sd"] = float(t.std())
            cc = [np.corrcoef(b, t)[0, 1] for b in beats]
            out["beat_corr"] = float(np.nanmean(cc))
            pw = t[pre - int(0.25 * FS):pre - int(0.08 * FS)]
            qrs = t[pre - int(0.05 * FS):pre + int(0.05 * FS)]
            out["p_ratio"] = float(np.sum((pw - pw.mean()) ** 2) / (np.sum((qrs - qrs.mean()) ** 2) + 1e-12))
    return [float(out[k]) for k in FEATS]


def oof_predict(F: np.ndarray, y: np.ndarray, folds: list) -> np.ndarray:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pred = np.empty(len(y), dtype=object)
    for tr, te in folds:
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(class_weight="balanced", max_iter=5000, random_state=0))
        clf.fit(F[tr], y[tr])
        pred[te] = clf.predict(F[te])
    return pred


def f1s(y, p) -> dict:
    out = {}
    for c in ["N", "A", "O", "~"]:
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        out[f"F1_{c}"] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    out["challenge_F1"] = float(np.mean([out["F1_N"], out["F1_A"], out["F1_O"]]))
    out["frac_pred_noisy"] = float(np.mean(p == "~"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cinc-dir", type=Path, required=True, help="project folder containing REFERENCE-v3.csv")
    ap.add_argument("--denoiser-runs", type=Path, default=None)
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N recordings only")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    from sklearn.model_selection import StratifiedKFold
    v3 = pd.read_csv(a.cinc_dir / "REFERENCE-v3.csv", header=None, names=["record", "label_v3"])
    orig = pd.read_csv(a.cinc_dir / "training2017_extracted" / "training2017" / "REFERENCE.csv", header=None,
                       names=["record", "label_orig"])
    lab = v3.merge(orig, on="record", how="inner")
    if a.limit:
        lab = lab.iloc[:a.limit]
    sigs = [loadmat(a.cinc_dir / "training2017_extracted" / "training2017" / f"{r}.mat")["val"][0].astype(np.float64) / 1000
            for r in lab["record"]]
    y3, yo = lab["label_v3"].to_numpy(), lab["label_orig"].to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y3)), y3))
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    conds = [{"condition": "raw", "width": None, "seed": None, "run_dir": None}]
    if a.denoiser_runs:
        conds += checkpoint_dirs(a.denoiser_runs, [int(w) for w in a.widths.split(",")], [int(s) for s in a.seeds.split(",")])
    preds, summ = [], []
    for c in conds:
        if c["run_dir"] is None:
            xs = sigs
        else:
            model = load_denoiser(c["run_dir"], dev)
            xs = [denoise_signal(model, x, FS, dev) for x in sigs]
        with Pool(a.workers) as pool:
            F = np.asarray(pool.map(features, xs, chunksize=32))
        p3, po = oof_predict(F, y3, folds), oof_predict(F, yo, folds)
        preds.append(pd.DataFrame({"condition": c["condition"], "width": c["width"], "seed": c["seed"],
                                   "record": lab["record"], "label_v3": y3, "pred_v3": p3,
                                   "label_orig": yo, "pred_orig": po}))
        summ.append({"condition": c["condition"], "width": c["width"], "seed": c["seed"],
                     **{f"v3_{k}": v for k, v in f1s(y3, p3).items()}, **{f"orig_{k}": v for k, v in f1s(yo, po).items()},
                     "n": len(y3), "n_feature_nan_rows": int(np.isnan(F).any(axis=1).sum())})
        print(f"{c['condition']}: challenge F1 v3 {summ[-1]['v3_challenge_F1']:.4f}", flush=True)
        pd.concat(preds).to_csv(a.out_dir / "cinc2017_predictions.csv", index=False)
        pd.DataFrame(summ).to_csv(a.out_dir / "cinc2017_summary.csv", index=False)


if __name__ == "__main__":
    main()
