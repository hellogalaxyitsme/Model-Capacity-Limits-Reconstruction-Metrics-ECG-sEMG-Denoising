#!/usr/bin/env python3
"""Downstream conventional classical filter baselines & raw signal-quality indices on PTB-XL and CinC 2017."""

from __future__ import annotations

import argparse
import ast
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.io import loadmat
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, welch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_ecg_ptbxl import CLASSES as PTB_CLASSES, record_features as ptb_record_features  # noqa: E402
from evaluate_ecg_cinc2017 import f1s as cinc_f1s, features as cinc_features, oof_predict as cinc_oof  # noqa: E402


def bp_05_40(x: np.ndarray, fs: float) -> np.ndarray:
    b, a = butter(4, [0.5 / (fs / 2), 40.0 / (fs / 2)], btype="band")
    return filtfilt(b, a, x, axis=0).astype(np.float64)


def median_200_600_lp40(x: np.ndarray, fs: float) -> np.ndarray:
    k1 = int(round(0.200 * fs)) | 1
    k2 = int(round(0.600 * fs)) | 1
    b_lp, a_lp = butter(4, 40.0 / (fs / 2), btype="low")
    if x.ndim == 1:
        bl = median_filter(median_filter(x, size=k1), size=k2)
        return filtfilt(b_lp, a_lp, x - bl).astype(np.float64)
    out = np.empty_like(x, dtype=np.float64)
    for j in range(x.shape[1]):
        bl = median_filter(median_filter(x[:, j], size=k1), size=k2)
        out[:, j] = filtfilt(b_lp, a_lp, x[:, j] - bl)
    return out


def sqi_ratios(x: np.ndarray, fs: float) -> tuple[float, float]:
    sig = x[:, 1] if x.ndim == 2 else x  # Lead II for PTB-XL, single lead for CinC
    f, p = welch(sig, fs=fs, nperseg=min(len(sig), int(4 * fs)))
    inband = float(p[(f >= 0.5) & (f <= 40.0)].sum()) + 1e-12
    lf = float(p[f < 0.5].sum()) / inband
    hf = float(p[f > 40.0].sum()) / inband
    return lf, hf


def _load_ptb(path_str: str) -> np.ndarray:
    return wfdb.rdrecord(path_str).p_signal.astype(np.float64)


def _ptb_bp(x: np.ndarray) -> np.ndarray:
    return ptb_record_features(bp_05_40(x, 500.0))


def _ptb_med(x: np.ndarray) -> np.ndarray:
    return ptb_record_features(median_200_600_lp40(x, 500.0))


def _cinc_bp(x: np.ndarray) -> list[float]:
    return cinc_features(bp_05_40(x, 300.0))


def _cinc_med(x: np.ndarray) -> list[float]:
    return cinc_features(median_200_600_lp40(x, 300.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl-dir", type=Path, required=True)
    ap.add_argument("--cinc-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. PTB-XL classical baselines + fold-10 SQI
    print("=== PTB-XL Classical Downstream & SQI ===", flush=True)
    db = pd.read_csv(a.ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(a.ptbxl_dir / "scp_statements.csv", index_col=0)
    diag = scp[scp["diagnostic"] == 1]["diagnostic_class"]
    db["superclasses"] = db["scp_codes"].apply(lambda s: sorted({diag[k] for k in ast.literal_eval(s) if k in diag.index}))
    db = db[db["superclasses"].map(len) > 0]
    db = db[db["strat_fold"].isin(list(range(1, 9)) + [10])]
    Y = np.array([[c in s for c in PTB_CLASSES] for s in db["superclasses"]], dtype=int)
    tr = (db["strat_fold"] <= 8).to_numpy()
    te = (db["strat_fold"] == 10).to_numpy()
    with Pool(a.workers) as pool:
        raws = pool.map(_load_ptb, [str(a.ptbxl_dir / f) for f in db["filename_hr"]], chunksize=64)

    # SQI for fold 10
    sqi_ptb = [sqi_ratios(x, 500.0) for x, is_te in zip(raws, te) if is_te]
    pd.DataFrame({
        "ecg_id": db.index[te],
        "patient_id": db.loc[te, "patient_id"].to_numpy(),
        "lf_ratio": [r[0] for r in sqi_ptb],
        "hf_ratio": [r[1] for r in sqi_ptb],
    }).to_csv(a.out_dir / "ptbxl_fold10_sqi.csv", index=False)

    ptb_probs, ptb_summ = [], []
    for name, fn in [("BP_0.5_40Hz", _ptb_bp), ("Median_200_600_LP40", _ptb_med)]:
        with Pool(a.workers) as pool:
            F = np.asarray(pool.map(fn, raws, chunksize=32))
        clf = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=5000, random_state=0)),
        )
        clf.fit(F[tr], Y[tr])
        P = clf.predict_proba(F[te])
        aucs = [roc_auc_score(Y[te][:, k], P[:, k]) for k in range(5)]
        ptb_summ.append({
            "condition": name, "macro_auroc": float(np.mean(aucs)),
            **{f"auroc_{k}": v for k, v in zip(PTB_CLASSES, aucs)},
        })
        dfp = pd.DataFrame(P, columns=[f"p_{k}" for k in PTB_CLASSES])
        dfp.insert(0, "condition", name)
        dfp.insert(1, "ecg_id", db.index[te])
        dfp.insert(2, "patient_id", db.loc[te, "patient_id"].to_numpy())
        for k, cl in enumerate(PTB_CLASSES):
            dfp[f"y_{cl}"] = Y[te][:, k]
        ptb_probs.append(dfp)
        print(f"  PTB-XL {name}: macro AUROC = {ptb_summ[-1]['macro_auroc']:.4f}", flush=True)
    pd.concat(ptb_probs).to_csv(a.out_dir / "ptbxl_classical_probs.csv", index=False)
    pd.DataFrame(ptb_summ).to_csv(a.out_dir / "ptbxl_classical_summary.csv", index=False)

    # 2. CinC 2017 classical baselines + SQI
    print("=== CinC 2017 Classical Downstream & SQI ===", flush=True)
    v3 = pd.read_csv(a.cinc_dir / "REFERENCE-v3.csv", header=None, names=["record", "label_v3"])
    orig = pd.read_csv(a.cinc_dir / "training2017_extracted" / "training2017" / "REFERENCE.csv", header=None, names=["record", "label_orig"])
    lab = v3.merge(orig, on="record", how="inner")
    sigs = [loadmat(a.cinc_dir / "training2017_extracted" / "training2017" / f"{r}.mat")["val"][0].astype(np.float64) / 1000.0
            for r in lab["record"]]
    y3 = lab["label_v3"].to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y3)), y3))

    sqi_cinc = [sqi_ratios(x, 300.0) for x in sigs]
    pd.DataFrame({
        "record": lab["record"],
        "label_v3": y3,
        "lf_ratio": [r[0] for r in sqi_cinc],
        "hf_ratio": [r[1] for r in sqi_cinc],
    }).to_csv(a.out_dir / "cinc2017_sqi.csv", index=False)

    cinc_preds, cinc_summ = [], []
    for name, fn in [("BP_0.5_40Hz", _cinc_bp), ("Median_200_600_LP40", _cinc_med)]:
        with Pool(a.workers) as pool:
            F = np.asarray(pool.map(fn, sigs, chunksize=32))
        p3 = cinc_oof(F, y3, folds)
        res = cinc_f1s(y3, p3)
        cinc_summ.append({"condition": name, **res})
        cinc_preds.append(pd.DataFrame({"condition": name, "record": lab["record"], "label_v3": y3, "pred_v3": p3}))
        print(f"  CinC 2017 {name}: challenge F1 = {res['challenge_F1']:.4f}", flush=True)
    pd.concat(cinc_preds).to_csv(a.out_dir / "cinc2017_classical_preds.csv", index=False)
    pd.DataFrame(cinc_summ).to_csv(a.out_dir / "cinc2017_classical_summary.csv", index=False)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
