#!/usr/bin/env python3
"""CPSC2018 : independent diagnostic replication of the PTB-XL result.

Data: CPSC2018 training set as distributed in PhysioNet/CinC Challenge 2020 v1.0.2 (training/cpsc_2018;
6,877 12-lead recordings, 500 Hz, 6-60 s, one recording per patient). Labels: the 9 CPSC classes from
the SNOMED-CT codes in the '#Dx' header line (multi-label). Recordings with none of the 9 codes are
dropped (counted).
Pipeline: identical to the PTB-XL deterministic pipeline (scripts/evaluate_ecg_ptbxl.py): every lead
denoised separately (500 -> 360 Hz, overlap-add, back; batched), the same record features (NeuroKit2
lead-II R-peaks, per-lead median-template features, band powers), median imputation + StandardScaler +
one-vs-rest class-balanced logistic regression. There is no public test split, so out-of-fold
predictions come from a fixed 5-fold split (StratifiedKFold on the first listed label, shuffle,
random_state 42); matched inputs (each condition trained and tested on its own features).
Endpoint: macro AUROC over the 9 classes (out-of-fold). Inference unit: recording (= patient).
Outputs: cpsc2018_oof_probabilities.csv (same layout as ptbxl_test_probabilities.csv), cpsc2018_summary.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from ecg_emg_denoise_benchmark.ecg_downstream import checkpoint_dirs, load_denoiser  # noqa: E402
from evaluate_ecg_ptbxl import denoise_records, record_features  # noqa: E402

CODES = {"NORM": "426783006", "AF": "164889003", "IAVB": "270492004", "LBBB": "164909002", "RBBB": "59118001",
         "PAC": "284470004", "PVC": "164884008", "STD": "429622005", "STE": "164931005"}
CLASSES = list(CODES)


def read_record(hea: Path) -> tuple[np.ndarray, list[str], int]:
    lines = hea.read_text().splitlines()
    n_sig, fs = int(lines[0].split()[1]), int(lines[0].split()[2])
    gains = [float(re.match(r"[-+0-9.eE]+", l.split()[2]).group(0)) for l in lines[1:1 + n_sig]]  # e.g. "1000.0(0)/mV"
    dx = next((l.split(":", 1)[1].strip() for l in lines if l.lstrip("# ").startswith("Dx")), "")
    val = loadmat(str(hea.with_suffix(".mat")))["val"].astype(np.float32)
    return (val / np.asarray(gains, dtype=np.float32)[:, None]).T.copy(), [c.strip() for c in dx.split(",") if c.strip()], fs


def _read(path: str):
    return read_record(Path(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpsc-dir", type=Path, required=True, help=".../training/cpsc_2018")
    ap.add_argument("--denoiser-runs", type=Path, default=None)
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    heas = sorted(a.cpsc_dir.glob("g*/A*.hea"))
    if a.limit:
        heas = heas[:a.limit]
    with Pool(a.workers) as pool:
        recs = pool.map(_read, [str(h) for h in heas], chunksize=32)
    keep = [i for i, (_, dx, fs) in enumerate(recs) if fs == 500 and any(CODES[c] in dx for c in CLASSES)]
    print(f"recordings {len(recs)}, kept {len(keep)} (with a CPSC class at 500 Hz)", flush=True)
    names = [heas[i].stem for i in keep]
    raws = [recs[i][0] for i in keep]
    Y = np.array([[CODES[c] in recs[i][1] for c in CLASSES] for i in keep], dtype=int)
    first = np.array([next(k for k, c in enumerate(CLASSES) if CODES[c] in recs[i][1]) for i in keep])
    del recs
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(first)), first))
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    conds = [{"condition": "raw", "width": None, "seed": None, "run_dir": None}]
    if a.denoiser_runs:
        conds += checkpoint_dirs(a.denoiser_runs, [int(w) for w in a.widths.split(",")], [int(s) for s in a.seeds.split(",")])
    probs, summ = [], []
    for c in conds:
        xs = raws if c["run_dir"] is None else denoise_records(load_denoiser(c["run_dir"], dev), raws, dev)
        with Pool(a.workers) as pool:
            F = np.asarray(pool.map(record_features, xs, chunksize=16))
        P = np.zeros(Y.shape, dtype=float)
        for tr, te in folds:
            clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=5000, random_state=0)))
            clf.fit(F[tr], Y[tr])
            P[te] = clf.predict_proba(F[te])
        aucs = [roc_auc_score(Y[:, k], P[:, k]) for k in range(len(CLASSES))]
        summ.append({"condition": c["condition"], "width": c["width"], "seed": c["seed"], "macro_auroc": float(np.mean(aucs)),
                     **{f"auroc_{k}": v for k, v in zip(CLASSES, aucs)}, "n": len(Y),
                     "n_feature_nan_rows": int(np.isnan(F).any(axis=1).sum())})
        dfp = pd.DataFrame(P, columns=[f"p_{k}" for k in CLASSES])
        dfp.insert(0, "condition", c["condition"]); dfp.insert(1, "width", c["width"]); dfp.insert(2, "seed", c["seed"])
        dfp.insert(3, "ecg_id", names); dfp.insert(4, "patient_id", names)
        for k, cl in enumerate(CLASSES):
            dfp[f"y_{cl}"] = Y[:, k]
        probs.append(dfp)
        print(f"{c['condition']}: macro AUROC {summ[-1]['macro_auroc']:.4f}", flush=True)
        pd.concat(probs).to_csv(a.out_dir / "cpsc2018_oof_probabilities.csv", index=False)
        pd.DataFrame(summ).to_csv(a.out_dir / "cpsc2018_summary.csv", index=False)


if __name__ == "__main__":
    main()
