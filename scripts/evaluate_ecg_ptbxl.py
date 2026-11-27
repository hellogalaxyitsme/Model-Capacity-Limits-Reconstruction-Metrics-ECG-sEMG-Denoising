#!/usr/bin/env python3
"""PTB-XL diagnostic-superclass downstream evaluation on unmodified recordings (deterministic).

PTB-XL v1.0.3, 500 Hz records, 12 leads x 10 s. Labels: diagnostic superclasses (NORM, MI, STTC, CD, HYP)
aggregated from scp_codes with scp_statements.diagnostic == 1 (standard PTB-XL aggregation); records
without any superclass are dropped. Folds: train 1-8, test 10 (fold 9 unused: no tuning).
Conditions: raw; each continuous mixed-noise checkpoint (every lead denoised separately: 500 -> 360 Hz, overlap-add, back).
Features (fixed): R-peaks on cleaned lead II (NeuroKit2 neurokit method) -> mean RR, SDNN, RMSSD, n beats;
per lead, median beat template (R-250 ms .. R+450 ms, cleaned lead): R amplitude, S amplitude
(min R..R+100 ms), QRS width proxy (time |template| > 50 % of its max within R+-100 ms), ST level
(mean R+80..R+120 ms minus mean R-100..R-60 ms), T amplitude (signed extreme R+200..R+400 ms), T area,
and relative Welch power 0.5-5 / 5-15 / 15-40 Hz. Classifier: median imputation + StandardScaler +
one-vs-rest class-balanced LogisticRegression; matched inputs.
Outputs: ptbxl_test_probabilities.csv (condition, ecg_id, patient_id, labels, probabilities),
ptbxl_summary.csv (macro AUROC and per-class AUROC on fold 10).
"""

from __future__ import annotations

import argparse
import ast
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecg_emg_denoise_benchmark.ecg_downstream import checkpoint_dirs, denoise_many_360, resample  # noqa: E402

FS = 500
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
PRE, POST = int(0.25 * FS), int(0.45 * FS)


def lead_feats(t: np.ndarray, sig: np.ndarray) -> list[float]:
    r = PRE
    w100 = int(0.1 * FS)
    seg = np.abs(t[r - w100:r + w100])
    width = float(np.sum(seg > 0.5 * seg.max()) / FS) if seg.max() > 0 else np.nan
    st = float(t[r + int(0.08 * FS):r + int(0.12 * FS)].mean() - t[r - int(0.10 * FS):r - int(0.06 * FS)].mean())
    tw = t[r + int(0.2 * FS):r + int(0.4 * FS)]
    t_amp = float(tw[np.argmax(np.abs(tw))])
    f, p = welch(sig, fs=FS, nperseg=min(len(sig), 2 * FS))
    tot = p[f >= 0.5].sum() + 1e-12
    bps = [float(p[(f >= lo) & (f < hi)].sum() / tot) for lo, hi in [(0.5, 5), (5, 15), (15, 40)]]
    return [float(t[r]), float(t[r:r + w100].min()), width, st, t_amp, float(tw.sum() / FS)] + bps


N_LEAD_FEATS = 9


def record_features(x: np.ndarray) -> np.ndarray:
    """x: (T, 12) at 500 Hz -> feature vector."""
    import neurokit2 as nk
    n_feat = 4 + 12 * N_LEAD_FEATS
    out = np.full(n_feat, np.nan)
    try:
        cl = np.stack([nk.ecg_clean(x[:, j], sampling_rate=FS, method="neurokit") for j in range(12)], axis=1)
        _, info = nk.ecg_peaks(cl[:, 1], sampling_rate=FS, method="neurokit")
        r = np.asarray(info["ECG_R_Peaks"], dtype=int)
    except Exception:
        return out
    if len(r) >= 3:
        rr = np.diff(r) / FS
        out[:4] = [rr.mean(), rr.std(ddof=1), np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 1 else np.nan, len(r)]
    good = [i for i in r if i - PRE >= 0 and i + POST <= len(cl)]
    if len(good) >= 1:
        for j in range(12):
            t = np.median(np.stack([cl[i - PRE:i + POST, j] for i in good]), axis=0)
            out[4 + j * N_LEAD_FEATS:4 + (j + 1) * N_LEAD_FEATS] = lead_feats(t, cl[:, j])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl-dir", type=Path, required=True)
    ap.add_argument("--denoiser-runs", type=Path, default=None)
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N records only")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    db = pd.read_csv(a.ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(a.ptbxl_dir / "scp_statements.csv", index_col=0)
    diag = scp[scp["diagnostic"] == 1]["diagnostic_class"]
    db["superclasses"] = db["scp_codes"].apply(lambda s: sorted({diag[k] for k in ast.literal_eval(s) if k in diag.index}))
    db = db[db["superclasses"].map(len) > 0]
    db = db[db["strat_fold"].isin(list(range(1, 9)) + [10])]
    if a.limit:
        db = pd.concat([db[db.strat_fold <= 8].iloc[:a.limit], db[db.strat_fold == 10].iloc[:a.limit // 4]])
    Y = np.array([[c in s for c in CLASSES] for s in db["superclasses"]], dtype=int)
    tr = (db["strat_fold"] <= 8).to_numpy(); te = (db["strat_fold"] == 10).to_numpy()
    print(f"records: train {tr.sum()}, test {te.sum()}; test patients {db.loc[te, 'patient_id'].nunique()}", flush=True)
    with Pool(a.workers) as pool:
        raws = pool.map(_load, [str(a.ptbxl_dir / f) for f in db["filename_hr"]], chunksize=64)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    conds = [{"condition": "raw", "width": None, "seed": None, "run_dir": None}]
    if a.denoiser_runs:
        conds += checkpoint_dirs(a.denoiser_runs, [int(w) for w in a.widths.split(",")], [int(s) for s in a.seeds.split(",")])
    probs, summ = [], []
    for c in conds:
        if c["run_dir"] is None:
            xs = raws
        else:
            from ecg_emg_denoise_benchmark.ecg_downstream import load_denoiser
            model = load_denoiser(c["run_dir"], dev)
            xs = denoise_records(model, raws, dev)
        with Pool(a.workers) as pool:
            F = np.asarray(pool.map(record_features, xs, chunksize=32))
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=5000, random_state=0)))
        clf.fit(F[tr], Y[tr])
        P = clf.predict_proba(F[te])
        aucs = [roc_auc_score(Y[te][:, k], P[:, k]) for k in range(5)]
        summ.append({"condition": c["condition"], "width": c["width"], "seed": c["seed"], "macro_auroc": float(np.mean(aucs)),
                     **{f"auroc_{k}": v for k, v in zip(CLASSES, aucs)}, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                     "n_feature_nan_rows": int(np.isnan(F).any(axis=1).sum())})
        dfp = pd.DataFrame(P, columns=[f"p_{k}" for k in CLASSES])
        dfp.insert(0, "condition", c["condition"]); dfp.insert(1, "width", c["width"]); dfp.insert(2, "seed", c["seed"])
        dfp.insert(3, "ecg_id", db.index[te]); dfp.insert(4, "patient_id", db.loc[te, "patient_id"].to_numpy())
        for k, cl in enumerate(CLASSES):
            dfp[f"y_{cl}"] = Y[te][:, k]
        probs.append(dfp)
        print(f"{c['condition']}: macro AUROC {summ[-1]['macro_auroc']:.4f}", flush=True)
        pd.concat(probs).to_csv(a.out_dir / "ptbxl_test_probabilities.csv", index=False)
        pd.DataFrame(summ).to_csv(a.out_dir / "ptbxl_summary.csv", index=False)


def denoise_records(model, raws: list[np.ndarray], dev, chunk: int = 256) -> list[np.ndarray]:
    """Every lead denoised separately (500 -> 360 Hz, overlap-add, back); windows of `chunk` records are
    batched together on the GPU (same result as per-lead denoise_360 calls)."""
    out = []
    for i in range(0, len(raws), chunk):
        part = raws[i:i + chunk]
        sigs = [resample(x[:, j], FS, 360) for x in part for j in range(12)]
        ys = denoise_many_360(model, sigs, dev)
        for r, x in enumerate(part):
            d = np.empty_like(x)
            for j in range(12):
                y = resample(ys[r * 12 + j], 360, FS)
                d[:, j] = (np.pad(y, (0, max(0, len(x) - len(y))), mode="edge"))[:len(x)]
            out.append(d)
    return out


def _load(path: str) -> np.ndarray:
    sig, _ = wfdb.rdsamp(path)
    return sig.astype(np.float32)


if __name__ == "__main__":
    main()
