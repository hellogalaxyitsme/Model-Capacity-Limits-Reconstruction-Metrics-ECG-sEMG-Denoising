#!/usr/bin/env python3
"""GRABMyo : real recordings, no added noise -- GRABMyo 1.1.0.

GRABMyo: 43 subjects x 3 sessions (different days), 17 classes (16 gestures + rest) x 7 trials x 5 s, 2048 Hz,
forearm (F1-F16) and wrist (W1-W12) electrode sets (U1-U4 unused), WFDB, physical units (mV).
Input conditions (classifier trained and tested on the same condition):
  raw : 2048 -> 1000 Hz (polyphase, anti-alias), per-trial mean removed, nothing else;
  conv : raw + 4th-order zero-phase Butterworth band-pass 20-450 Hz + IIR notches (Q 30) at the mains
          frequency and harmonics < 450 Hz (mains chosen once from subject 1, session 1, before any accuracy);
  den : raw denoised by the DB2 mixed denoisers (runs/emg_mixed, folds A and B x seeds x widths), per channel,
          overlap-add (2,000-sample windows, stride 1,000, per-window SD normalisation) within each trial.
Splits: within-session (train trials 1-4, test 5-7, each session) and cross-day (train session 1, test 2 and 3).
Features: Hudgins TD (MAV, WL, ZC, SSC; ZC/SSC threshold 0.01 x channel SD of the split's training data) on
200-ms windows, 100-ms step; label = trial gesture. Classifiers: LDA (lsqr, auto shrinkage) for every condition;
linear SVM for raw, conv and the primary widths 6 and 16.
No-reference artefact indices per trial and channel (Welch, 1-s segments): mains ratio = power within +-1 Hz of
mains harmonics < 450 Hz / 20-450 Hz power; LF ratio = power < 20 Hz / power <= 450 Hz; medians per subject.
Outputs: grabmyo_accuracy.csv, grabmyo_artifact_indices.csv, grabmyo_mains.json
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt, welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_emg_gesture import load_model  # noqa: E402

FS = 1000
WIN, STRIDE = 2000, 1000
FW, FSTEP = 200, 100
N_GEST, N_TRIAL = 17, 7
SETS = {"forearm": [f"F{i}" for i in range(1, 17)], "wrist": [f"W{i}" for i in range(1, 13)]}
PRIMARY_W = (6, 16)


def load_session(root: Path, sess: int, subj: int):
    """-> X (N, 5000, 28) float32 (forearm then wrist), gesture (N,), trial (N,)."""
    import wfdb
    names = SETS["forearm"] + SETS["wrist"]
    X, G, T = [], [], []
    d = root / f"Session{sess}" / f"session{sess}_participant{subj}"
    for g in range(1, N_GEST + 1):
        for t in range(1, N_TRIAL + 1):
            r = wfdb.rdrecord(str(d / f"session{sess}_participant{subj}_gesture{g}_trial{t}"))
            idx = [r.sig_name.index(n) for n in names]
            x = resample_poly(r.p_signal[:, idx].astype(np.float64), 125, 256, axis=0)
            X.append((x - x.mean(0)).astype(np.float32)); G.append(g); T.append(t)
    n = min(len(x) for x in X)
    return np.stack([x[:n] for x in X]), np.asarray(G), np.asarray(T)


def detect_mains(X: np.ndarray) -> dict:
    f, p = welch(X, fs=FS, nperseg=1000, axis=1)  # (N, F, C)
    p = np.median(p, axis=(0, 2))
    def peak(f0):
        on = p[(f >= f0 - 1) & (f <= f0 + 1)].mean()
        off = p[((f >= f0 - 6) & (f <= f0 - 3)) | ((f >= f0 + 3) & (f <= f0 + 6))].mean()
        return float(on / off)
    r50, r60 = peak(50), peak(60)
    return {"mains_hz": 60 if r60 >= r50 else 50, "peak_ratio_50": r50, "peak_ratio_60": r60}


def conventional(X: np.ndarray, mains: int) -> np.ndarray:
    y = sosfiltfilt(butter(4, [20, 450], btype="band", fs=FS, output="sos"), X, axis=1)
    for h in range(mains, 450, mains):
        b, a = iirnotch(h, 30, fs=FS)
        y = filtfilt(b, a, y, axis=1)
    return y.astype(np.float32)


@torch.no_grad()
def denoise_trials(model, X: np.ndarray, dev, batch: int = 4096) -> np.ndarray:
    N, T, C = X.shape
    starts = list(range(0, T - WIN + 1, STRIDE))
    if starts[-1] != T - WIN:
        starts.append(T - WIN)
    w = np.stack([X[:, s:s + WIN, :] for s in starts], axis=1)          # (N, S, WIN, C)
    w = np.ascontiguousarray(w.transpose(0, 1, 3, 2)).reshape(-1, WIN)   # (N*S*C, WIN)
    sig = w.std(axis=1, keepdims=True) + 1e-8
    nw = (w / sig).astype(np.float32)
    out = np.empty_like(nw)
    for i in range(0, len(nw), batch):
        out[i:i + batch] = model(torch.from_numpy(nw[i:i + batch])[:, None, :].to(dev))[:, 0, :].cpu().numpy()
    out = (out * sig).reshape(N, len(starts), C, WIN).transpose(0, 1, 3, 2)  # (N, S, WIN, C)
    res = np.zeros((N, T, C), np.float32); cnt = np.zeros(T, np.float32)
    for k, s in enumerate(starts):
        res[:, s:s + WIN, :] += out[:, k]; cnt[s:s + WIN] += 1
    return res / cnt[None, :, None]


def td(X: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """X (N, T, C) -> features (N, nwin, 4C)."""
    starts = range(0, X.shape[1] - FW + 1, FSTEP)
    W = np.stack([X[:, s:s + FW, :] for s in starts], axis=1)  # (N, nw, FW, C)
    d = np.diff(W, axis=2)
    mav = np.abs(W).mean(2); wl = np.abs(d).sum(2)
    zc = ((W[:, :, :-1] * W[:, :, 1:] < 0) & (np.abs(d) >= thr)).sum(2)
    ssc = ((d[:, :, :-1] * d[:, :, 1:] < 0) & ((np.abs(d[:, :, :-1]) >= thr) | (np.abs(d[:, :, 1:]) >= thr))).sum(2)
    return np.concatenate([mav, wl, zc, ssc], axis=2).astype(np.float32)


def artifact_indices(X: np.ndarray, mains: int) -> tuple[float, float]:
    f, p = welch(X, fs=FS, nperseg=1000, axis=1)  # (N, F, C)
    band = (f >= 20) & (f <= 450)
    mm = np.zeros_like(f, bool)
    for h in range(mains, 450, mains):
        mm |= (f >= h - 1) & (f <= h + 1)
    mr = p[:, mm].sum(1) / (p[:, band].sum(1) + 1e-30)
    lf = p[:, f < 20].sum(1) / (p[:, f <= 450].sum(1) + 1e-30)
    return float(np.median(mr)), float(np.median(lf))


def classify(job):
    """job: (key, Ftr, ytr, Fte, yte, use_svm) -> (key, {clf: acc}, n_test)."""
    key, Ftr, ytr, Fte, yte, use_svm = job
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    clfs = [("TD_LDA", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))]
    if use_svm:
        clfs.append(("TD_SVM", make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=5000, random_state=0))))
    out = {}
    for name, c in clfs:
        c.fit(Ftr, ytr)
        out[name] = float((c.predict(Fte) == yte).mean())
    return key, out, int(len(yte))


def split_jobs(key, sess_data, cols, use_svm):
    """sess_data: {sess: (X, G, T)} for one condition. Within-session (per session) + cross-day jobs."""
    jobs = []
    for s, (X, G, T) in sess_data.items():
        Xs = X[:, :, cols]
        tr = T <= 4
        F = td(Xs, 0.01 * Xs[tr].std(axis=(0, 1)))
        nw = F.shape[1]
        jobs.append(((*key, "within", s), F[tr].reshape(-1, F.shape[2]), np.repeat(G[tr], nw),
                     F[~tr].reshape(-1, F.shape[2]), np.repeat(G[~tr], nw), use_svm))
    if 1 in sess_data and len(sess_data) > 1:
        X1 = sess_data[1][0][:, :, cols]
        thr = 0.01 * X1.std(axis=(0, 1))
        F1 = td(X1, thr); nw = F1.shape[1]
        Fte = [td(sess_data[s][0][:, :, cols], thr) for s in sess_data if s != 1]
        yte = [np.repeat(sess_data[s][1], nw) for s in sess_data if s != 1]
        jobs.append(((*key, "crossday", 0), F1.reshape(-1, F1.shape[2]), np.repeat(sess_data[1][1], nw),
                     np.concatenate([f.reshape(-1, f.shape[2]) for f in Fte]), np.concatenate(yte), use_svm))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grabmyo-dir", type=Path, required=True, help="folder holding Session1..3")
    ap.add_argument("--denoiser-runs", type=Path, required=True, help="runs/emg_mixed")
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--subjects", default="1-43")
    ap.add_argument("--sessions", default="1,2,3")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    lo, hi = (int(v) for v in a.subjects.split("-"))
    sessions = [int(s) for s in a.sessions.split(",")]
    models = {}
    for fold in ("A", "B"):
        for w in (int(v) for v in a.widths.split(",")):
            for s in (int(v) for v in a.seeds.split(",")):
                d = a.denoiser_runs / f"emg_mixed{fold}_cb_base{w}_seed{s}"
                if (d / "best.pt").exists() and (d / "summary.json").exists():
                    models[(fold, w, s)] = load_model(d, dev)
    print(f"denoisers: {len(models)} {sorted(models)}", flush=True)
    mf = a.out_dir / "grabmyo_mains.json"
    if mf.exists():
        mains = json.loads(mf.read_text())
    else:  # rule decided once from subject 1, session 1, before any accuracy is computed
        mains = detect_mains(load_session(a.grabmyo_dir, 1, 1)[0])
        mf.write_text(json.dumps(mains, indent=2))
    f0 = int(mains["mains_hz"])
    print("mains:", mains, flush=True)
    cols = {"forearm": list(range(16)), "wrist": list(range(16, 28))}
    acc_f, idx_f = a.out_dir / "grabmyo_accuracy.csv", a.out_dir / "grabmyo_artifact_indices.csv"
    acc_rows = pd.read_csv(acc_f).to_dict("records") if acc_f.exists() else []
    idx_rows = pd.read_csv(idx_f).to_dict("records") if idx_f.exists() else []
    done = {r["subject"] for r in acc_rows}
    for subj in range(lo, hi + 1):
        if subj in done:
            continue
        raw = {s: load_session(a.grabmyo_dir, s, subj) for s in sessions}
        conds = [("raw", None, None, None), ("conv", None, None, None)] + [("den", w, f, s) for (f, w, s) in sorted(models)]
        jobs = []
        for cond in conds:
            name, w, fold, seed = cond
            data = {}
            for s, (X, G, T) in raw.items():
                Y = X if name == "raw" else conventional(X, f0) if name == "conv" else denoise_trials(models[(fold, w, seed)], X, dev)
                data[s] = (Y, G, T)
                for es, c in cols.items():
                    mr, lf = artifact_indices(Y[:, :, c], f0)
                    idx_rows.append({"subject": subj, "session": s, "electrode_set": es, "condition": name, "width": w,
                                     "fold": fold, "seed": seed, "mains_ratio": mr, "lf_ratio": lf})
            use_svm = name != "den" or w in PRIMARY_W
            for es, c in cols.items():
                jobs += split_jobs((name, w, fold, seed, es), data, c, use_svm)
        with Pool(a.workers) as pool:
            res = pool.map(classify, jobs, chunksize=1)
        for (name, w, fold, seed, es, split, s), accs, n in res:
            for clf, acc in accs.items():
                acc_rows.append({"subject": subj, "electrode_set": es, "split": split, "session": s, "condition": name,
                                 "width": w, "fold": fold, "seed": seed, "classifier": clf, "accuracy": acc, "n_test_windows": n})
        pd.DataFrame(acc_rows).to_csv(acc_f, index=False)
        pd.DataFrame(idx_rows).to_csv(idx_f, index=False)
        cur = pd.DataFrame(acc_rows)
        cur = cur[(cur.subject == subj) & (cur.classifier == "TD_LDA") & (cur.split == "within")]
        msg = "; ".join(f"{es} raw {cur[(cur.electrode_set == es) & (cur.condition == 'raw')].accuracy.mean():.3f} "
                        f"conv {cur[(cur.electrode_set == es) & (cur.condition == 'conv')].accuracy.mean():.3f} "
                        f"den6 {cur[(cur.electrode_set == es) & (cur.width == 6)].accuracy.mean():.3f} "
                        f"den16 {cur[(cur.electrode_set == es) & (cur.width == 16)].accuracy.mean():.3f}" for es in cols)
        print(f"S{subj}: {msg}", flush=True)


if __name__ == "__main__":
    main()
