#!/usr/bin/env python3
"""EMG downstream: NinaPro DB2 gesture recognition with matched denoising (H3b; downstream/downstream for EMG).

Data: NinaPro DB2 Exercise 1 (exercise B: 17 movements + rest), all 12 channels, subjects 1-40.
Preprocessing as for the denoiser packs: band-pass 20-500 Hz, 2 kHz -> 1 kHz, per-channel max-|x| scaling.
Standard within-subject repetition split: train repetitions 1, 3, 4, 6; test 2, 5.
Input states: 'clean' (unmodified recording) and synthetic contamination at --snrs (dB; default -10, 0, 10):
each channel is contaminated block-wise (2,000 samples) with one contaminant drawn from {ecg, moa, pli, bw,
wgn} using the TEST noise sources of prepare_emg_ninapro_db2.py (never seen by any denoiser), seed-fixed.
Denoising: overlap-add of the 2,000-sample denoiser (stride 1,000, per-window SD normalisation, uniform
averaging), each channel separately. Subject-disjoint denoisers: subjects 1-20 use fold-B models (trained
on 21-40), subjects 21-40 use fold-A models (trained on 1-20); widths --widths, seeds --seeds.
Classifiers (matched inputs: trained and tested on the same condition): Hudgins TD features (MAV, WL, ZC,
SSC; ZC/SSC threshold 0.01 x channel SD of the training data) per channel on 200-ms windows, 100-ms step,
windows with a single label only; LDA (lsqr, auto shrinkage) and linear SVM (C=1, standardised features).
Endpoint: per-subject test accuracy. Output: emg_gesture_per_subject.csv (subject, input state, condition,
width, seed, classifier, accuracy, n_test_windows).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from ecg_emg_denoise_benchmark.models.factory import build_model_from_config  # noqa: E402
from prepare_emg_ninapro_db2 import NoiseBank, load_emg  # noqa: E402

WIN, STRIDE = 2000, 1000
FW, FS_STEP = 200, 100
TRAIN_REPS, TEST_REPS = (1, 3, 4, 6), (2, 5)
KINDS = ["ecg", "moa", "pli", "bw", "wgn"]


def load_model(run_dir: Path, dev):
    cfg = json.loads((run_dir / "config.resolved.json").read_text())
    m = build_model_from_config(cfg, WIN)
    m.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)["model_state"])
    return m.to(dev).eval()


@torch.no_grad()
def denoise(model, emg: np.ndarray, dev, batch: int = 2048) -> np.ndarray:
    """emg (T, C): every channel denoised separately by overlap-add."""
    T, C = emg.shape
    starts = list(range(0, T - WIN + 1, STRIDE))
    if starts[-1] != T - WIN:
        starts.append(T - WIN)
    wins = np.stack([emg[s:s + WIN, c] for c in range(C) for s in starts]).astype(np.float32)
    sig = wins.std(axis=1, keepdims=True) + 1e-8
    out = np.empty_like(wins)
    nw = wins / sig
    for i in range(0, len(nw), batch):
        out[i:i + batch] = model(torch.from_numpy(nw[i:i + batch])[:, None, :].to(dev))[:, 0, :].cpu().numpy()
    out *= sig
    res = np.zeros_like(emg); cnt = np.zeros(T)
    k = 0
    for c in range(C):
        acc = np.zeros(T)
        for s in starts:
            acc[s:s + WIN] += out[k]; k += 1
            if c == 0:
                cnt[s:s + WIN] += 1
        res[:, c] = acc / np.maximum(cnt, 1)
    return res


def recon_metrics(clean: np.ndarray, est: np.ndarray) -> dict:
    """ reconstruction of the unmodified recording (T, C), per channel then averaged over channels."""
    from evaluate_emg_metrics import emg_metrics
    x, xh = clean.T.astype(np.float64), est.T.astype(np.float64)
    d = x - xh
    xc, hc = x - x.mean(1, keepdims=True), xh - xh.mean(1, keepdims=True)
    cc = (xc * hc).sum(1) / (np.sqrt((xc ** 2).sum(1) * (hc ** 2).sum(1)) + 1e-20)
    sdr = 10 * np.log10((x ** 2).sum(1) / ((d ** 2).sum(1) + 1e-20))
    em = emg_metrics(x, xh)
    return {"CC": float(cc.mean()), "SDR": float(sdr.mean()), "PRD": float(em["PRD"].mean()),
            "ARV_RMSE": float(em["ARV_RMSE"].mean()), "MF_RMSE": float(em["MF_RMSE"].mean())}


def contaminate(emg: np.ndarray, snr: float, bank: NoiseBank) -> np.ndarray:
    y = emg.copy()
    for c in range(emg.shape[1]):
        for s in range(0, emg.shape[0] - WIN + 1, WIN):
            x = emg[s:s + WIN, c]
            n, _ = bank.draw(KINDS[int(bank.rng.integers(len(KINDS)))])
            y[s:s + WIN, c] = x + n * np.sqrt(np.mean(x ** 2) / ((np.mean(n ** 2) + 1e-20) * 10 ** (snr / 10)))
    return y


def td_features(emg: np.ndarray, lab: np.ndarray, rep: np.ndarray, thr: np.ndarray):
    F, L, R = [], [], []
    for s in range(0, emg.shape[0] - FW + 1, FS_STEP):
        l = lab[s:s + FW]
        if l.min() != l.max():
            continue
        w = emg[s:s + FW]
        d = np.diff(w, axis=0)
        mav = np.abs(w).mean(0)
        wl = np.abs(d).sum(0)
        zc = ((w[:-1] * w[1:] < 0) & (np.abs(d) >= thr)).sum(0)
        ssc = ((d[:-1] * d[1:] < 0) & ((np.abs(d[:-1]) >= thr) | (np.abs(d[1:]) >= thr))).sum(0)
        F.append(np.concatenate([mav, wl, zc, ssc])); L.append(int(l[0])); R.append(int(np.bincount(rep[s:s + FW].astype(int)).argmax()))
    return np.asarray(F), np.asarray(L), np.asarray(R)


def classify(args):
    emg, lab, rep = args
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    trm = np.isin(rep, TRAIN_REPS)
    thr = 0.01 * emg[trm].std(axis=0)
    F, L, R = td_features(emg, lab, rep, thr)
    tr, te = np.isin(R, TRAIN_REPS), np.isin(R, TEST_REPS)
    out = {}
    for name, clf in [("TD_LDA", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                      ("TD_SVM", make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=5000, random_state=0)))]:
        clf.fit(F[tr], L[tr])
        out[name] = float((clf.predict(F[te]) == L[te]).mean())
    return out, int(te.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db2-dir", type=Path, required=True)
    ap.add_argument("--nsrd-dir", type=Path, required=True)
    ap.add_argument("--nstdb-dir", type=Path, required=True)
    ap.add_argument("--denoiser-runs", type=Path, required=True, help="runs/emg_mixed")
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--snrs", default="-10,0,10")
    ap.add_argument("--subjects", default="1-40")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--recon-out", type=Path, help="also write reconstruction metrics vs the unmodified recording")
    ap.add_argument("--skip-classify", action="store_true", help="reconstruction metrics only (no classifiers)")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    lo, hi = (int(v) for v in a.subjects.split("-"))
    widths, seeds = [int(w) for w in a.widths.split(",")], [int(s) for s in a.seeds.split(",")]
    states = ["clean"] + [f"snr{int(float(s))}" for s in a.snrs.split(",")]
    models = {}
    for fold in ("A", "B"):
        for w in widths:
            for s in seeds:
                d = a.denoiser_runs / f"emg_mixed{fold}_cb_base{w}_seed{s}"
                if (d / "best.pt").exists():
                    models[(fold, w, s)] = d
    rows, recon_rows = [], []
    out_f = a.out_dir / "emg_gesture_per_subject.csv"
    bank = NoiseBank(a.nsrd_dir, a.nstdb_dir, "test", np.random.default_rng(0))  # loaded once, reseeded below
    for subj in range(lo, hi + 1):
        emg, lab, rep = load_emg(a.db2_dir, subj, 1, list(range(12)))
        fold = "B" if subj <= 20 else "A"
        jobs, meta = [], []
        for st in states:
            if st == "clean":
                x_in = emg
            else:
                bank.rng = np.random.default_rng([subj, int(st[3:]) + 100])
                x_in = contaminate(emg, float(st[3:]), bank)
            if a.recon_out:
                recon_rows.append({"subject": subj, "input_state": st, "condition": "input", "width": None, "seed": None,
                                   "denoiser_fold": None, **recon_metrics(emg, x_in)})
            if not a.skip_classify:
                jobs.append((x_in, lab, rep)); meta.append((st, "input", None, None))
            for w in widths:
                for s in seeds:
                    if (fold, w, s) not in models:
                        continue
                    y = denoise(load_model(models[(fold, w, s)], dev), x_in, dev)
                    if a.recon_out:
                        recon_rows.append({"subject": subj, "input_state": st, "condition": f"base{w}_seed{s}", "width": w,
                                           "seed": s, "denoiser_fold": fold, **recon_metrics(emg, y)})
                    if not a.skip_classify:
                        jobs.append((y, lab, rep)); meta.append((st, f"base{w}_seed{s}", w, s))
        if a.recon_out:
            pd.DataFrame(recon_rows).to_csv(a.recon_out, index=False)
        if a.skip_classify:
            print(f"S{subj}: recon rows {len(recon_rows)}", flush=True)
            continue
        with Pool(a.workers) as pool:
            res = pool.map(classify, jobs, chunksize=1)
        for (st, cond, w, s), (accs, n) in zip(meta, res):
            for clf, acc in accs.items():
                rows.append({"subject": subj, "input_state": st, "condition": cond, "width": w, "seed": s,
                             "denoiser_fold": fold if w else None, "classifier": clf, "accuracy": acc, "n_test_windows": n})
        pd.DataFrame(rows).to_csv(out_f, index=False)
        cur = pd.DataFrame(rows); cur = cur[(cur.subject == subj) & (cur.classifier == "TD_LDA")]
        print(f"S{subj}: " + "; ".join(f"{st} raw {cur[(cur.input_state == st) & (cur.condition == 'input')].accuracy.mean():.3f} "
                                       f"den {cur[(cur.input_state == st) & (cur.condition != 'input')].accuracy.mean():.3f}" for st in states), flush=True)


if __name__ == "__main__":
    main()
