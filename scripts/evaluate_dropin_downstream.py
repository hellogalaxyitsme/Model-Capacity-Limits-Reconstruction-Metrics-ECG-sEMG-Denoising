#!/usr/bin/env python3
"""Drop-in (raw-trained, denoised-tested) downstream evaluation for clinical ECG and sEMG.

Evaluates whether plugging a trained denoiser in front of an unmodified, fixed raw-trained
classifier helps or hurts accuracy relative to raw/raw (contrasting with matched denoised/denoised
adaptation). Supports MIT-BIH DS1/DS2 beat classification, CinC 2017, PTB-XL deterministic LR,
NinaPro DB2 TD-LDA/TD-SVM, and GRABMyo TD-LDA.
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ecg_emg_denoise_benchmark.ecg_downstream import checkpoint_dirs, denoise_360, load_denoiser  # noqa: E402
from evaluate_ecg_mitbih_downstream import DS1, DS2, beat_features, load_records  # noqa: E402
from evaluate_emg_gesture import TRAIN_REPS, TEST_REPS, contaminate, denoise, load_model, td_features  # noqa: E402
from prepare_emg_ninapro_db2 import NoiseBank, load_emg  # noqa: E402


def run_mitbih_dropin(mit_dir: Path, runs_dir: Path, widths: list[int], seeds: list[int],
                      out_dir: Path, dev) -> None:
    data = load_records(mit_dir)
    X_tr, y_tr = [], []
    for r in DS1:
        f, y, _ = beat_features(data[r]["x"], data[r]["samples"], data[r]["labels"])
        X_tr.append(f); y_tr.append(y)
    X_tr = np.vstack(X_tr); y_tr = np.concatenate(y_tr)
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    clf.fit(X_tr, y_tr)

    rows = []
    # Raw baseline
    for r in DS2:
        f, y, _ = beat_features(data[r]["x"], data[r]["samples"], data[r]["labels"])
        acc = float((clf.predict(f) == y).mean())
        rows.append({"dataset": "MIT-BIH_DS2", "record": r, "condition": "raw", "width": 0, "seed": 0, "accuracy": acc})

    # Drop-in denoised test
    for item in checkpoint_dirs(runs_dir, widths, seeds):
        w, s, cdir = item["width"], item["seed"], item["run_dir"]
        m = load_denoiser(cdir, dev)
        for r in DS2:
            xh = denoise_360(m, data[r]["x"], dev)
            f, y, _ = beat_features(xh, data[r]["samples"], data[r]["labels"])
            acc = float((clf.predict(f) == y).mean())
            rows.append({"dataset": "MIT-BIH_DS2", "record": r, "condition": f"base{w}_seed{s}",
                         "width": w, "seed": s, "accuracy": acc})
        print(f"[dropin MIT-BIH] base{w} seed{s} done", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "dropin_mitbih_per_record.csv", index=False)


def run_db2_dropin(db2_dir: Path, nsrd_dir: Path, nstdb_dir: Path, runs_dir: Path,
                   widths: list[int], seeds: list[int], snrs: list[float], out_dir: Path, dev) -> None:
    models = {}
    for fold in ("A", "B"):
        for w in widths:
            for s in seeds:
                d = runs_dir / f"emg_mixed{fold}_cb_base{w}_seed{s}"
                if (d / "best.pt").exists():
                    models[(fold, w, s)] = load_model(d, dev)

    bank = NoiseBank(nsrd_dir, nstdb_dir, "test", np.random.default_rng(0))
    states = ["clean"] + [f"snr{int(v)}" for v in snrs]
    rows = []
    for subj in range(1, 41):
        emg, lab, rep = load_emg(db2_dir, subj, 1, list(range(12)))
        fold = "B" if subj <= 20 else "A"
        # Fit classifiers ONCE on unmodified clean training reps (realistic drop-in fixed decoder)
        trm = np.isin(rep, TRAIN_REPS)
        thr_clean = 0.01 * emg[trm].std(axis=0)
        Fc, Lc, Rc = td_features(emg, lab, rep, thr_clean)
        tr_mask = np.isin(Rc, TRAIN_REPS)
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Fc[tr_mask], Lc[tr_mask])
        svm = make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=5000, random_state=0)).fit(Fc[tr_mask], Lc[tr_mask])

        for st in states:
            if st == "clean":
                inp = emg
            else:
                sv = float(st.replace("snr", ""))
                bank.rng = np.random.default_rng([subj, int(sv) + 100])
                inp = contaminate(emg, sv, bank)
            # Raw-input evaluated by clean-trained fixed decoder
            Fi, Li, Ri = td_features(inp, lab, rep, thr_clean)
            te_mask = np.isin(Ri, TEST_REPS)
            for cname, clf in (("TD_LDA", lda), ("TD_SVM", svm)):
                rows.append({"subject": subj, "input_state": st, "condition": "input", "width": 0, "seed": 0,
                             "classifier": cname, "accuracy": float((clf.predict(Fi[te_mask]) == Li[te_mask]).mean())})
            for w in widths:
                for s in seeds:
                    m = models.get((fold, w, s))
                    if m is None:
                        continue
                    est = denoise(m, inp, dev)
                    Fd, Ld, Rd = td_features(est, lab, rep, thr_clean)
                    te_d = np.isin(Rd, TEST_REPS)
                    for cname, clf in (("TD_LDA", lda), ("TD_SVM", svm)):
                        rows.append({"subject": subj, "input_state": st, "condition": f"base{w}_seed{s}",
                                     "width": w, "seed": s, "classifier": cname,
                                     "accuracy": float((clf.predict(Fd[te_d]) == Ld[te_d]).mean())})
        print(f"[dropin DB2] subject {subj}/40 done", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "dropin_db2_per_subject.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["mitbih", "db2"], required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--nsrd-dir", type=Path, default=None)
    ap.add_argument("--nstdb-dir", type=Path, default=None)
    ap.add_argument("--denoiser-runs", type=Path, required=True)
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--snrs", default="-10,0,10")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if (a.device == "cuda" and torch.cuda.is_available()) else "cpu")
    widths = [int(w) for w in a.widths.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.task == "mitbih":
        run_mitbih_dropin(a.data_dir, a.denoiser_runs, widths, seeds, a.out_dir, dev)
    elif a.task == "db2":
        snrs = [float(v) for v in a.snrs.split(",")]
        run_db2_dropin(a.data_dir, a.nsrd_dir, a.nstdb_dir, a.denoiser_runs, widths, seeds, snrs, a.out_dir, dev)


if __name__ == "__main__":
    main()
