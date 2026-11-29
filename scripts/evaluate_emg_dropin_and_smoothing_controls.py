#!/usr/bin/env python3
"""Drop-in 1D-CNN, conventional digital filtering, and controlled low-pass smoothing evaluations on NinaPro DB2 sEMG (n=40):
1. End-to-end 1D-CNN drop-in evaluation (clean-trained CNN tested on raw, 15 denoisers, BP+Notch, LP150, LP100).
2. Conventional digital filter (20-450 Hz BP + 60 Hz notch) in matched and drop-in modes (TD-LDA, TD-SVM, 1D-CNN).
3. Controlled non-neural smoothing intervention (zero-phase LP 150 Hz and LP 100 Hz) on clean and +10 dB
   (matched & drop-in TD-LDA, TD-SVM, 1D-CNN + Hudgins Fisher J, S_B, S_W).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt, iirnotch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_emg_gesture import FS_STEP, FW, TEST_REPS, TRAIN_REPS, contaminate, denoise, load_model, td_features  # noqa: E402
from evaluate_emg_gesture_cnn import Net, windows  # noqa: E402
from prepare_emg_ninapro_db2 import NoiseBank, load_emg  # noqa: E402

FS = 1000.0


def apply_bp_notch(x: np.ndarray) -> np.ndarray:
    b_bp, a_bp = butter(4, [20.0 / (FS / 2), 450.0 / (FS / 2)], btype="band")
    b_n, a_n = iirnotch(60.0 / (FS / 2), 30.0)
    y = filtfilt(b_bp, a_bp, x, axis=0)
    y = filtfilt(b_n, a_n, y, axis=0)
    return y.astype(np.float32)


def apply_lowpass(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    b, a = butter(4, cutoff_hz / (FS / 2), btype="low")
    return filtfilt(b, a, x, axis=0).astype(np.float32)


def train_cnn_clean(emg_clean: np.ndarray, lab: np.ndarray, rep: np.ndarray, seed: int, dev, epochs: int = 20):
    X, y, R = windows(emg_clean, lab, rep)
    tr = np.isin(R, TRAIN_REPS)
    classes = np.unique(y[tr])
    y_tr = np.searchsorted(classes, y[tr])
    mu = X[tr].mean(axis=(0, 2), keepdims=True)
    sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-8
    Xtr = torch.from_numpy((X[tr] - mu) / sd).to(dev)
    ytr = torch.from_numpy(y_tr).to(dev)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(X.shape[1], len(classes)).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        net.train()
        for idx in np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // 256)):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    net.eval()
    return net, classes, mu, sd


@torch.no_grad()
def eval_cnn_dropin(net, classes, mu, sd, emg_eval: np.ndarray, lab: np.ndarray, rep: np.ndarray, dev) -> tuple[float, int]:
    X, y, R = windows(emg_eval, lab, rep)
    te = np.isin(R, TEST_REPS)
    y_te = np.searchsorted(classes, y[te])
    Xte = ((X[te] - mu) / sd).astype(np.float32)
    pred = torch.cat([net(torch.from_numpy(Xte[i:i + 2048]).to(dev)).argmax(1).cpu()
                      for i in range(0, len(Xte), 2048)])
    return float((pred.numpy() == y_te).mean()), int(te.sum())


def train_eval_cnn_matched(emg: np.ndarray, lab: np.ndarray, rep: np.ndarray, seed: int, dev, epochs: int = 20) -> tuple[float, int]:
    net, classes, mu, sd = train_cnn_clean(emg, lab, rep, seed, dev, epochs)
    return eval_cnn_dropin(net, classes, mu, sd, emg, lab, rep, dev)


def fit_linear_models(emg_tr: np.ndarray, lab: np.ndarray, rep: np.ndarray):
    tr_mask = np.isin(rep, TRAIN_REPS)
    thr = 0.01 * emg_tr[tr_mask].std(axis=0)
    F, y, R = td_features(emg_tr, lab, rep, thr)
    tr = np.isin(R, TRAIN_REPS)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(F[tr], y[tr])
    svm = make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=5000, random_state=0)).fit(F[tr], y[tr])
    return lda, svm, thr


def eval_linear_models(lda, svm, thr, emg_te: np.ndarray, lab: np.ndarray, rep: np.ndarray):
    F, y, R = td_features(emg_te, lab, rep, thr)
    te = np.isin(R, TEST_REPS)
    return float((lda.predict(F[te]) == y[te]).mean()), float((svm.predict(F[te]) == y[te]).mean()), int(te.sum())


def fisher_stats(emg: np.ndarray, lab: np.ndarray, rep: np.ndarray):
    tr_mask = np.isin(rep, TRAIN_REPS)
    thr = 0.01 * emg[tr_mask].std(axis=0)
    F, y, R = td_features(emg, lab, rep, thr)
    te = np.isin(R, TEST_REPS)
    Fte, yte = F[te], y[te]
    mu = Fte.mean(0)
    sd = Fte.std(0) + 1e-12
    Fn = (Fte - mu) / sd
    groups = {"ALL": slice(0, 48), "MAV": slice(0, 12), "WL": slice(12, 24), "ZC": slice(24, 36), "SSC": slice(36, 48)}
    classes = np.unique(yte)
    out = []
    for gname, sl in groups.items():
        Xraw = Fte[:, sl]
        Xnorm = Fn[:, sl]
        gmean_n = Xnorm.mean(0)
        gmean_r = Xraw.mean(0)
        sw_n, sb_n, sw_r, sb_r = 0.0, 0.0, 0.0, 0.0
        N = len(yte)
        for c in classes:
            m = yte == c
            nc = int(m.sum())
            if nc == 0:
                continue
            xc_n = Xnorm[m]
            mc_n = xc_n.mean(0)
            sw_n += float(((xc_n - mc_n) ** 2).sum()) / N
            sb_n += (nc / N) * float(((mc_n - gmean_n) ** 2).sum())
            xc_r = Xraw[m]
            mc_r = xc_r.mean(0)
            sw_r += float(((xc_r - mc_r) ** 2).sum()) / N
            sb_r += (nc / N) * float(((mc_r - gmean_r) ** 2).sum())
        out.append({
            "feature_group": gname,
            "tr_sw_norm": sw_n,
            "tr_sb_norm": sb_n,
            "fisher_J": sb_n / (sw_n + 1e-12),
            "raw_tr_sw": sw_r,
            "raw_tr_sb": sb_r,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db2-dir", type=Path, required=True)
    ap.add_argument("--nsrd-dir", type=Path, required=True)
    ap.add_argument("--nstdb-dir", type=Path, required=True)
    ap.add_argument("--denoiser-runs", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    widths = [2, 4, 6, 8, 16]
    seeds = [42, 43, 44]
    states = ["clean", "snr-10", "snr0", "snr10"]

    bank = NoiseBank(a.nsrd_dir, a.nstdb_dir, "test", np.random.default_rng(0))

    # Preload denoisers into CPU dict, move to GPU on demand (or keep all 30 tiny models on GPU: <5 MB total!)
    models = {}
    for fold in ("A", "B"):
        for w in widths:
            for s in seeds:
                d = a.denoiser_runs / f"emg_mixed{fold}_cb_base{w}_seed{s}"
                if (d / "best.pt").exists():
                    models[(fold, w, s)] = load_model(d, dev)
    print(f"Loaded {len(models)} mixed-noise sEMG denoisers onto {dev}", flush=True)

    f_drop_cnn = a.out_dir / "emg_dropin_cnn_per_subject.csv"
    f_cls = a.out_dir / "emg_classical_smoothing_per_subject.csv"
    f_fish = a.out_dir / "emg_smoothing_fisher_per_subject.csv"

    rows_drop_cnn = pd.read_csv(f_drop_cnn).to_dict("records") if f_drop_cnn.exists() else []
    rows_cls = pd.read_csv(f_cls).to_dict("records") if f_cls.exists() else []
    rows_fish = pd.read_csv(f_fish).to_dict("records") if f_fish.exists() else []
    done = {r["subject"] for r in rows_drop_cnn}

    for subj in range(1, 41):
        if subj in done:
            continue
        emg, lab, rep = load_emg(a.db2_dir, subj, 1, list(range(12)))
        fold = "B" if subj <= 20 else "A"

        # 1. Train clean reference classifiers ONCE per subject (3 CNN seeds + 1 LDA + 1 SVM)
        clean_cnns = [train_cnn_clean(emg, lab, rep, s, dev, epochs=20) for s in seeds]
        lda_clean, svm_clean, thr_clean = fit_linear_models(emg, lab, rep)

        for st in states:
            if st == "clean":
                x_in = emg
            else:
                bank.rng = np.random.default_rng([subj, int(st[3:]) + 100])
                x_in = contaminate(emg, float(st[3:]), bank)

            # A. Drop-in 1D-CNN on raw input (averaged across 3 clean CNN seeds)
            accs_in = [eval_cnn_dropin(*c, x_in, lab, rep, dev)[0] for c in clean_cnns]
            n_te = eval_cnn_dropin(*clean_cnns[0], x_in, lab, rep, dev)[1]
            rows_drop_cnn.append({
                "subject": subj, "input_state": st, "condition": "input",
                "width": None, "seed": None, "denoiser_fold": None,
                "classifier": "CNN1D_dropin", "accuracy": float(np.mean(accs_in)), "n_test_windows": n_te,
            })

            # B. Drop-in 1D-CNN across all 15 neural denoisers (matched classifier seed s to denoiser seed s)
            for w in widths:
                for si, s in enumerate(seeds):
                    m = models.get((fold, w, s))
                    if m is None:
                        continue
                    y = denoise(m, x_in, dev)
                    acc, n_w = eval_cnn_dropin(*clean_cnns[si], y, lab, rep, dev)
                    rows_drop_cnn.append({
                        "subject": subj, "input_state": st, "condition": f"base{w}_seed{s}",
                        "width": w, "seed": s, "denoiser_fold": fold,
                        "classifier": "CNN1D_dropin", "accuracy": acc, "n_test_windows": n_w,
                    })

            # C. Conventional filter (BP 20-450 + 60 Hz notch) on ALL 4 states;
            #    Controlled smoothing (LP 150 Hz, LP 100 Hz) on clean & snr10
            filters = [("BP20_450_Notch60", apply_bp_notch(x_in))]
            if st in ("clean", "snr10"):
                filters.append(("LP_150Hz", apply_lowpass(x_in, 150.0)))
                filters.append(("LP_100Hz", apply_lowpass(x_in, 100.0)))

            for fname, xf in filters:
                # Matched linear
                lda_m, svm_m, thr_m = fit_linear_models(xf, lab, rep)
                acc_lda_m, acc_svm_m, n_l = eval_linear_models(lda_m, svm_m, thr_m, xf, lab, rep)
                # Drop-in linear
                acc_lda_d, acc_svm_d, _ = eval_linear_models(lda_clean, svm_clean, thr_clean, xf, lab, rep)
                # Matched CNN (3-seed mean)
                acc_cnn_m = float(np.mean([train_eval_cnn_matched(xf, lab, rep, s, dev, epochs=20)[0] for s in seeds]))
                # Drop-in CNN (3-seed mean)
                acc_cnn_d = float(np.mean([eval_cnn_dropin(*c, xf, lab, rep, dev)[0] for c in clean_cnns]))

                for mode, clf, val in [
                    ("matched", "TD_LDA", acc_lda_m),
                    ("matched", "TD_SVM", acc_svm_m),
                    ("matched", "CNN1D", acc_cnn_m),
                    ("dropin", "TD_LDA", acc_lda_d),
                    ("dropin", "TD_SVM", acc_svm_d),
                    ("dropin", "CNN1D", acc_cnn_d),
                ]:
                    rows_cls.append({
                        "subject": subj, "input_state": st, "filter": fname,
                        "mode": mode, "classifier": clf, "accuracy": val, "n_test_windows": n_l,
                    })

                if st in ("clean", "snr10"):
                    for fr in fisher_stats(xf, lab, rep):
                        rows_fish.append({"subject": subj, "input_state": st, "condition": fname, **fr})

        pd.DataFrame(rows_drop_cnn).to_csv(f_drop_cnn, index=False)
        pd.DataFrame(rows_cls).to_csv(f_cls, index=False)
        pd.DataFrame(rows_fish).to_csv(f_fish, index=False)
        print(f"[DB2 controls] subject {subj}/40 done", flush=True)

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
