#!/usr/bin/env python3
"""EMG downstream, neural decoder : per-subject 1D CNN on DB2 gestures.

Same data, states, denoisers, overlap-add and repetition split as evaluate_emg_gesture.py (functions imported).
Decoder: windows of 200 ms x 12 channels (step 100 ms; single-label windows only), per-channel standardisation
with training statistics; Conv1d(12,32,7)-BN-ReLU-MaxPool2 -> Conv1d(32,64,5)-BN-ReLU-MaxPool2 -> Conv1d(64,64,3)-
BN-ReLU -> global average pool -> Linear; Adam 1e-3, batch 256, 20 epochs, last epoch used (no validation split, so
no test-set selection). Matched inputs. Classifier seeds 42-44: the raw condition is trained with each seed and
averaged; each denoised condition is trained with the seed of its denoiser (paired, as in the PTB-XL xresnet design).
Outputs: emg_gesture_cnn_per_subject.csv (same schema as emg_gesture_per_subject.csv, classifier 'CNN1D'; raw =
mean of the 3 classifier seeds) and emg_gesture_cnn_raw_seeds.csv (raw per classifier seed).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_emg_gesture import FS_STEP, FW, TEST_REPS, TRAIN_REPS, contaminate, denoise, load_model  # noqa: E402
from prepare_emg_ninapro_db2 import NoiseBank, load_emg  # noqa: E402


def windows(emg: np.ndarray, lab: np.ndarray, rep: np.ndarray):
    starts = np.arange(0, emg.shape[0] - FW + 1, FS_STEP)
    L = np.stack([lab[s:s + FW] for s in starts])
    keep = L.min(1) == L.max(1)
    starts = starts[keep]
    X = np.stack([emg[s:s + FW].T for s in starts]).astype(np.float32)  # (N, C, FW)
    R = np.array([np.bincount(rep[s:s + FW].astype(int)).argmax() for s in starts])
    return X, L[keep, 0].astype(int), R


class Net(nn.Module):
    def __init__(self, c: int, k: int):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                               nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                               nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.h = nn.Linear(64, k)

    def forward(self, x):
        return self.h(self.f(x)[:, :, 0])


def train_eval(emg, lab, rep, seed: int, dev, epochs: int) -> tuple[float, int]:
    X, y, R = windows(emg, lab, rep)
    tr, te = np.isin(R, TRAIN_REPS), np.isin(R, TEST_REPS)
    classes = np.unique(y[tr]); y = np.searchsorted(classes, y)
    mu, sd = X[tr].mean(axis=(0, 2), keepdims=True), X[tr].std(axis=(0, 2), keepdims=True) + 1e-8
    X = (X - mu) / sd
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(X.shape[1], len(classes)).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xtr, ytr = torch.from_numpy(X[tr]).to(dev), torch.from_numpy(y[tr]).to(dev)
    for _ in range(epochs):
        net.train()
        for idx in np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // 256)):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(torch.from_numpy(X[te][i:i + 2048]).to(dev)).argmax(1).cpu() for i in range(0, int(te.sum()), 2048)])
    return float((pred.numpy() == y[te]).mean()), int(te.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db2-dir", type=Path, required=True)
    ap.add_argument("--nsrd-dir", type=Path, required=True)
    ap.add_argument("--nstdb-dir", type=Path, required=True)
    ap.add_argument("--denoiser-runs", type=Path, required=True)
    ap.add_argument("--widths", default="6,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--states", default="clean,snr-10,snr0")
    ap.add_argument("--subjects", default="1-40")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    lo, hi = (int(v) for v in a.subjects.split("-"))
    widths, seeds = [int(w) for w in a.widths.split(",")], [int(s) for s in a.seeds.split(",")]
    states = a.states.split(",")
    bank = NoiseBank(a.nsrd_dir, a.nstdb_dir, "test", np.random.default_rng(0))
    out_f, raw_f = a.out_dir / "emg_gesture_cnn_per_subject.csv", a.out_dir / "emg_gesture_cnn_raw_seeds.csv"
    rows = pd.read_csv(out_f).to_dict("records") if out_f.exists() else []
    raw_rows = pd.read_csv(raw_f).to_dict("records") if raw_f.exists() else []
    done = {r["subject"] for r in rows}
    for subj in range(lo, hi + 1):
        if subj in done:
            continue
        emg, lab, rep = load_emg(a.db2_dir, subj, 1, list(range(12)))
        fold = "B" if subj <= 20 else "A"
        for st in states:
            if st == "clean":
                x_in = emg
            else:  # identical contamination to evaluate_emg_gesture.py (same RNG seeding)
                bank.rng = np.random.default_rng([subj, int(st[3:]) + 100])
                x_in = contaminate(emg, float(st[3:]), bank)
            accs = []
            for s in seeds:
                acc, n = train_eval(x_in, lab, rep, s, dev, a.epochs)
                accs.append(acc)
                raw_rows.append({"subject": subj, "input_state": st, "classifier_seed": s, "accuracy": acc, "n_test_windows": n})
            rows.append({"subject": subj, "input_state": st, "condition": "input", "width": None, "seed": None,
                         "denoiser_fold": None, "classifier": "CNN1D", "accuracy": float(np.mean(accs)), "n_test_windows": n})
            for w in widths:
                for s in seeds:
                    d = a.denoiser_runs / f"emg_mixed{fold}_cb_base{w}_seed{s}"
                    if not (d / "best.pt").exists():
                        continue
                    y = denoise(load_model(d, dev), x_in, dev)
                    acc, n = train_eval(y, lab, rep, s, dev, a.epochs)
                    rows.append({"subject": subj, "input_state": st, "condition": f"base{w}_seed{s}", "width": w, "seed": s,
                                 "denoiser_fold": fold, "classifier": "CNN1D", "accuracy": acc, "n_test_windows": n})
        pd.DataFrame(rows).to_csv(out_f, index=False)
        pd.DataFrame(raw_rows).to_csv(raw_f, index=False)
        cur = pd.DataFrame(rows); cur = cur[cur.subject == subj]
        print(f"S{subj}: " + "; ".join(f"{st} raw {cur[(cur.input_state == st) & (cur.condition == 'input')].accuracy.mean():.3f} "
                                       f"den {cur[(cur.input_state == st) & (cur.condition != 'input')].accuracy.mean():.3f}"
                                       for st in states), flush=True)


if __name__ == "__main__":
    main()
