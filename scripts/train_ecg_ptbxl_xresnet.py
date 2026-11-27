#!/usr/bin/env python3
"""PTB-XL neural classifier : xresnet1d101, 3 classifier seeds.

Model and recipe follow the PTB-XL benchmark (Strodthoff et al. 2021, `fastai_model` defaults):
xresnet1d101 (bottleneck ResNet, layers [3, 4, 23, 3], expansion 4, kernel size 5, stem 32-32-64),
concat-pooling head (lin_ftrs [128], dropout 0.25/0.5), 100 Hz input, random 2.5 s crops for training,
BCE-with-logits, AdamW wd 1e-2, one-cycle lr max 1e-2, batch 128, 50 epochs, final-epoch model (no early
stopping), test predictions = max over 2.5 s windows at stride 1.25 s (aggregate_fn "max").
Data: 500 Hz records -> (optionally denoised lead by lead: 500 -> 360 Hz, overlap-add, back) -> 100 Hz
(polyphase), so raw and denoised share the same resampling path. Global scalar standardization fit on
the training folds of each condition. Folds 1-8 train, 9 validation (reported only), 10 test.
Matched inputs: train and test on the same condition. Conditions: raw, base{W} for each requested width;
classifier seed s is paired with denoiser seed s.
Outputs (out-dir): ptbxl_xresnet_test_probabilities.csv, ptbxl_xresnet_summary.csv, per-run history.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ecg_emg_denoise_benchmark.ecg_downstream import load_denoiser, resample  # noqa: E402

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
FS_IN, FS_CLF, T_CLF = 500, 100, 1000
CROP, VSTRIDE = 250, 125


# ---------------------------------------------------------------- model
def conv_bn(ni, nf, ks, stride=1, act=True, zero_bn=False):
    bn = nn.BatchNorm1d(nf)
    nn.init.constant_(bn.weight, 0.0 if zero_bn else 1.0)
    layers = [nn.Conv1d(ni, nf, ks, stride=stride, padding=ks // 2, bias=False), bn]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    def __init__(self, expansion, ni, nf, stride, ks):
        super().__init__()
        ni, nh, nf = ni * expansion, nf, nf * expansion
        self.convs = nn.Sequential(conv_bn(ni, nh, 1), conv_bn(nh, nh, ks, stride=stride),
                                   conv_bn(nh, nf, 1, act=False, zero_bn=True))
        idp = []
        if stride != 1:
            idp.append(nn.AvgPool1d(2, ceil_mode=True))
        if ni != nf:
            idp.append(conv_bn(ni, nf, 1, act=False))
        self.idpath = nn.Sequential(*idp)

    def forward(self, x):
        return F.relu(self.convs(x) + self.idpath(x))


class XResNet1d(nn.Module):
    def __init__(self, layers=(3, 4, 23, 3), expansion=4, c_in=12, n_out=5, ks=5):
        super().__init__()
        st = [c_in, 32, 32, 64]
        stem = [conv_bn(st[i], st[i + 1], ks, stride=2 if i == 0 else 1) for i in range(3)]
        szs = [64 // expansion, 64, 128, 256, 512]
        blocks = []
        for i, nb in enumerate(layers):
            blocks += [ResBlock(expansion, szs[i] if j == 0 else szs[i + 1], szs[i + 1],
                                stride=(1 if i == 0 else 2) if j == 0 else 1, ks=ks) for j in range(nb)]
        self.body = nn.Sequential(*stem, nn.MaxPool1d(ks, stride=2, padding=ks // 2), *blocks)
        nf = szs[-1] * expansion
        self.head = nn.Sequential(nn.BatchNorm1d(2 * nf), nn.Dropout(0.25), nn.Linear(2 * nf, 128), nn.ReLU(inplace=True),
                                  nn.BatchNorm1d(128), nn.Dropout(0.5), nn.Linear(128, n_out))

    def forward(self, x):
        h = self.body(x)
        h = torch.cat([F.adaptive_avg_pool1d(h, 1), F.adaptive_max_pool1d(h, 1)], 1).flatten(1)
        return self.head(h)


# ---------------------------------------------------------------- data
def _load(path: str) -> np.ndarray:
    sig, _ = wfdb.rdsamp(path)
    return sig.astype(np.float32)


def to_clf_rate(x500: np.ndarray) -> np.ndarray:
    out = np.empty((T_CLF, 12), dtype=np.float32)
    for j in range(12):
        y = resample(x500[:, j], FS_IN, FS_CLF)
        y = np.pad(y, (0, max(0, T_CLF - len(y))), mode="edge")[:T_CLF]
        out[:, j] = y
    return out


def build_condition(raws, run_dir, dev, workers):
    if run_dir is None:
        xs = raws
    else:
        from evaluate_ecg_ptbxl import denoise_records
        model = load_denoiser(run_dir, dev)
        xs = denoise_records(model, raws, dev)
        del model
    with Pool(workers) as pool:
        out = pool.map(to_clf_rate, xs, chunksize=64)
    return np.stack(out).astype(np.float32)  # (N, T, 12)


# ---------------------------------------------------------------- train / eval
def windows_logits(model, X, dev, bs=512):
    """Max over sliding 2.5 s windows of sigmoid outputs; X (N, 12, T)."""
    starts = list(range(0, X.shape[2] - CROP + 1, VSTRIDE))
    probs = np.zeros((X.shape[0], len(CLASSES)), dtype=np.float32) - 1
    model.eval()
    with torch.no_grad():
        for s in starts:
            for i in range(0, len(X), bs):
                xb = torch.from_numpy(X[i:i + bs, :, s:s + CROP]).to(dev)
                p = torch.sigmoid(model(xb)).cpu().numpy()
                probs[i:i + bs] = np.maximum(probs[i:i + bs], p)
    return probs


def macro_auroc(y, p):
    from sklearn.metrics import roc_auc_score
    aucs = [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])]
    return float(np.mean(aucs)), aucs


def train_one(Xtr, Ytr, Xva, Yva, Xte, Yte, seed, dev, epochs, out_dir):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = XResNet1d().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
    bs = 128
    steps = epochs * int(np.ceil(len(Xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=steps)
    Ytr_t = torch.from_numpy(Ytr.astype(np.float32))
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            off = rng.integers(0, Xtr.shape[2] - CROP + 1, size=len(idx))
            xb = np.stack([Xtr[k, :, o:o + CROP] for k, o in zip(idx, off)])
            xb = torch.from_numpy(xb).to(dev)
            loss = F.binary_cross_entropy_with_logits(model(xb), Ytr_t[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item() * len(idx)
        rec = {"epoch": ep + 1, "train_loss": tot / len(Xtr), "elapsed_s": time.time() - t0}
        if (ep + 1) % 10 == 0 or ep + 1 == epochs:
            rec["val_macro_auroc"] = macro_auroc(Yva, windows_logits(model, Xva, dev))[0]
        hist.append(rec)
        print(json.dumps(rec), flush=True)
    (out_dir / "history.jsonl").write_text("\n".join(json.dumps(h) for h in hist) + "\n")
    n_params = sum(p.numel() for p in model.parameters())
    return windows_logits(model, Xva, dev), windows_logits(model, Xte, dev), n_params, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl-dir", type=Path, required=True)
    ap.add_argument("--denoiser-runs", type=Path, required=True)
    ap.add_argument("--widths", default="6,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N train records only")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")

    db = pd.read_csv(a.ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(a.ptbxl_dir / "scp_statements.csv", index_col=0)
    diag = scp[scp["diagnostic"] == 1]["diagnostic_class"]
    db["superclasses"] = db["scp_codes"].apply(lambda s: sorted({diag[k] for k in ast.literal_eval(s) if k in diag.index}))
    db = db[db["superclasses"].map(len) > 0]
    if a.limit:
        db = pd.concat([db[db.strat_fold <= 8].iloc[:a.limit], db[db.strat_fold == 9].iloc[:a.limit // 4],
                        db[db.strat_fold == 10].iloc[:a.limit // 4]])
    Y = np.array([[c in s for c in CLASSES] for s in db["superclasses"]], dtype=np.float32)
    fold = db["strat_fold"].to_numpy()
    tr, va, te = fold <= 8, fold == 9, fold == 10
    print(f"records: train {tr.sum()}, val {va.sum()}, test {te.sum()}", flush=True)
    with Pool(a.workers) as pool:
        raws = pool.map(_load, [str(a.ptbxl_dir / f) for f in db["filename_hr"]], chunksize=64)

    seeds = [int(s) for s in a.seeds.split(",")]
    widths = [int(w) for w in a.widths.split(",")]
    jobs = [("raw", None, s, None) for s in seeds]
    for w in widths:
        jobs += [(f"base{w}_seed{s}", w, s, a.denoiser_runs / f"ecg_cont_cb_base{w}_seed{s}") for s in seeds]
    prob_f, summ_f = a.out_dir / "ptbxl_xresnet_test_probabilities.csv", a.out_dir / "ptbxl_xresnet_summary.csv"
    probs = [pd.read_csv(prob_f)] if prob_f.exists() else []
    summ = pd.read_csv(summ_f).to_dict("records") if summ_f.exists() else []
    done = {(r["condition"], int(r["clf_seed"])) for r in summ}
    cache = {}
    for cond, w, s, run_dir in jobs:
        if (cond, s) in done:
            continue
        key = "raw" if run_dir is None else cond
        if key not in cache:
            cache.clear()
            t0 = time.time()
            X = build_condition(raws, run_dir, dev, a.workers)
            mu, sd = float(X[tr].mean()), float(X[tr].std())
            cache[key] = ((X - mu) / sd).transpose(0, 2, 1).copy()
            print(f"{key}: inputs built in {time.time() - t0:.0f}s (mu {mu:.4f}, sd {sd:.4f})", flush=True)
        X = cache[key]
        rdir = a.out_dir / f"{cond}_clf{s}"
        rdir.mkdir(exist_ok=True)
        pva, pte, n_params, el = train_one(X[tr], Y[tr], X[va], Y[va], X[te], Y[te], s, dev, a.epochs, rdir)
        m_te, aucs = macro_auroc(Y[te], pte)
        summ.append({"condition": "raw" if w is None else cond, "width": w, "denoiser_seed": None if w is None else s,
                     "clf_seed": s, "macro_auroc": m_te, **{f"auroc_{k}": v for k, v in zip(CLASSES, aucs)},
                     "val_macro_auroc": macro_auroc(Y[va], pva)[0], "n_params": n_params, "train_s": el,
                     "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()), "epochs": a.epochs})
        dfp = pd.DataFrame(pte, columns=[f"p_{k}" for k in CLASSES])
        dfp.insert(0, "condition", summ[-1]["condition"]); dfp.insert(1, "width", w); dfp.insert(2, "clf_seed", s)
        dfp.insert(3, "ecg_id", db.index[te]); dfp.insert(4, "patient_id", db.loc[te, "patient_id"].to_numpy())
        for k, c in enumerate(CLASSES):
            dfp[f"y_{c}"] = Y[te][:, k].astype(int)
        probs.append(dfp)
        pd.concat(probs).to_csv(prob_f, index=False)
        pd.DataFrame(summ).to_csv(summ_f, index=False)
        print(f"{cond} clf{s}: test macro AUROC {m_te:.4f}, val {summ[-1]['val_macro_auroc']:.4f}, {el:.0f}s", flush=True)


if __name__ == "__main__":
    main()
