#!/usr/bin/env python3
"""Train and/or evaluate DeScoD-ECG (published recipe) on a QTDB+NSTDB pack .

Model code: third_party/descod_ecg (unchanged DDPM + ConditionalModel). Recipe from the original
config/base.yaml and utils.train: feats 80, 400 epochs, batch 96 (drop_last), Adam lr 1e-3,
StepLR(step 150, gamma 0.1), grad-norm clip 1.0 on the denoiser, validation loss every epoch, best model
by validation loss; L1 loss on the diffusion noise; 50 steps, quad schedule 1e-4..0.5. Signals in mV
(packs are de-normalized with sigma_y), as in the original. Train/val/test = the pack's splits.
Evaluation: average of N sampled reconstructions (N-shot; default 1 and 10), seeded.
Outputs in --out-dir (same formats as the controlled runs):
  summary.json (test = 10-shot metrics, test_by_shots, history, params), history.jsonl, model.pth, final.pth,
  per_segment_metrics.csv.gz (10-shot), per_segment_metrics_shots1.csv.gz,
  deepfilter_metrics_summary.csv (10-shot), deepfilter_metrics_summary_shots1.csv
--pretrained PATH evaluates given weights (e.g. the released noise_type_1/model.pth) without training.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "descod_ecg"))
from ecg_emg_denoise_benchmark.data import load_synthetic_split  # noqa: E402
from scripts.evaluate_ecg_deepfilter_metrics import BINS, DF_KEYS, JNE_KEYS, deepfilter_metrics, jne_metrics  # noqa: E402
from main_model import DDPM  # noqa: E402
from denoising_model_small import ConditionalModel  # noqa: E402

CONFIG = {"train": {"feats": 80, "epochs": 400, "batch_size": 96, "lr": 1.0e-3},
          "diffusion": {"beta_start": 0.0001, "beta_end": 0.5, "num_steps": 50, "schedule": "quad"}}


def mv_tensors(pack: dict):
    s = pack["sigma_y"][:, None]
    clean = torch.from_numpy((pack["X"] * s).astype(np.float32))[:, None, :]
    noisy = torch.from_numpy((pack["Y"] * s).astype(np.float32))[:, None, :]
    return clean, noisy


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def write_eval(out: Path, tag: str, data: Path, P_mv: np.ndarray, test: dict) -> dict:
    sig = test["sigma_y"]; X = test["X"]; lam = test["lambda"]; snr_in = test["snr_db"].astype(np.float64)
    jm = jne_metrics(X, (P_mv / sig[:, None]).astype(np.float32), 360.0)
    clean = X.astype(np.float64) * sig[:, None]; noisy = test["Y"].astype(np.float64) * sig[:, None]
    gm = float(clean.mean())
    dm, dn = deepfilter_metrics(clean, P_mv.astype(np.float64), gm), deepfilter_metrics(clean, noisy, gm)
    with open(data / "test_sources.csv") as fh:
        src = list(csv.DictReader(fh))
    suffix = "" if tag == "10" else f"_shots{tag}"
    with gzip.open(out / f"per_segment_metrics{suffix}.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["segment_index", "record", "noise_start_abs", "amplitude_ratio", "input_snr_db"]
                   + JNE_KEYS + ["SNR_IMP_dB"] + DF_KEYS)
        for i in range(len(X)):
            w.writerow([i, src[i]["record"], src[i]["noise_start_abs"], f"{lam[i]:.2f}", f"{snr_in[i]:.7g}"]
                       + [f"{jm[k][i]:.7g}" for k in JNE_KEYS] + [f"{jm['SDR'][i] - snr_in[i]:.7g}"]
                       + [f"{dm[k][i]:.7g}" for k in DF_KEYS])
    rows = []
    groups = [("all", np.ones(len(X), bool))] + [(f"{lo}<r<{hi}", (lam > lo + 1e-6) & (lam < hi - 1e-6)) for lo, hi in BINS]
    for gname, mask in groups:
        for who, m in (("model", dm), ("noisy_input", dn)):
            row = {"group": gname, "input": who, "n": int(mask.sum())}
            for k in DF_KEYS:
                row[f"{k}_mean"], row[f"{k}_sd"] = float(m[k][mask].mean()), float(m[k][mask].std())
            rows.append(row)
    with open(out / f"deepfilter_metrics_summary{suffix}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    res = {k: float(np.mean(jm[k])) for k in JNE_KEYS}
    res.update({k: float(np.mean(dm[k])) for k in DF_KEYS})
    res["SNR_IMP_dB"] = float(np.mean(jm["SDR"] - snr_in))
    res["n_samples"] = int(len(X))
    return res


@torch.no_grad()
def sample(model: DDPM, noisy: torch.Tensor, shots: int, device, seed: int, batch: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    out = []
    for i in range(0, len(noisy), batch):
        xb = noisy[i:i + batch].to(device)
        acc = 0
        for _ in range(shots):
            acc = acc + model.denoising(xb)
        out.append((acc / shots)[:, 0, :].cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=CONFIG["train"]["epochs"])
    ap.add_argument("--shots", default="1,10")
    ap.add_argument("--pretrained", type=Path, default=None)
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if (a.out_dir / "summary.json").exists():
        raise SystemExit(f"summary.json exists in {a.out_dir}; refusing to overwrite")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    set_seed(a.seed)
    model = DDPM(ConditionalModel(CONFIG["train"]["feats"]).to(dev), CONFIG, dev).to(dev)
    n_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    test = load_synthetic_split(a.data, "test")
    history, best_epoch, t_train = [], None, 0.0
    if a.pretrained is None:
        tr_c, tr_n = mv_tensors(load_synthetic_split(a.data, "train"))
        va_c, va_n = mv_tensors(load_synthetic_split(a.data, "val"))
        bs = CONFIG["train"]["batch_size"]
        g = torch.Generator(); g.manual_seed(a.seed)
        tl = DataLoader(TensorDataset(tr_c, tr_n), batch_size=bs, shuffle=True, drop_last=True, generator=g)
        vl = DataLoader(TensorDataset(va_c, va_n), batch_size=bs, drop_last=True)
        opt = torch.optim.Adam(model.parameters(), lr=CONFIG["train"]["lr"])
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=150, gamma=0.1)
        best = 1e10
        t0 = time.time()
        for ep in range(a.epochs):
            model.train(); tot = 0.0; nb = 0
            for c, n in tl:
                c, n = c.to(dev), n.to(dev)
                opt.zero_grad(); loss = model(c, n); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0); opt.step()
                tot += loss.item(); nb += 1
            sched.step()
            model.eval(); vt = 0.0; vb = 0
            with torch.no_grad():
                for c, n in vl:
                    vt += model(c.to(dev), n.to(dev)).item(); vb += 1
            row = {"epoch": ep + 1, "train": {"loss": tot / nb}, "val": {"loss": vt / vb},
                   "lr": opt.param_groups[0]["lr"], "elapsed_s": time.time() - t0}
            if vt / vb < best:
                best, best_epoch = vt / vb, ep + 1
                torch.save(model.state_dict(), a.out_dir / "model.pth")
            row["best_epoch"] = best_epoch
            history.append(row)
            with open(a.out_dir / "history.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"epoch {ep + 1} train {tot / nb:.3f} val {vt / vb:.3f} best {best_epoch} ({time.time() - t0:.0f}s)", flush=True)
        t_train = time.time() - t0
        torch.save(model.state_dict(), a.out_dir / "final.pth")
        model.load_state_dict(torch.load(a.out_dir / "model.pth", map_location=dev))
    else:
        model.load_state_dict(torch.load(a.pretrained, map_location=dev))
    model.eval()
    _, te_n = mv_tensors(test)
    by_shots = {}
    t_eval = {}
    for s in [int(x) for x in a.shots.split(",")]:
        t1 = time.time()
        P = sample(model, te_n, s, dev, a.seed, a.eval_batch)
        t_eval[str(s)] = time.time() - t1
        by_shots[str(s)] = write_eval(a.out_dir, str(s), a.data, P, test)
        print(f"{s}-shot: CC {by_shots[str(s)]['CC']:.4f} SSD {by_shots[str(s)]['SSD']:.3f} "
              f"MAD {by_shots[str(s)]['MAD']:.3f} PRD {by_shots[str(s)]['PRD']:.2f} COS {by_shots[str(s)]['COS_SIM']:.3f}", flush=True)
    summary = {"model": "DeScoD-ECG (published recipe)", "data": str(a.data), "seed": a.seed,
               "pretrained": str(a.pretrained) if a.pretrained else None, "trainable_parameters": n_params,
               "best_epoch": best_epoch, "epochs": a.epochs if a.pretrained is None else None,
               "train_seconds": t_train, "eval_seconds_by_shots": t_eval,
               "test": by_shots.get("10", next(iter(by_shots.values()))), "test_by_shots": by_shots, "history": history}
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
