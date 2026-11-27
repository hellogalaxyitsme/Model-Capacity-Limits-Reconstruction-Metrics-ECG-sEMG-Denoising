#!/usr/bin/env python3
"""same-condition : synthetic contamination of real records and metric-utility rows.

Records: the 14 QTDB test records (channel 0, 250 Hz) and the 22 MIT-BIH DS2 records (MLII, 360 Hz).
Contamination (benchmark definition, applied block-wise to whole records at 360 Hz): consecutive
512-sample blocks; for each block the next 512 samples of the TEST noise half of one NSTDB noise type
(noise version 1: channel 2, second half; never used in training) are scaled so that noise peak-to-peak
= r x clean-block peak-to-peak, r = randint(20, 200) / 100. Noise types bw, em, ma separately;
3 contamination seeds (numpy default_rng(seed); the seed also sets a random start in the noise half).
Conditions: contaminated input (no denoiser) and each continuous mixed-noise checkpoint applied to it (overlap-add, as in
the other downstream scripts). Rows are paired by record x noise x contamination seed x width x seed.
Reconstruction metrics (vs the clean record, 360 Hz, non-overlapping 512-sample windows with the window
mean removed, averaged over windows; engine metric definitions): CC, T_RRMSE, S_RRMSE, SDR, SNR_IMP_dB.
Endpoints: QTDB composite delineation MAE (same evaluator as B4; signals returned to 250 Hz) and MIT-BIH
R-peak F1 (same Pan-Tompkins evaluator as downstream).
Output: b6_rows.csv (one row per record x noise x cseed x condition).
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from ecg_emg_denoise_benchmark.ecg_downstream import checkpoint_dirs, denoise_360, load_denoiser, resample  # noqa: E402
from ecg_emg_denoise_benchmark.eval.metrics import compute_denoising_metrics, sdr_db_np  # noqa: E402
import evaluate_ecg_qtdb_delineation as qd  # noqa: E402
import evaluate_ecg_mitbih_downstream as mb  # noqa: E402

W = 512
NOISES = ["bw", "em", "ma"]
METRICS = ["CC", "T_RRMSE", "S_RRMSE", "SDR", "SNR_IMP_dB"]


def contaminate(x: np.ndarray, noise: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y = x.copy()
    ptr = int(rng.integers(0, len(noise) - W))
    for s in range(0, len(x), W):
        blk = x[s:s + W]
        seg = noise[ptr:ptr + len(blk)]
        ptr = ptr + W if ptr + 2 * W <= len(noise) else 0
        r = rng.integers(20, 200) / 100
        pp_n = seg.max() - seg.min()
        if pp_n > 0:
            y[s:s + len(blk)] = blk + r * (blk.max() - blk.min()) / pp_n * seg
    return y


def recon_metrics(clean: np.ndarray, noisy: np.ndarray, den: np.ndarray) -> dict:
    n = (len(clean) // W) * W
    C, N, D = (v[:n].reshape(-1, W) for v in (clean, noisy, den))
    C, N, D = (v - v.mean(axis=1, keepdims=True) for v in (C, N, D))
    m = compute_denoising_metrics(C, D, fs=360)
    out = {k: m[k] for k in ("CC", "T_RRMSE", "S_RRMSE", "SDR")}
    out["SNR_IMP_dB"] = float(np.mean(sdr_db_np(C, D) - sdr_db_np(C, N)))
    return out


def qtdb_endpoint(args):
    rec, y360, n250, ref = args
    y = resample(y360, 360, 250)
    y = np.pad(y, (0, max(0, n250 - len(y))), mode="edge")[:n250]
    return qd.evaluate(y, 250, ref)["composite_mae_ms"]


def mit_endpoint(args):
    rec, y, samples, labels = args
    import neurokit2 as nk
    clean = nk.ecg_clean(y, sampling_rate=360, method="pantompkins1985")
    _, info = nk.ecg_peaks(clean, sampling_rate=360, method="pantompkins1985")
    det = np.asarray(info["ECG_R_Peaks"], dtype=np.int64)
    tp = mb.match(samples, det)
    return 2 * tp / (len(samples) + len(det)) if (len(samples) + len(det)) else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qtdb-dir", type=Path, required=True)
    ap.add_argument("--mitdb-dir", type=Path, required=True)
    ap.add_argument("--nstdb-dir", type=Path, required=True)
    ap.add_argument("--denoiser-runs", type=Path, required=True)
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--cseeds", default="1,2,3")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-records", type=int, default=None, help="debug")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    noise = {}
    for n in NOISES:
        sig, _ = wfdb.rdsamp(str(a.nstdb_dir / n))
        half = int(sig.shape[0] / 2)
        noise[n] = sig[half:-1, 1].astype(np.float64)
    recs = []  # (dataset, record, clean360, extra)
    qrecs = qd.TEST_RECORDS[:a.limit_records] if a.limit_records else qd.TEST_RECORDS
    for r in qrecs:
        sig, f = wfdb.rdsamp(str(a.qtdb_dir / r))
        x = sig[:, 0].astype(np.float64)
        recs.append(("QTDB", r, resample(x, 250, 360), {"n250": len(x), "ref": qd.reference(wfdb.rdann(str(a.qtdb_dir / r), "q1c"))}))
    mrecs = mb.DS2[:a.limit_records] if a.limit_records else mb.DS2
    for r in mrecs:
        sig, f = wfdb.rdsamp(str(a.mitdb_dir / str(r)))
        ch = f["sig_name"].index("MLII")
        ann = wfdb.rdann(str(a.mitdb_dir / str(r)), "atr")
        keep = [i for i, s in enumerate(ann.symbol) if s in mb.AAMI]
        recs.append(("MITBIH", str(r), sig[:, ch].astype(np.float64), {"samples": np.asarray(ann.sample)[keep]}))
    cseeds = [int(s) for s in a.cseeds.split(",")]
    inputs = []  # (dataset, record, noise, cseed, clean, noisy, extra)
    for ds, r, x, extra in recs:
        for n in NOISES:
            for cs in cseeds:
                rng = np.random.default_rng([cs, NOISES.index(n), sum(map(ord, r))])
                inputs.append((ds, r, n, cs, x, contaminate(x, noise[n], rng), extra))
    print(f"inputs: {len(inputs)}", flush=True)
    conds = [{"condition": "noisy", "width": None, "seed": None, "run_dir": None}]
    conds += checkpoint_dirs(a.denoiser_runs, [int(w) for w in a.widths.split(",")], [int(s) for s in a.seeds.split(",")])
    rows = []
    for c in conds:
        model = load_denoiser(c["run_dir"], dev) if c["run_dir"] else None
        outs = [inp[5] if model is None else denoise_360(model, inp[5], dev) for inp in inputs]
        q_args = [(inp[1], y, inp[6]["n250"], inp[6]["ref"]) for inp, y in zip(inputs, outs) if inp[0] == "QTDB"]
        m_args = [(inp[1], y, inp[6]["samples"], None) for inp, y in zip(inputs, outs) if inp[0] == "MITBIH"]
        with Pool(a.workers) as pool:
            q_res = iter(pool.map(qtdb_endpoint, q_args, chunksize=1))
            m_res = iter(pool.map(mit_endpoint, m_args, chunksize=1))
        for inp, y in zip(inputs, outs):
            ds, r, n, cs, x, noisy, _ = inp
            ep = next(q_res) if ds == "QTDB" else next(m_res)
            rows.append({"dataset": ds, "record": r, "noise": n, "cseed": cs, "condition": c["condition"],
                         "width": c["width"], "seed": c["seed"],
                         "endpoint": "composite_mae_ms" if ds == "QTDB" else "rpeak_f1", "endpoint_value": ep,
                         **recon_metrics(x, noisy, y)})
        df = pd.DataFrame(rows)
        df.to_csv(a.out_dir / "b6_rows.csv", index=False)
        cur = df[df.condition == c["condition"]]
        print(f"{c['condition']}: QTDB MAE {cur[cur.dataset == 'QTDB'].endpoint_value.mean():.2f} ms, "
              f"MIT F1 {cur[cur.dataset == 'MITBIH'].endpoint_value.mean():.4f}, CC {cur.CC.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
