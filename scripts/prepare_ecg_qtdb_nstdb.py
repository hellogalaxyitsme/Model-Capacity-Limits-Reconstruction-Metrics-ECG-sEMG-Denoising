#!/usr/bin/env python3
"""Build the QTDB + NSTDB ECG denoising benchmark (DeepFilter / DeScoD-ECG protocol).

Protocol recovered from the public code of DeepFilter (Romero et al. 2021,
github.com/fperdigon/DeepFilter, Data_Preparation/*.py) and DeScoD-ECG (Li et al. 2023,
github.com/HuayuLiArizona/Score-based-ECG-Denoising), whose data preparation is identical:

* QTDB, first channel, beats cut from (P-onset - 40 ms) to the next one using the `pu1`
  annotations; segments containing >= 2 'N' QRS marks are dropped; each beat is resampled
  250 -> 360 Hz with mirror padding (scipy resample_poly).
* Beat placed at offset 16 in a 512-sample zero vector after subtracting (b[0] + b[-1]) / 2;
  beats longer than 496 samples are discarded.
* Test records (14, two per QTDB source database): sel123, sel233, sel302, sel307, sel820,
  sel853, sel16420, sel16795, sele0106, sele0121, sel32, sel49, sel14046, sel15814.
* Noise: NSTDB record (`bw` in the published protocol), split into halves.
  noise_version 1: train = channel 1, first half; test = channel 2, second half.
  noise_version 2: train = channel 2, first half; test = channel 1, second half.
* Contamination: consecutive 512-sample noise windows (wrapping to the start when exhausted),
  scaled so the noise peak-to-peak amplitude is r x the beat peak-to-peak amplitude,
  r = randint(20, 200) / 100 (np.random.seed(1234); train draws first, then test).
* Validation: random 30 % of training beats (sklearn train_test_split, random_state=1, as in
  DeepFilter's dl_pipeline.py). Validation therefore shares records with training.

Known, unavoidable difference: DeepFilter iterates records in `glob` order, which is
filesystem dependent, so the per-beat pairing of noise windows and ratios cannot be
reproduced exactly. We iterate records in sorted order. Beat sets, record split, noise
split and the ratio distribution are identical.

Output (standard pack format): {train,val,test}.npy dicts with Y, X, A divided per segment by the
contaminated-signal SD (sigma_y), plus sigma_y, snr_db (realised, whole 512-sample window),
lambda (= amplitude ratio r); {split}_sources.csv with source IDs for every segment;
build_summary.json with counts, reuse statistics and output checksums.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split

TEST_RECORDS = ["sel123", "sel233", "sel302", "sel307", "sel820", "sel853", "sel16420", "sel16795",
                "sele0106", "sele0121", "sel32", "sel49", "sel14046", "sel15814"]
NEW_FS = 360
SAMPLES = 512
INIT_PADDING = 16


def extract_beats(record_path: Path) -> tuple[list[np.ndarray], int]:
    """DeepFilter Prepare_QTDatabase.prepare, one record."""
    signal, fields = wfdb.rdsamp(str(record_path))
    fs = fields["fs"]
    ann = wfdb.rdann(str(record_path), "pu1")
    anntype = np.array(ann.symbol)
    ann_samples = ann.sample
    p_idx = ann_samples[anntype == "p"]
    s_idx = ann_samples[anntype == "("]
    r_idx = ann_samples[anntype == "N"]
    ind = np.zeros(len(p_idx), dtype=np.int64)
    for j in range(len(p_idx)):
        ind[j] = np.where(p_idx[j] > s_idx)[0][-1]
    p_start = s_idx[ind] - int(0.04 * fs)
    sig = signal[:, 0]
    beats = []
    for k in range(len(p_start) - 1):
        remove = (r_idx > p_start[k]) & (r_idx < p_start[k + 1])
        if np.sum(remove) < 2:
            beats.append(sig[p_start[k]:p_start[k + 1]])
    out = []
    for b in beats:
        L = math.ceil(len(b) * NEW_FS / fs)
        norm_beat = list(reversed(b)) + list(b) + list(reversed(b))
        res = resample_poly(norm_beat, NEW_FS, fs)
        out.append(res[L - 1:2 * L - 1])
    return out, int(fs)


def contaminate(beats: list[np.ndarray], noise: np.ndarray, ratios: np.ndarray):
    """DeepFilter data_preparation.py contamination loop; also returns noise offsets and alpha."""
    noisy, scaled_noise, starts, alphas = [], [], [], []
    noise_index = 0
    for i, beat in enumerate(beats):
        seg = noise[noise_index:noise_index + SAMPLES]
        beat_pp = np.max(beat) - np.min(beat)
        noise_pp = np.max(seg) - np.min(seg)
        alpha = ratios[i] / (noise_pp / beat_pp)
        noisy.append(beat + alpha * seg)
        scaled_noise.append(alpha * seg)
        starts.append(noise_index)
        alphas.append(alpha)
        noise_index += SAMPLES
        if noise_index > (len(noise) - SAMPLES):
            noise_index = 0
    return np.array(noisy), np.array(scaled_noise), np.array(starts), np.array(alphas)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--qtdb-dir", type=Path, required=True)
    ap.add_argument("--nstdb-dir", type=Path, required=True)
    ap.add_argument("--noise", choices=["bw", "em", "ma"], default="bw")
    ap.add_argument("--noise-version", type=int, choices=[1, 2], default=1)
    ap.add_argument("--train-noise-fraction", type=float, default=1.0,
                    help="Noise-pool ablation: use only the first fraction (by time) of the training-noise"
                         "half for train/val; the test noise is unchanged. 1.0 = published protocol.")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if not 0 < a.train_noise_fraction <= 1:
        raise SystemExit("--train-noise-fraction must be in (0, 1]")
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise SystemExit(f"Output directory not empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- QTDB beats (sorted record order; see module docstring) ----
    records = sorted(p.stem for p in a.qtdb_dir.glob("*.dat"))
    missing_test = sorted(set(TEST_RECORDS) - set(records))
    if missing_test:
        raise SystemExit(f"Test records missing from QTDB: {missing_test}")
    train_beats, test_beats, train_src, test_src = [], [], [], []
    skipped = {"train": 0, "test": 0}
    beats_per_record = {}
    for rec in records:
        beats, fs = extract_beats(a.qtdb_dir / rec)
        beats_per_record[rec] = len(beats)
        split = "test" if rec in TEST_RECORDS else "train"
        for bi, b in enumerate(beats):
            b_sq = np.asarray(b)
            if b_sq.shape[0] > SAMPLES - INIT_PADDING:
                skipped[split] += 1
                continue
            b_np = np.zeros(SAMPLES)
            b_np[INIT_PADDING:b_sq.shape[0] + INIT_PADDING] = b_sq - (b_sq[0] + b_sq[-1]) / 2
            src = {"record": rec, "beat_index_in_record": bi, "beat_len_samples_360hz": int(b_sq.shape[0])}
            (test_beats if split == "test" else train_beats).append(b_np)
            (test_src if split == "test" else train_src).append(src)

    # ---- NSTDB noise ----
    sig, nfields = wfdb.rdsamp(str(a.nstdb_dir / a.noise))
    sig = np.array(sig)
    half = int(sig.shape[0] / 2)
    halves = {(1, "a"): sig[0:half, 0], (1, "b"): sig[half:-1, 0],
              (2, "a"): sig[0:half, 1], (2, "b"): sig[half:-1, 1]}
    if a.noise_version == 1:
        tr_key, te_key = (1, "a"), (2, "b")
    else:
        tr_key, te_key = (2, "a"), (1, "b")
    half_offset = {"a": 0, "b": half}
    train_noise = halves[tr_key]
    if a.train_noise_fraction < 1.0:
        n_keep = int(round(len(train_noise) * a.train_noise_fraction))
        if n_keep < SAMPLES:
            raise SystemExit("training-noise fraction leaves less than one window")
        train_noise = train_noise[:n_keep]

    # ---- contamination (same RNG order as DeepFilter) ----
    np.random.seed(1234)
    rnd_train = np.random.randint(low=20, high=200, size=len(train_beats)) / 100
    rnd_test = np.random.randint(low=20, high=200, size=len(test_beats)) / 100
    y_tr, a_tr, st_tr, al_tr = contaminate(train_beats, train_noise, rnd_train)
    y_te, a_te, st_te, al_te = contaminate(test_beats, halves[te_key], rnd_test)
    x_tr, x_te = np.array(train_beats), np.array(test_beats)

    idx_tr, idx_va = train_test_split(np.arange(len(train_beats)), test_size=0.3, shuffle=True, random_state=1)

    def pack(Y, X, A, ratios, idx):
        Y, X, A = Y[idx], X[idx], A[idx]
        sigma = Y.std(axis=1)
        snr = 10 * np.log10(np.sum(X ** 2, axis=1) / np.sum(A ** 2, axis=1))
        return {"Y": (Y / sigma[:, None]).astype(np.float32), "X": (X / sigma[:, None]).astype(np.float32),
                "A": (A / sigma[:, None]).astype(np.float32), "sigma_y": sigma.astype(np.float32),
                "snr_db": snr.astype(np.float32), "lambda": ratios[idx].astype(np.float32)}

    splits = {
        "train": (pack(y_tr, x_tr, a_tr, rnd_train, idx_tr), idx_tr, train_src, st_tr, al_tr, rnd_train, tr_key),
        "val": (pack(y_tr, x_tr, a_tr, rnd_train, idx_va), idx_va, train_src, st_tr, al_tr, rnd_train, tr_key),
        "test": (pack(y_te, x_te, a_te, rnd_test, np.arange(len(test_beats))), np.arange(len(test_beats)),
                 test_src, st_te, al_te, rnd_test, te_key),
    }
    summary = {"protocol": "DeepFilter/DeScoD-ECG QTDB+NSTDB", "noise_record": a.noise,
               "noise_version": a.noise_version, "train_noise_fraction": a.train_noise_fraction,
               "fs_hz": NEW_FS, "segment_samples": SAMPLES,
               "qtdb_records_found": len(records), "test_records": TEST_RECORDS,
               "beats_per_record_before_length_filter": beats_per_record,
               "skipped_beats_longer_than_496": skipped,
               "deepfilter_reported_counts_before_val_split": {"train": 71893, "test": 13306},
               "counts_before_val_split": {"train": len(train_beats), "test": len(test_beats)},
               "noise_fs_hz": nfields["fs"], "noise_total_samples": int(sig.shape[0]),
               "noise_half_samples": {"train": int(len(halves[tr_key])), "test": int(len(halves[te_key]))},
               "train_noise_samples_used": int(len(train_noise)),
               "splits": {}, "files": {}}
    for name, (p, idx, srcs, starts, alphas, ratios, key) in splits.items():
        np.save(a.out_dir / f"{name}.npy", p, allow_pickle=True)
        rows = []
        for j, i in enumerate(idx):
            s = srcs[i]
            rows.append({"segment_index": j, "split": name, "pool_index": int(i), **s,
                         "noise_record": a.noise, "noise_channel": key[0], "noise_half": key[1],
                         "noise_start_in_half": int(starts[i]),
                         "noise_start_abs": int(starts[i] + half_offset[key[1]]),
                         "amplitude_ratio": float(ratios[i]), "alpha": float(alphas[i]),
                         "sigma_y": float(p["sigma_y"][j]), "snr_db": float(p["snr_db"][j])})
        with open(a.out_dir / f"{name}_sources.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        recs = {r["record"] for r in rows}
        win_counts = np.unique([r["noise_start_in_half"] for r in rows], return_counts=True)[1]
        summary["splits"][name] = {
            "n_segments": len(rows), "n_records": len(recs),
            "n_distinct_noise_windows": int(len(win_counts)),
            "noise_window_reuse_mean": float(win_counts.mean()), "noise_window_reuse_max": int(win_counts.max()),
            "snr_db_mean": float(p["snr_db"].mean()), "snr_db_min": float(p["snr_db"].min()),
            "snr_db_max": float(p["snr_db"].max()), "lambda_min": float(p["lambda"].min()),
            "lambda_max": float(p["lambda"].max())}
    for f in sorted(a.out_dir.glob("*")):
        if f.name != "build_summary.json":
            summary["files"][f.name] = sha256(f)
    (a.out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("qtdb_records_found", "counts_before_val_split",
                                              "deepfilter_reported_counts_before_val_split",
                                              "skipped_beats_longer_than_496", "splits")}, indent=1))


if __name__ == "__main__":
    main()
