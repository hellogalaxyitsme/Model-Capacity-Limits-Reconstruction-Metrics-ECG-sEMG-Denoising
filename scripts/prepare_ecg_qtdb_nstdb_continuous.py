#!/usr/bin/env python3
"""Continuous-window, mixed-noise variant of the QTDB+NSTDB benchmark .

Same sources as the published protocol (prepare_ecg_qtdb_nstdb.py):
* Clean: QTDB channel 1, whole records resampled 250 -> 360 Hz (resample_poly 36/25). The 14
  DeepFilter test records form the test split; the other 90 records form train/validation.
* Noise: NSTDB bw, em, ma; noise version 1 halves (train/val: channel 1 first half; test: channel 2
  second half), the same halves as the primary split.
* Amplitude: noise peak-to-peak = r x clean-window peak-to-peak, r = randint(20, 200) / 100.
Differences from the published protocol (continuous mixed-noise):
* 512-sample continuous windows instead of zero-padded single beats (train stride 256; val/test
  stride 512). Each clean window has its mean removed (the analogue of DeepFilter's offset removal).
* Noise type drawn uniformly per window from {bw, em, ma}; each type has its own consecutive
  window pointer that wraps at the end of its half (as in DeepFilter).
* Validation = record-level split: a fixed random 25% of the 90 training records (seed 1234).
All randomness comes from numpy default_rng(1234). Windows whose clean peak-to-peak is ~0 are skipped
(counted). Output: standard pack format ({train,val,test}.npy) + {split}_sources.csv + build_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly

TEST_RECORDS = ["sel123", "sel233", "sel302", "sel307", "sel820", "sel853", "sel16420", "sel16795",
                "sele0106", "sele0121", "sel32", "sel49", "sel14046", "sel15814"]
MITBIH_DERIVED_QTDB = {
    "sel100", "sel102", "sel103", "sel104", "sel114", "sel116", "sel117", "sel123",
    "sel213", "sel221", "sel223", "sel230", "sel231", "sel232", "sel233",
}
NOISES = ["bw", "em", "ma"]
W = 512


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
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-fraction", type=float, default=0.25)
    ap.add_argument("--exclude-mitbih", action="store_true",
                    help="Exclude all 15 MIT-BIH-derived QTDB records from train/val splits for zero MIT-BIH overlap.")
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise SystemExit(f"Output directory not empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)

    records = sorted(p.stem for p in a.qtdb_dir.glob("*.dat"))
    train_pool = [r for r in records if r not in TEST_RECORDS and (not a.exclude_mitbih or r not in MITBIH_DERIVED_QTDB)]
    perm = rng.permutation(len(train_pool))
    n_val = int(round(a.val_fraction * len(train_pool)))
    val_recs = sorted(train_pool[i] for i in perm[:n_val])
    tr_recs = sorted(train_pool[i] for i in perm[n_val:])

    noise = {}
    for n in NOISES:
        sig, f = wfdb.rdsamp(str(a.nstdb_dir / n))
        half = int(sig.shape[0] / 2)
        noise[n] = {"train": (sig[0:half, 0], 1, "a", 0), "test": (sig[half:-1, 1], 2, "b", half)}
    ptr = {(n, h): 0 for n in NOISES for h in ("train", "test")}

    def windows(rec_list: list[str], stride: int, noise_half: str, split: str):
        Y, X, A, ratios, rows, skipped = [], [], [], [], [], 0
        for rec in rec_list:
            s, f = wfdb.rdsamp(str(a.qtdb_dir / rec))
            if int(f["fs"]) != 250:
                raise SystemExit(f"{rec}: unexpected fs {f['fs']}")
            x_rec = resample_poly(s[:, 0], 36, 25)
            for start in range(0, len(x_rec) - W + 1, stride):
                x = x_rec[start:start + W] - x_rec[start:start + W].mean()
                pp_x = x.max() - x.min()
                if not np.isfinite(pp_x) or pp_x < 1e-6:
                    skipped += 1
                    continue
                n = NOISES[rng.integers(3)]
                arr, ch, hf, off = noise[n][noise_half]
                i0 = ptr[(n, noise_half)]
                seg = arr[i0:i0 + W]
                ptr[(n, noise_half)] = i0 + W if i0 + W <= len(arr) - W else 0
                r = rng.integers(20, 200) / 100
                alpha = r * pp_x / (seg.max() - seg.min())
                a_w = alpha * seg
                Y.append(x + a_w); X.append(x); A.append(a_w); ratios.append(r)
                rows.append({"split": split, "record": rec, "clean_start_360hz": start, "noise_record": n,
                             "noise_channel": ch, "noise_half": hf, "noise_start_in_half": i0,
                             "noise_start_abs": i0 + off, "amplitude_ratio": r, "alpha": alpha})
        Y, X, A = (np.asarray(v) for v in (Y, X, A))
        sigma = Y.std(axis=1)
        snr = 10 * np.log10(np.sum(X ** 2, axis=1) / np.sum(A ** 2, axis=1))
        pack = {"Y": (Y / sigma[:, None]).astype(np.float32), "X": (X / sigma[:, None]).astype(np.float32),
                "A": (A / sigma[:, None]).astype(np.float32), "sigma_y": sigma.astype(np.float32),
                "snr_db": snr.astype(np.float32), "lambda": np.asarray(ratios, dtype=np.float32)}
        for j, row in enumerate(rows):
            row["segment_index"] = j
            row["sigma_y"] = float(sigma[j])
            row["snr_db"] = float(snr[j])
        return pack, rows, skipped

    summary = {"protocol": "B1-a continuous-window mixed-noise variant of QTDB+NSTDB (noise version 1 halves)",
               "fs_hz": 360, "window": W, "train_records": tr_recs, "val_records": val_recs,
               "test_records": TEST_RECORDS, "splits": {}, "files": {}}
    for split, recs, stride, half in [("train", tr_recs, 256, "train"), ("val", val_recs, 512, "train"),
                                      ("test", TEST_RECORDS, 512, "test")]:
        pack, rows, skipped = windows(recs, stride, half, split)
        np.save(a.out_dir / f"{split}.npy", pack, allow_pickle=True)
        cols = ["segment_index", "split", "record", "clean_start_360hz", "noise_record", "noise_channel",
                "noise_half", "noise_start_in_half", "noise_start_abs", "amplitude_ratio", "alpha", "sigma_y", "snr_db"]
        with open(a.out_dir / f"{split}_sources.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        types, counts = np.unique([r["noise_record"] for r in rows], return_counts=True)
        win = {}
        for r in rows:
            win[(r["noise_record"], r["noise_start_in_half"])] = win.get((r["noise_record"], r["noise_start_in_half"]), 0) + 1
        summary["splits"][split] = {
            "n_segments": len(rows), "n_records": len(recs), "stride": stride, "skipped_flat_windows": skipped,
            "noise_type_counts": dict(zip(types.tolist(), counts.tolist())),
            "n_distinct_noise_windows": len(win), "noise_window_reuse_mean": float(np.mean(list(win.values()))),
            "snr_db_mean": float(pack["snr_db"].mean()), "snr_db_min": float(pack["snr_db"].min()),
            "snr_db_max": float(pack["snr_db"].max())}
    for f in sorted(a.out_dir.glob("*")):
        if f.name != "build_summary.json":
            summary["files"][f.name] = sha256(f)
    (a.out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["splits"], indent=1))


if __name__ == "__main__":
    main()
