#!/usr/bin/env python3
"""sEMG denoising packs from NinaPro DB2 (EMG phase, capacity standard benchmark + mixed downstream denoiser).

Protocol follows TrustEMG-Net (Wang et al., arXiv 2410.03843, IEEE JBHI), the most explicit published
NinaPro DB2 sEMG denoising protocol:
* sEMG: NinaPro DB2 (40 subjects, 12 channels, 2 kHz). 4th-order Butterworth band-pass 20-500 Hz
  (zero-phase), downsampled to 1 kHz, divided by the max |x| of that subject/exercise/channel recording,
  cut into non-overlapping 2-s segments (2,000 samples); "silent" segments removed. Silent is not defined
  in the paper; here a segment is kept if >= 50 % of its samples carry a movement label (restimulus > 0).
* Split (paper: Exercise 1 channel 2 for train/val, Exercise 2 channel 11 for test; 25/5/10 subjects;
  subject lists not published): train = subjects 1-25 (capacity, ch2), val = 26-30 (capacity, ch2),
  test = 31-40 (E2, ch11). Configurable.
* Contaminants at 1 kHz (train / test sources disjoint):
  - ecg: MIT-BIH NSRD; test records 19090, 19093, 19140, 19830, train = the other 14 (paper Table I);
    channel 1, a 30-min excerpt per record starting at 1 h (memory), 128 Hz -> 1 kHz (polyphase),
    high-pass 1 Hz, 60 Hz notch, low-pass 200 Hz (paper).
  - moa: motion artefact = MIT-BIH NSTDB 'em' (paper's second MOA source); channel 1 train, channel 2
    test (the paper's channel rule for NSTDB BW); 360 Hz -> 1 kHz.
  - pli: simulated power-line sine, train frequencies 58.4-61.4 Hz step 0.2, test 58.8-61.5 Hz step 0.375
    (paper Table I), random phase, amplitude drift +-10 % (slow sinusoidal, 0.1-0.5 Hz).
  - bw: NSTDB 'bw' (ch1 train / ch2 test); wgn: white Gaussian noise (only used by --task mixed).
* SNR (power ratio over the segment): train/val levels 1, -3, -7, -11, -15 dB; test 2, -2, -6, -10,
  -14 dB (paper). Every clean segment is mixed once at every level (paper: x 5 SNRs).
* --task ecg|moa|pli: single-contaminant packs (capacity tasks). --task mixed: one contaminant drawn
  uniformly per noisy segment from {ecg, moa, pli, bw, wgn} (single type; the paper also uses 3/5-type
  compounds, not used here) at one SNR level drawn per segment (keeps the 12-channel pack size
  manageable), with --mixed-fold for the downstream denoisers: fold A trains on subjects
  1-20 (all 12 channels, capacity), fold B on 21-40, so every downstream subject has a denoiser that never saw it.
Output: standard pack format ({train,val,test}.npy dicts Y/X/A normalised by the noisy-segment SD, sigma_y,
snr_db (realised), lambda (= target SNR dB)) + {split}_sources.csv + build_summary.json (with sha256).
All randomness from numpy default_rng(--seed, default 1234).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
import wfdb
from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, filtfilt

FS = 1000
W = 2000
SNR_TRAIN = [1, -3, -7, -11, -15]
SNR_TEST = [2, -2, -6, -10, -14]
NSRD_TEST = ["19090", "19093", "19140", "19830"]
PLI_TRAIN = np.round(np.arange(58.4, 61.4 + 1e-9, 0.2), 4)
PLI_TEST = np.round(np.arange(58.8, 61.5 + 1e-9, 0.375), 4)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_mat(db2: Path, subject: int, exercise: int) -> Path:
    hits = sorted(db2.rglob(f"S{subject}_E{exercise}_A1.mat"))
    if not hits:
        raise SystemExit(f"missing S{subject}_E{exercise}_A1.mat under {db2}")
    return hits[0]


def load_emg(db2: Path, subject: int, exercise: int, channels: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return preprocessed emg (T, C) at 1 kHz, restimulus and rerepetition at 1 kHz."""
    m = sio.loadmat(str(find_mat(db2, subject, exercise)))
    emg = np.asarray(m["emg"], dtype=np.float64)[:, channels]
    lab = np.asarray(m["restimulus"]).ravel()
    rep = np.asarray(m["rerepetition"]).ravel()
    sos = butter(4, [20, 500], btype="band", fs=2000, output="sos")
    emg = sosfiltfilt(sos, emg, axis=0)
    emg = resample_poly(emg, 1, 2, axis=0)
    n = emg.shape[0]
    lab, rep = lab[::2][:n], rep[::2][:n]
    emg = emg / (np.max(np.abs(emg), axis=0, keepdims=True) + 1e-12)
    return emg, lab, rep


def active_segments(lab: np.ndarray) -> list[int]:
    return [s for s in range(0, len(lab) - W + 1, W) if np.mean(lab[s:s + W] > 0) >= 0.5]


class NoiseBank:
    def __init__(self, nsrd: Path, nstdb: Path, split: str, rng: np.random.Generator):
        self.rng, self.split = rng, split
        recs = sorted(p.stem for p in nsrd.glob("*.dat"))
        use = [r for r in recs if (r in NSRD_TEST) == (split == "test")]
        b, a = iirnotch(60, 30, fs=FS)
        sos_hp = butter(4, 1, btype="high", fs=FS, output="sos")
        sos_lp = butter(4, 200, btype="low", fs=FS, output="sos")
        self.ecg = {}
        for r in use:
            # 30-min excerpt per record, starting 1 h into the 24-h recording (memory: 24 h at 1 kHz ~ 0.7 GB/record)
            s, f = wfdb.rdsamp(str(nsrd / r), channels=[0], sampfrom=128 * 3600, sampto=128 * 3600 + 128 * 1800)
            x = resample_poly(s[:, 0], int(FS / 8), int(f["fs"] / 8))  # 128 -> 1000 = 125/16
            x = x[np.isfinite(x)]
            x = sosfiltfilt(sos_lp, filtfilt(b, a, sosfiltfilt(sos_hp, x)))
            self.ecg[r] = x
        ch = 0 if split != "test" else 1
        self.nst = {}
        for n in ("em", "bw"):
            s, f = wfdb.rdsamp(str(nstdb / n))
            self.nst[n] = resample_poly(s[:, ch], 25, 9)  # 360 -> 1000
        self.pli_f = PLI_TRAIN if split != "test" else PLI_TEST

    def draw(self, kind: str) -> tuple[np.ndarray, dict]:
        r = self.rng
        if kind == "ecg":
            rec = sorted(self.ecg)[int(r.integers(len(self.ecg)))]
            x = self.ecg[rec]; i0 = int(r.integers(0, len(x) - W))
            return x[i0:i0 + W].copy(), {"noise_source": f"nsrd:{rec}", "noise_start": i0}
        if kind in ("moa", "bw"):
            key = "em" if kind == "moa" else "bw"
            x = self.nst[key]; i0 = int(r.integers(0, len(x) - W))
            return x[i0:i0 + W].copy(), {"noise_source": f"nstdb:{key}:ch{1 if self.split != 'test' else 2}", "noise_start": i0}
        if kind == "pli":
            f0 = float(self.pli_f[int(r.integers(len(self.pli_f)))])
            t = np.arange(W) / FS
            amp = 1 + 0.1 * np.sin(2 * np.pi * r.uniform(0.1, 0.5) * t + r.uniform(0, 2 * np.pi))
            return amp * np.sin(2 * np.pi * f0 * t + r.uniform(0, 2 * np.pi)), {"noise_source": f"pli:{f0}", "noise_start": -1}
        if kind == "wgn":
            return r.standard_normal(W), {"noise_source": "wgn", "noise_start": -1}
        raise ValueError(kind)


def build_split(db2, items, kinds, snrs, bank, split):
    """items: list of (subject, exercise, channel_index)."""
    Y, X, A, lam, rows = [], [], [], [], []
    cache = {}
    for subj, ex, ch in items:
        key = (subj, ex)
        if key not in cache:
            cache.clear()
            cache[key] = load_emg(db2, subj, ex, list(range(12)))
        emg, lab, rep = cache[key]
        x_ch = emg[:, ch]
        for s in active_segments(lab):
            x = x_ch[s:s + W]
            px = np.mean(x ** 2)
            levels = snrs if len(kinds) == 1 else [snrs[int(bank.rng.integers(len(snrs)))]]  # mixed: one level
            for snr in levels:
                kind = kinds[int(bank.rng.integers(len(kinds)))] if len(kinds) > 1 else kinds[0]
                n, meta = bank.draw(kind)
                pn = np.mean(n ** 2) + 1e-20
                a = n * np.sqrt(px / (pn * 10 ** (snr / 10)))
                Y.append(x + a); X.append(x); A.append(a); lam.append(snr)
                rows.append({"split": split, "subject": subj, "exercise": ex, "channel": ch + 1, "clean_start_1khz": s,
                             "repetition": int(np.bincount(rep[s:s + W].astype(int)).argmax()), "noise_type": kind,
                             **meta, "target_snr_db": snr})
    Y, X, A = (np.asarray(v) for v in (Y, X, A))
    sigma = Y.std(axis=1)
    snr_real = 10 * np.log10(np.sum(X ** 2, axis=1) / np.sum(A ** 2, axis=1))
    pack = {"Y": (Y / sigma[:, None]).astype(np.float32), "X": (X / sigma[:, None]).astype(np.float32),
            "A": (A / sigma[:, None]).astype(np.float32), "sigma_y": sigma.astype(np.float32),
            "snr_db": snr_real.astype(np.float32), "lambda": np.asarray(lam, dtype=np.float32)}
    for j, row in enumerate(rows):
        row["segment_index"] = j; row["sigma_y"] = float(sigma[j]); row["snr_db"] = float(snr_real[j])
    return pack, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db2-dir", type=Path, required=True)
    ap.add_argument("--nsrd-dir", type=Path, required=True)
    ap.add_argument("--nstdb-dir", type=Path, required=True)
    ap.add_argument("--task", choices=["ecg", "moa", "pli", "mixed"], required=True)
    ap.add_argument("--mixed-fold", choices=["A", "B"], default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--subjects", default="1-40", help="debug: e.g. 1-4")
    ap.add_argument("--smoke", default=None, help="DEV ONLY: comma list of 3 subjects -> train,val,test (single task)")
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise SystemExit(f"Output directory not empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(v) for v in a.subjects.split("-"))
    allowed = set(range(lo, hi + 1))
    rng = np.random.default_rng(a.seed)
    if a.task != "mixed":
        kinds = [a.task]
        sub = lambda r: [s for s in r if s in allowed]  # noqa: E731
        splits = {"train": [(s, 1, 1) for s in sub(range(1, 26))], "val": [(s, 1, 1) for s in sub(range(26, 31))],
                  "test": [(s, 2, 10) for s in sub(range(31, 41))]}
    else:
        if a.mixed_fold is None:
            raise SystemExit("--task mixed needs --mixed-fold A|B")
        kinds = ["ecg", "moa", "pli", "bw", "wgn"]
        own = list(range(1, 21)) if a.mixed_fold == "A" else list(range(21, 41))
        other = [s for s in range(1, 41) if s not in own]
        own, other = [s for s in own if s in allowed], [s for s in other if s in allowed]
        n_val = max(1, len(own) // 5)
        splits = {"train": [(s, 1, c) for s in own[:-n_val] for c in range(12)],
                  "val": [(s, 1, c) for s in own[-n_val:] for c in range(12)],
                  "test": [(s, 1, c) for s in other[:4] for c in range(12)]}
    if a.smoke:
        t, v, s = (int(x) for x in a.smoke.split(","))
        chs = [1] if a.task != "mixed" else list(range(12))
        splits = {"train": [(t, 1, c) for c in chs], "val": [(v, 1, c) for c in chs],
                  "test": [(s, 2 if a.task != "mixed" else 1, 10 if a.task != "mixed" else c) for c in chs]}
    summary = {"protocol": "NinaPro DB2 sEMG denoising (TrustEMG-Net protocol; see docstring)", "task": a.task,
               "mixed_fold": a.mixed_fold, "fs_hz": FS, "window": W, "seed": a.seed,
               "snr_train_val": SNR_TRAIN, "snr_test": SNR_TEST, "splits": {}, "files": {}}
    for split, items in splits.items():
        bank = NoiseBank(a.nsrd_dir, a.nstdb_dir, "test" if split == "test" else "train", rng)
        pack, rows = build_split(a.db2_dir, items, kinds, SNR_TEST if split == "test" else SNR_TRAIN, bank, split)
        np.save(a.out_dir / f"{split}.npy", pack, allow_pickle=True)
        with open(a.out_dir / f"{split}_sources.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        summary["splits"][split] = {"n_segments": len(rows), "n_clean_segments": len(rows) // (5 if len(kinds) == 1 else 1),
                                    "subjects": sorted({i[0] for i in items}), "exercise_channel": sorted({(i[1], i[2] + 1) for i in items})[:3],
                                    "noise_type_counts": {k: sum(r["noise_type"] == k for r in rows) for k in kinds},
                                    "snr_db_mean": float(pack["snr_db"].mean())}
        print(split, summary["splits"][split], flush=True)
    for f in sorted(a.out_dir.glob("*")):
        if f.name != "build_summary.json":
            summary["files"][f.name] = sha256(f)
    (a.out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
