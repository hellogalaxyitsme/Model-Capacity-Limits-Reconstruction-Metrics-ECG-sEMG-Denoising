#!/usr/bin/env python3
"""Two-way subject x noise-window cluster bootstrap for sEMG SDR, MF_RMSE, and ARV_RMSE."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CHUNK = 1000


def cluster_bootstrap(d: np.ndarray, cluster: np.ndarray, rng: np.random.Generator,
                      resample_seeds: bool, n_boot: int) -> np.ndarray:
    ids, inv = np.unique(cluster, return_inverse=True)
    n_c = np.bincount(inv).astype(float)
    S = np.stack([np.bincount(inv, weights=d[:, s]) for s in range(d.shape[1])], axis=1)
    out = np.empty(n_boot)
    for start in range(0, n_boot, CHUNK):
        b = min(CHUNK, n_boot - start)
        cnt = rng.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), size=b).astype(float)
        per_seed = (cnt @ S) / (cnt @ n_c)[:, None]
        if resample_seeds:
            w = rng.multinomial(d.shape[1], np.full(d.shape[1], 1.0 / d.shape[1]), size=b)
            out[start:start + b] = (per_seed * w).sum(1) / d.shape[1]
        else:
            out[start:start + b] = per_seed.mean(1)
    return out


def two_way_bootstrap(d: np.ndarray, f1: np.ndarray, f2: np.ndarray, rng: np.random.Generator,
                      resample_seeds: bool, n_boot: int) -> np.ndarray:
    _, i1 = np.unique(f1, return_inverse=True)
    _, i2 = np.unique(f2, return_inverse=True)
    k1, k2 = i1.max() + 1, i2.max() + 1
    out = np.empty(n_boot)
    for start in range(0, n_boot, CHUNK):
        b = min(CHUNK, n_boot - start)
        w1 = rng.multinomial(k1, np.full(k1, 1.0 / k1), size=b).astype(float)
        w2 = rng.multinomial(k2, np.full(k2, 1.0 / k2), size=b).astype(float)
        w = w1[:, i1] * w2[:, i2]
        per_seed = (w @ d) / w.sum(1, keepdims=True)
        if resample_seeds:
            ws = rng.multinomial(d.shape[1], np.full(d.shape[1], 1.0 / d.shape[1]), size=b)
            out[start:start + b] = (per_seed * ws).sum(1) / d.shape[1]
        else:
            out[start:start + b] = per_seed.mean(1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--output-csv", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    all_seeds = [42, 43, 44, 45, 46]
    contrasts = [(6, 8, [42, 43, 44, 45, 46]), (8, 16, [42, 43, 44, 45, 46]),
                 (16, 24, [42, 43, 44]), (16, 32, [42, 43, 44])]
    metrics = ["CC", "SDR", "MF_RMSE", "ARV_RMSE"]
    pairs_needed = sorted({(w, s) for lo, hi, ss in contrasts for w in (lo, hi) for s in ss})
    rng = np.random.default_rng(args.seed)
    rows = []

    for task in ("ecg", "moa", "pli"):
        data = {m: {} for m in metrics}
        ref = None
        for w, s in pairs_needed:
            f = args.runs_dir / f"emg_{task}_cb_base{w}_seed{s}" / "per_segment_metrics.csv.gz"
            with gzip.open(f, "rt") as fh:
                df = pd.read_csv(fh, usecols=["segment_index", "subject", "noise_source", "noise_start"] + metrics)
            if ref is None:
                ref = df[["subject", "noise_source", "noise_start"]].copy()
            for m in metrics:
                data[m][(w, s)] = df[m].to_numpy(dtype=float)

        subj = ref["subject"].to_numpy()
        win = (ref["noise_source"].astype(str) + ":" + ref["noise_start"].astype(str)).to_numpy()
        art_codes, _ = pd.factorize(win, sort=True)
        n_subj = len(np.unique(subj))
        n_art = len(np.unique(art_codes))

        for m in metrics:
            for lo_w, hi_w, seeds in contrasts:
                d = np.column_stack([data[m][(hi_w, s)] - data[m][(lo_w, s)] for s in seeds])
                per_seed = d.mean(axis=0)
                delta = float(per_seed.mean())
                se_seed = float(per_seed.std(ddof=1) / np.sqrt(len(seeds)))
                tq = float(stats.t.ppf(0.975, len(seeds) - 1))
                seed_lo, seed_hi = delta - tq * se_seed, delta + tq * se_seed

                draws_2w = two_way_bootstrap(d, subj, art_codes, rng, False, args.n_boot)
                draws_joint = two_way_bootstrap(d, subj, art_codes, rng, True, args.n_boot)
                draws_subj = cluster_bootstrap(d, subj, rng, False, args.n_boot)
                sd_2w = float(draws_2w.std(ddof=1))
                half_add = tq * np.sqrt(se_seed ** 2 + sd_2w ** 2)

                for interval, lo, hi, bsd in [
                    ("seed_paired_t", seed_lo, seed_hi, np.nan),
                    ("source_subject", *np.percentile(draws_subj, [2.5, 97.5]), float(draws_subj.std(ddof=1))),
                    ("source_two_way", *np.percentile(draws_2w, [2.5, 97.5]), sd_2w),
                    ("joint_seed_source_two_way", *np.percentile(draws_joint, [2.5, 97.5]), float(draws_joint.std(ddof=1))),
                    ("additive_seed_source_two_way_t", delta - half_add, delta + half_add, np.nan),
                ]:
                    rows.append({
                        "task": task, "metric": m, "comparison": f"base{lo_w}_to_base{hi_w}",
                        "interval": interval, "increment": delta,
                        "ci95_low": float(lo), "ci95_high": float(hi),
                        "ci_width": float(hi - lo), "bootstrap_sd": bsd,
                        "n_segments": len(d), "n_subjects": n_subj, "n_artifact_sources": n_art,
                    })
        print(f"Finished task={task}", flush=True)

    out = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    sub = out[out["interval"] == "joint_seed_source_two_way"]
    print(sub[["task", "metric", "comparison", "increment", "ci95_low", "ci95_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
