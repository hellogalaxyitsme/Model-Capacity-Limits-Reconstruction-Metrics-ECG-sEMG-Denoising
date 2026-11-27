#!/usr/bin/env python3
"""Source-level uncertainty for paired EEGDenoiseNet width contrasts.

The statistic is the reported increment: the mean over matched training seeds of
[test-mean CC(larger width) - test-mean CC(smaller width)]. The seed-only paired-t interval treats
the fixed test segments as known; the intervals below also propagate uncertainty from the finite
pool of test sources:

  seed_paired_t two-sided paired-t 95% interval over seeds
  source_* percentile cluster bootstrap over test source clusters, seeds fixed
  joint_seed_source_* seeds and source clusters resampled independently in each replicate
  additive_seed_*_t conservative: increment +/- t_{n_seeds-1} * sqrt(SE_seed^2 + SD_source^2)

When clean-EEG and artifact sources are paired one-to-one (EEGDenoiseNet EOG) each pair is one
cluster. When they are crossed (EEGDenoiseNet EMG) segments are clustered by artifact source, by
clean-EEG source, and two-way (both factors resampled independently; segment weight = product of
the two multiplicities).

Inputs per contrast label are <label>_per_segment_cc.csv from
scripts/evaluate_eegdenoisenet_per_segment_cc.py and <label>_test_source_map.csv from
scripts/map_eegdenoisenet_test_sources.py. Contrasts share one random stream in the order given.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_CONTRASTS = ["eog:8:16", "emg:6:8"]
CHUNK = 1_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--contrast",
        action="append",
        default=None,
        help="LABEL:LOW_WIDTH:HIGH_WIDTH; repeatable. Default: eog:8:16 and emg:6:8.",
    )
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--margins", default="0.0025,0.005,0.010")
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261028)
    parser.add_argument("--min-match-corr", type=float, default=0.999999)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    args.contrast = args.contrast or DEFAULT_CONTRASTS
    return args


def classify(lo: float, hi: float, margin: float) -> str:
    if -margin < lo and hi < margin:
        return "formal_practical_equivalence"
    if lo > 0:
        return "positive_gain_not_equivalent"
    if hi < 0:
        return "detected_decrease_not_equivalent"
    return "inconclusive"


def cluster_bootstrap(d: np.ndarray, cluster: np.ndarray, rng: np.random.Generator,
                      resample_seeds: bool, n_boot: int) -> np.ndarray:
    """d: segments x seeds paired CC differences, resampled by one clustering factor."""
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
    """Pigeonhole bootstrap: resample levels of both crossed factors independently."""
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
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(part) for part in args.seeds.replace(",", " ").split()]
    margins = [float(part) for part in args.margins.replace(",", " ").split()]
    n_boot = args.bootstrap_resamples
    rng = np.random.default_rng(args.bootstrap_seed)
    rows = []
    for spec in args.contrast:
        label, lo_w, hi_w = spec.split(":")
        lo_w, hi_w = int(lo_w), int(hi_w)
        cc = pd.read_csv(args.input_dir / f"{label}_per_segment_cc.csv")
        smap = pd.read_csv(args.input_dir / f"{label}_test_source_map.csv")
        if len(cc) != len(smap) or not (smap["segment"].to_numpy() == np.arange(len(smap))).all():
            raise ValueError(f"{label}: per-segment CC and source map do not align.")
        if smap[["clean_match_corr", "artifact_match_corr"]].min().min() < args.min_match_corr:
            raise ValueError(f"{label}: source map contains inexact matches.")
        d = np.column_stack([cc[f"base{hi_w}_seed{s}"] - cc[f"base{lo_w}_seed{s}"] for s in seeds])
        per_seed = d.mean(0)
        delta = per_seed.mean()

        se = per_seed.std(ddof=1) / np.sqrt(len(seeds))
        tq = stats.t.ppf(0.975, len(seeds) - 1)
        intervals: dict[str, tuple[float, float, float | None]] = {
            "seed_paired_t": (delta - tq * se, delta + tq * se, None)
        }

        eeg, art = smap["clean_eeg_source"].to_numpy(), smap["artifact_source"].to_numpy()
        n_pairs = len(np.unique(np.stack([eeg, art], 1), axis=0))
        schemes: dict[str, Callable[[bool], np.ndarray]]
        if len(np.unique(eeg)) == len(np.unique(art)) == n_pairs:
            schemes = {"source_pair": lambda rs: cluster_bootstrap(d, eeg, rng, rs, n_boot)}
        else:
            schemes = {
                "source_artifact": lambda rs: cluster_bootstrap(d, art, rng, rs, n_boot),
                "source_clean_eeg": lambda rs: cluster_bootstrap(d, eeg, rng, rs, n_boot),
                "source_two_way": lambda rs: two_way_bootstrap(d, eeg, art, rng, rs, n_boot),
            }
        for name, fn in schemes.items():
            for resample_seeds, interval in [(False, name), (True, f"joint_seed_{name}")]:
                draws = fn(resample_seeds)
                intervals[interval] = (*np.percentile(draws, [2.5, 97.5]), draws.std(ddof=1))
            half = tq * np.sqrt(se ** 2 + intervals[name][2] ** 2)
            intervals[f"additive_seed_{name}_t"] = (delta - half, delta + half, None)

        for interval, (lo, hi, boot_sd) in intervals.items():
            row = {
                "run_id": args.run_id,
                "contrast": label,
                "comparison": f"base{lo_w}_to_base{hi_w}",
                "interval": interval,
                "increment": delta,
                "ci95_low": lo,
                "ci95_high": hi,
                "ci_width": hi - lo,
                "bootstrap_sd": boot_sd,
                "n_segments": len(d),
                "n_clean_eeg_sources": len(np.unique(eeg)),
                "n_artifact_sources": len(np.unique(art)),
                "n_seeds": len(seeds),
                "bootstrap_resamples": None if boot_sd is None else n_boot,
            }
            for m in margins:
                row[f"class_margin_{m}"] = classify(lo, hi, m)
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(args.output_dir / "source-bootstrap_intervals.csv", index=False)
    pd.set_option("display.width", 220)
    print(out[["contrast", "interval", "increment", "ci95_low", "ci95_high", "ci_width"]].to_string(index=False))


if __name__ == "__main__":
    main()
