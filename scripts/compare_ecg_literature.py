#!/usr/bin/env python3
"""Literature-comparable BW results: pool noise-version 1 and 2 test sets, as DeepFilter's table does.

For each controlled run family (backbone widths, baseline baselines) with both an nv1 and an nv2 run for
seeds 42-44, concatenate the per-segment DeepFilter metrics of the two test sets (the clean test
beats are identical in both versions, so PRD's global-mean denominator is unchanged), take mean and
SD over segments (DeepFilter's reporting), then average the per-seed means/SDs over seeds and give
the between-seed SD of the mean. Published rows are appended from
data/literature/ecg_bw_published_results.csv.
Output: ecg_bw_literature_comparison.csv
Note: baseline baselines have nv1 runs only, so they are reported on nv1 (flagged in the 'test_sets' column).
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["SSD", "MAD", "PRD", "COS_SIM"]


def seg(run_dir: Path, fname: str = "per_segment_metrics.csv.gz") -> pd.DataFrame | None:
    f = run_dir / fname
    if not f.exists():
        return None
    with gzip.open(f, "rt") as fh:
        return pd.read_csv(fh, usecols=KEYS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    families = [(f"backbone base{w}", f"cb_base{w}") for w in (2, 4, 6, 8, 16)]
    families += [("DeepFilter LANLD (port)", "dflanld"), ("FCN-DAE (port)", "fcndae"), ("DRNN (port)", "drnn"),
                 ("learned FIR", "fir"), ("tiny TCN", "tcn")] + [(f"Patch-Transformer d{d}", f"pt{d}")
                                                                 for d in (8, 16, 24, 32, 48)]
    families = [(lab, tag, "per_segment_metrics.csv.gz") for lab, tag in families]
    families += [("EEGDenoiseNet complex CNN (8.46M, controlled)", "eegdncnn", "per_segment_metrics.csv.gz"),
                 ("DeScoD-ECG 10-shot (published recipe, retrained)", "descod", "per_segment_metrics.csv.gz"),
                 ("DeScoD-ECG 1-shot (published recipe, retrained)", "descod", "per_segment_metrics_shots1.csv.gz")]
    rows = []
    for label, tag, fname in families:
        per_seed, sets = [], None
        for seed in (42, 43, 44):
            a1 = seg(a.runs_dir / f"ecg_bw_{tag}_seed{seed}", fname)
            a2 = seg(a.runs_dir / f"ecg_bwnv2_{tag}_seed{seed}", fname)
            if a1 is None:
                continue
            if a2 is not None:
                df, sets = pd.concat([a1, a2]), "nv1+nv2 pooled"
            else:
                df, sets = a1, "nv1 only"
            per_seed.append({**{f"{k}_mean": df[k].mean() for k in KEYS}, **{f"{k}_sd": df[k].std(ddof=0) for k in KEYS}})
        if not per_seed:
            continue
        ps = pd.DataFrame(per_seed)
        row = {"source": "this study (controlled pipeline)", "model": label, "n_seeds": len(ps), "test_sets": sets}
        for k in KEYS:
            row[f"{k}_mean"] = ps[f"{k}_mean"].mean()
            row[f"{k}_sd"] = ps[f"{k}_sd"].mean()
            row[f"{k}_between_seed_sd"] = ps[f"{k}_mean"].std(ddof=1) if len(ps) > 1 else np.nan
        rows.append(row)
    # Gap fix (, 2026-11-25): matched nv1-only backbone rows (DeScoD and the baseline baselines are nv1 only),
    # and the DeScoD released weights evaluated in this pipeline (single run, no seed).
    for w in (4, 6, 8, 16):
        per_seed = []
        for seed in (42, 43, 44):
            a1 = seg(a.runs_dir / f"ecg_bw_cb_base{w}_seed{seed}")
            if a1 is not None:
                per_seed.append({**{f"{k}_mean": a1[k].mean() for k in KEYS}, **{f"{k}_sd": a1[k].std(ddof=0) for k in KEYS}})
        if per_seed:
            ps = pd.DataFrame(per_seed)
            row = {"source": "this study (controlled pipeline)", "model": f"backbone base{w} (nv1 only, matched)",
                   "n_seeds": len(ps), "test_sets": "nv1 only"}
            for k in KEYS:
                row[f"{k}_mean"], row[f"{k}_sd"] = ps[f"{k}_mean"].mean(), ps[f"{k}_sd"].mean()
                row[f"{k}_between_seed_sd"] = ps[f"{k}_mean"].std(ddof=1) if len(ps) > 1 else np.nan
            rows.append(row)
    for label, fname in [("DeScoD-ECG 10-shot (released weights, our pipeline)", "per_segment_metrics.csv.gz"),
                         ("DeScoD-ECG 1-shot (released weights, our pipeline)", "per_segment_metrics_shots1.csv.gz")]:
        df = seg(a.runs_dir / "ecg_bw_descodreleased_nv1", fname)
        if df is not None:
            rows.append({"source": "this study (controlled pipeline)", "model": label, "n_seeds": 1, "test_sets": "nv1 only",
                         **{f"{k}_mean": df[k].mean() for k in KEYS}, **{f"{k}_sd": df[k].std(ddof=0) for k in KEYS}})
    lit = pd.read_csv(ROOT / "data" / "literature" / "ecg_bw_published_results.csv")
    lit["test_sets"] = "as published"
    out = pd.concat([pd.DataFrame(rows), lit], ignore_index=True)
    out.to_csv(a.output_dir / "ecg_bw_literature_comparison.csv", index=False)
    print(out[["source", "model", "test_sets"] + [f"{k}_mean" for k in KEYS]].to_string(index=False))


if __name__ == "__main__":
    main()
