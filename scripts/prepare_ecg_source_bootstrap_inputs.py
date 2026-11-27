#!/usr/bin/env python3
"""Write the inputs of the shared script analyze_source_cluster_bootstrap.py for ECG contrasts.

For each label (e.g. bw_nv1) writes
  <label>_per_segment_cc.csv columns base{W}_seed{S}: per-segment test CC of each run
  <label>_test_source_map.csv segment, clean_eeg_source (= QTDB record), artifact_source
                                (= NSTDB noise window start), *_match_corr = 1.0 (sources are
                                known exactly from the builder's *_sources.csv, no matching needed)
Column names follow the shared script; "clean_eeg_source" here means the clean ECG record.
Record and noise window are crossed factors, so the shared script runs record-only, window-only and
two-way (pigeonhole) bootstraps.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--label", required=True, help="output label, e.g. bw_nv1")
    ap.add_argument("--run-prefix", required=True, help="e.g. ecg_bw (nv1) or ecg_bwnv2")
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    widths = [int(x) for x in a.widths.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    cols, ref = {}, None
    for w in widths:
        for s in seeds:
            f = a.runs_dir / f"{a.run_prefix}_cb_base{w}_seed{s}" / "per_segment_metrics.csv.gz"
            with gzip.open(f, "rt") as fh:
                df = pd.read_csv(fh)
            if ref is None:
                ref = df[["segment_index", "record", "noise_start_abs"]].copy()
            elif not (df[["record", "noise_start_abs"]].to_numpy() == ref[["record", "noise_start_abs"]].to_numpy()).all():
                raise SystemExit(f"segment order differs in {f}")
            cols[f"base{w}_seed{s}"] = df["CC"].to_numpy()
    pd.DataFrame(cols).to_csv(a.output_dir / f"{a.label}_per_segment_cc.csv", index=False)
    # integer codes: the shared script stacks both factors into one numeric array (np.unique axis=0)
    rec_codes, rec_names = pd.factorize(ref["record"], sort=True)
    smap = pd.DataFrame({"segment": np.arange(len(ref)), "clean_eeg_source": rec_codes,
                         "artifact_source": ref["noise_start_abs"].astype(np.int64), "clean_match_corr": 1.0,
                         "artifact_match_corr": 1.0, "record_name": ref["record"]})
    smap.to_csv(a.output_dir / f"{a.label}_test_source_map.csv", index=False)
    print(f"{a.label}: {len(ref)} segments, {ref['record'].nunique()} records, "
          f"{ref['noise_start_abs'].nunique()} noise windows, {len(cols)} runs")


if __name__ == "__main__":
    main()
