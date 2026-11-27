#!/usr/bin/env python3
"""Inputs of the shared analyze_source_cluster_bootstrap.py for EMG contrasts .

For each task (ecg/moa/pli) writes
  emg_<task>_per_segment_cc.csv columns base{W}_seed{S}: per-segment test CC of each run
  emg_<task>_test_source_map.csv segment, clean_eeg_source (= test SUBJECT, 10 clusters; the shared column name is kept),
                                  artifact_source (= noise window: source + start, factorised), *_match_corr = 1.0
The clean factor is the subject (not the 2-s segment): segments of one subject share a recording, so the
subject is the conservative cluster. For pli the 'window' is the simulated frequency.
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
    ap.add_argument("--widths", default="4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for task in ("ecg", "moa", "pli"):
        cols, ref = {}, None
        for w in (int(x) for x in a.widths.split(",")):
            for s in (int(x) for x in a.seeds.split(",")):
                f = a.runs_dir / f"emg_{task}_cb_base{w}_seed{s}" / "per_segment_metrics.csv.gz"
                with gzip.open(f, "rt") as fh:
                    df = pd.read_csv(fh, usecols=["segment_index", "subject", "noise_source", "noise_start", "target_snr_db", "CC"])
                if ref is None:
                    ref = df[["segment_index", "subject", "noise_source", "noise_start", "target_snr_db"]].copy()
                elif not (df[["subject", "noise_source", "noise_start"]].astype(str).to_numpy()
                          == ref[["subject", "noise_source", "noise_start"]].astype(str).to_numpy()).all():
                    raise SystemExit(f"segment order differs in {f}")
                cols[f"base{w}_seed{s}"] = df["CC"].to_numpy()
        pd.DataFrame(cols).to_csv(a.output_dir / f"emg_{task}_per_segment_cc.csv", index=False)
        win = ref["noise_source"].astype(str) + ":" + ref["noise_start"].astype(str)
        art_codes, _ = pd.factorize(win, sort=True)
        smap = pd.DataFrame({"segment": np.arange(len(ref)), "clean_eeg_source": ref["subject"].astype(np.int64),
                             "artifact_source": art_codes.astype(np.int64), "clean_match_corr": 1.0, "artifact_match_corr": 1.0,
                             "subject": ref["subject"], "noise_window": win, "target_snr_db": ref["target_snr_db"]})
        smap.to_csv(a.output_dir / f"emg_{task}_test_source_map.csv", index=False)
        print(f"emg_{task}: {len(ref)} segments, {ref['subject'].nunique()} subjects, {win.nunique()} noise windows, {len(cols)} runs")


if __name__ == "__main__":
    main()
