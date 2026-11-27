#!/usr/bin/env python3
"""Summarize DeScoD-ECG (1-shot and 10-shot, published recipe) vs matched nv1 backbones across BW, EM, and MA.

Reads runs/ecg/ecg_{bw,em,ma}_{descod,cb_base{4,6,8,16},dflanld,eegdncnn}_seed{42,43,44}/summary.json
and deepfilter_metrics_summary*.csv. Writes ecg_descod_all_tasks_summary.csv to --output-dir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ("bw", "em", "ma")
SEEDS = (42, 43, 44)
METRICS = ("CC", "T_RRMSE", "S_RRMSE", "SDR", "SNR_IMP_dB", "SSD", "MAD", "PRD", "COS_SIM")


def load_cb_or_baseline(run_dir: Path) -> dict | None:
    sf = run_dir / "summary.json"
    if not sf.exists():
        return None
    s = json.loads(sf.read_text())
    row = {"params": s.get("trainable_parameters", np.nan)}
    for k in ("CC", "T_RRMSE", "S_RRMSE", "SDR"):
        row[k] = float(s["test"][k])
    dfm = run_dir / "deepfilter_metrics_summary.csv"
    if dfm.exists():
        t = pd.read_csv(dfm)
        r = t[(t["group"] == "all") & (t["input"] == "model")].iloc[0]
        for k in ("SSD", "MAD", "PRD", "COS_SIM"):
            row[k] = float(r[f"{k}_mean"])
    ps = run_dir / "per_segment_metrics.csv.gz"
    if ps.exists():
        seg = pd.read_csv(ps, usecols=["SNR_IMP_dB"])
        row["SNR_IMP_dB"] = float(seg["SNR_IMP_dB"].mean())
    return row


def load_descod(run_dir: Path, shot: str) -> dict | None:
    sf = run_dir / "summary.json"
    if not sf.exists():
        return None
    s = json.loads(sf.read_text())
    m = s.get("test_by_shots", {}).get(shot)
    if m is None:
        return None
    row = {"params": s.get("trainable_parameters", np.nan)}
    for k in METRICS:
        if k in m:
            row[k] = float(m[k])
    return row


def aggregate(task: str, label: str, model_tag: str, seed_rows: list[dict]) -> dict:
    df = pd.DataFrame(seed_rows)
    out = {
        "task": task,
        "model": label,
        "tag": model_tag,
        "n_seeds": len(df),
        "params": int(df["params"].iloc[0]) if "params" in df and pd.notna(df["params"].iloc[0]) else np.nan,
    }
    for k in METRICS:
        if k in df:
            out[f"{k}_mean"] = float(df[k].mean())
            out[f"{k}_sd"] = float(df[k].std(ddof=1)) if len(df) > 1 else np.nan
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for task in TASKS:
        specs = [
            ("backbone base4 (nv1, matched)", "cb_base4"),
            ("backbone base6 (nv1, matched)", "cb_base6"),
            ("backbone base8 (nv1, matched)", "cb_base8"),
            ("backbone base16 (nv1, matched)", "cb_base16"),
            ("DeepFilter LANLD (controlled)", "dflanld"),
            ("EEGDN complex CNN (controlled)", "eegdncnn"),
        ]
        for label, tag in specs:
            srows = []
            for seed in SEEDS:
                r = load_cb_or_baseline(args.runs_dir / f"ecg_{task}_{tag}_seed{seed}")
                if r is not None:
                    srows.append(r)
            if srows:
                rows.append(aggregate(task, label, tag, srows))

        for shot in ("1", "10"):
            srows = []
            for seed in SEEDS:
                r = load_descod(args.runs_dir / f"ecg_{task}_descod_seed{seed}", shot)
                if r is not None:
                    srows.append(r)
            if srows:
                rows.append(
                    aggregate(
                        task,
                        f"DeScoD-ECG {shot}-shot (published recipe)",
                        f"descod_{shot}shot",
                        srows,
                    )
                )

    out_df = pd.DataFrame(rows)
    out_csv = args.output_dir / "ecg_descod_all_tasks_summary.csv"
    out_df.to_csv(out_csv, index=False)
    cols = [c for c in ("task", "model", "n_seeds", "params", "CC_mean", "SDR_mean", "SSD_mean", "PRD_mean") if c in out_df]
    print(out_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
