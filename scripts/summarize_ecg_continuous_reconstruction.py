#!/usr/bin/env python3
"""Reconstruction quality of the continuous mixed-noise downstream denoisers .

Reads runs/ecg_b1a/ecg_cont_cb_base{W}_seed{S}/{summary.json, deepfilter_metrics_summary.csv}: engine test metrics on
the 14 QTDB test records (continuous windows, test-noise halves, mixed bw/em/ma) and DeepFilter metrics.
Outputs: ecg_b1a_reconstruction_runs.csv (one row per run) and ecg_b1a_reconstruction_summary.csv (mean/SD per width).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

RX = re.compile(r"^ecg_cont_cb_base(\d+)_seed(\d+)$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted(a.runs_dir.iterdir()):
        m = RX.match(d.name)
        if not m or not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        r = {"run": d.name, "base": int(m.group(1)), "seed": int(m.group(2)), "params": s["trainable_parameters"],
             "best_epoch": s["best_epoch"], "n_test_windows": s["test"].get("n_samples"),
             **{k: s["test"][k] for k in ("CC", "T_RRMSE", "S_RRMSE", "SDR", "RMSE")}}
        f = d / "deepfilter_metrics_summary.csv"
        if f.exists():
            t = pd.read_csv(f)
            t = t[(t["group"] == "all") & (t["input"] == "model")] if {"group", "input"} <= set(t.columns) else t.head(1)
            for k in ("SSD", "MAD", "PRD", "COS_SIM"):
                if f"{k}_mean" in t:
                    r[k] = float(t[f"{k}_mean"].iloc[0])
        rows.append(r)
    runs = pd.DataFrame(rows)
    runs.to_csv(a.output_dir / "ecg_b1a_reconstruction_runs.csv", index=False)
    num = [c for c in runs.columns if c not in ("run", "base", "seed")]
    s = runs.groupby("base")[num].agg(["mean", "std", "count"])
    s.columns = [f"{m}_{k}" for m, k in s.columns]
    s.reset_index().to_csv(a.output_dir / "ecg_b1a_reconstruction_summary.csv", index=False)
    print(runs.groupby("base")[["CC", "SDR"] + [k for k in ("SSD", "PRD") if k in runs]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
