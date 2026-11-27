#!/usr/bin/env python3
"""Large-CNN recipe sensitivity : does tuning rescue the 8.46M-parameter EEGDenoiseNet CNN?

Reads runs/ecg/ecg_{task}_eegdncnn_seed{S}[_lr3e-4|_ep75] (engine summary + DeepFilter metrics) and the backbone
base6 runs (seeds 42-43, nv1) for reference. Output: ecg_large_cnn_controls.csv (one row per run) and
ecg_large_cnn_controls_summary.csv (mean per task x variant, with CC/SDR minus base6 of the same seeds).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

RX = re.compile(r"^ecg_(bw|em|ma)_(eegdncnn|cb_base6)_seed(4[23])(?:_(lr3e-4|ep75))?$")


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
        task, arch, seed, ctrl = m.groups()
        if arch == "cb_base6" and ctrl:
            continue
        s = json.loads((d / "summary.json").read_text())
        r = {"run": d.name, "task": task, "arch": arch, "seed": int(seed), "variant": ctrl or "default (lr 1e-3, 25 ep)",
             "best_epoch": s["best_epoch"], "epochs": len(s["history"]), "CC": s["test"]["CC"], "SDR": s["test"]["SDR"]}
        f = d / "deepfilter_metrics_summary.csv"
        if f.exists():
            t = pd.read_csv(f)
            t = t[(t["group"] == "all") & (t["input"] == "model")] if {"group", "input"} <= set(t.columns) else t.head(1)
            for k in ("SSD", "MAD", "PRD", "COS_SIM"):
                if f"{k}_mean" in t:
                    r[k] = float(t[f"{k}_mean"].iloc[0])
        rows.append(r)
    runs = pd.DataFrame(rows)
    runs.to_csv(a.output_dir / "ecg_large_cnn_controls.csv", index=False)
    ref = runs[runs.arch == "cb_base6"].set_index(["task", "seed"])[["CC", "SDR"]]
    big = runs[runs.arch == "eegdncnn"].copy()
    big["CC_minus_base6"] = big["CC"].to_numpy() - ref.reindex(pd.MultiIndex.from_frame(big[["task", "seed"]]))["CC"].to_numpy()
    big["SDR_minus_base6"] = big["SDR"].to_numpy() - ref.reindex(pd.MultiIndex.from_frame(big[["task", "seed"]]))["SDR"].to_numpy()
    num = [c for c in ("CC", "SDR", "SSD", "PRD", "COS_SIM", "CC_minus_base6", "SDR_minus_base6", "best_epoch") if c in big]
    summ = big.groupby(["task", "variant"])[num].mean().reset_index()
    summ.to_csv(a.output_dir / "ecg_large_cnn_controls_summary.csv", index=False)
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
