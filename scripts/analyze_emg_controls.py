#!/usr/bin/env python3
"""EMG gap-fix analyses . The pre-registered analyze_emg_capacity.py is unchanged.

Outputs (--output-dir):
  emg_convergence.csv every capacity/ run: best epoch and the shared tail-convergence flag (best val SDR within
                               max(0.10 dB, tail SD) of the mean from epoch floor(0.8E) on)
  emg_ctrl_75ep.csv each 75-epoch run vs its matched 25-epoch run (delta CC/SDR/SNRimp/MF_RMSE)
  emg_ctrl_75ep_contrasts.csv per task, base16-base6 and base16-base4 (CC, SDR, MF_RMSE) at 25 vs 75 epochs,
                               seeds 42-43; 'sign_preserved' as in the ECG optimization-control criterion
  emg_ceiling_contrasts.csv paired-t contrasts 16->24, 24->32, 16->32, 8->32 (seeds 42-44), margins
  emg_e5_baselines.csv mean/SD per task x architecture (shared + sEMG metrics), with backbone base4/6/16
                               (seeds 42-44) for reference
  emg_capacity_by_snr.csv item 9: mean per task x width x test SNR (CC, SDR, SNR_IMP_dB, ARV_RMSE, MF_RMSE)
  emg_capacity_by_snr_contrasts.csv paired-t (over shared seeds) of 4->16, 6->16, 8->16 per task x SNR x metric
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from analyze_emg_capacity import HIGHER, SEG, load_runs, paired  # noqa: E402
from analyze_ecg_capacity import MARGINS, converged  # noqa: E402
from scripts.analyze_capacity_margin_sensitivity import classify  # noqa: E402

TASKS = ["ecg", "moa", "pli"]
SNR_METRICS = ["CC", "SDR", "SNR_IMP_dB", "ARV_RMSE", "MF_RMSE"]


def history(run: Path) -> list[dict]:
    return json.loads((run / "summary.json").read_text())["history"]


def seg_means(run: Path, cols: list[str]) -> dict:
    with gzip.open(run / "per_segment_metrics.csv.gz", "rt") as fh:
        s = pd.read_csv(fh, usecols=cols)
    return {k: float(s[k].mean()) for k in cols}


def contrast_row(g: pd.DataFrame, metric: str, lo: int, hi: int, seeds: list[int]) -> dict:
    r = paired(g, metric, lo, hi, seeds)
    row = {"metric": metric, "comparison": f"base{lo}_to_base{hi}", "seeds": ";".join(map(str, seeds)), **r}
    if np.isfinite(r["ci_low"]):
        row["class"] = (classify(r["ci_low"], r["ci_high"], MARGINS[metric]) if metric in MARGINS else
                        "improves" if r["ci_low"] > 0 else "worsens" if r["ci_high"] < 0 else "no_detected_change")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, required=True, help="runs/emg (capacity + )")
    ap.add_argument("--ctrl-dir", type=Path, help="runs/emg_ctrl")
    ap.add_argument("--e5-dir", type=Path, help="runs/emg_e5")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    out = a.output_dir; out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.runs_dir)
    runs["converged"] = [converged(history(a.runs_dir / r)) for r in runs.run]
    runs[["run", "task", "base", "seed", "best_epoch", "epochs", "converged"]].to_csv(out / "emg_convergence.csv", index=False)
    metrics = ["CC", "T_RRMSE", "S_RRMSE", "SDR"] + [k for k in SEG if k in runs.columns]

    # 75-epoch control
    if a.ctrl_dir and a.ctrl_dir.exists():
        rx = re.compile(r"^emg_(ecg|moa|pli)_cb_base(\d+)_seed(\d+)_ep75$")
        rows = []
        for d in sorted(a.ctrl_dir.iterdir()):
            m = rx.match(d.name)
            if not m or not (d / "summary.json").exists():
                continue
            task, base, seed = m.group(1), int(m.group(2)), int(m.group(3))
            s = json.loads((d / "summary.json").read_text())
            r = {"run": d.name, "task": task, "base": base, "seed": seed, "CC": s["test"]["CC"], "SDR": s["test"]["SDR"],
                 "best_epoch": s["best_epoch"], "epochs": len(s["history"]), "converged": converged(s["history"])}
            if (d / "per_segment_metrics.csv.gz").exists():
                r.update(seg_means(d, ["SNR_IMP_dB", "MF_RMSE", "ARV_RMSE"]))
            ref = runs[(runs.task == task) & (runs.base == base) & (runs.seed == seed)]
            if not ref.empty:
                ref = ref.iloc[0]
                for k in ("CC", "SDR", "SNR_IMP_dB", "MF_RMSE", "ARV_RMSE"):
                    if k in r and k in ref:
                        r[f"{k}_25ep"], r[f"delta_{k}"] = ref[k], r[k] - ref[k]
                r["converged_25ep"] = ref["converged"]
            rows.append(r)
        c = pd.DataFrame(rows)
        c.to_csv(out / "emg_ctrl_75ep.csv", index=False)
        crow = []
        for task in TASKS:
            for seed in (42, 43):
                c75 = c[(c.task == task) & (c.seed == seed)].set_index("base")
                c25 = runs[(runs.task == task) & (runs.seed == seed)].set_index("base")
                for lo in (4, 6):
                    if {lo, 16} <= set(c75.index) and {lo, 16} <= set(c25.index):
                        for k in ("CC", "SDR", "MF_RMSE"):
                            if k not in c75 or k not in c25:
                                continue
                            d25, d75 = c25.loc[16, k] - c25.loc[lo, k], c75.loc[16, k] - c75.loc[lo, k]
                            crow.append({"task": task, "seed": seed, "contrast": f"base16-base{lo}", "metric": k,
                                         "diff_25ep": d25, "diff_75ep": d75, "sign_preserved": bool(np.sign(d25) == np.sign(d75))})
        pd.DataFrame(crow).to_csv(out / "emg_ctrl_75ep_contrasts.csv", index=False)

    # ceiling contrasts
    rows = []
    for task in TASKS:
        g = runs[runs.task == task]
        for lo, hi in ((16, 24), (24, 32), (16, 32), (8, 32)):
            if not {lo, hi} <= set(g.base):
                continue
            seeds = sorted(set(g[g.base == lo].seed) & set(g[g.base == hi].seed))
            for metric in metrics:
                rows.append({"task": task, **contrast_row(g, metric, lo, hi, seeds)})
    pd.DataFrame(rows).to_csv(out / "emg_ceiling_contrasts.csv", index=False)

    # baseline baselines
    if a.e5_dir and a.e5_dir.exists():
        rx = re.compile(r"^emg_(ecg|moa|pli)_([a-z]+\d*)_seed(\d+)$")
        rows = []
        for d in sorted(a.e5_dir.iterdir()):
            m = rx.match(d.name)
            if not m or not (d / "summary.json").exists():
                continue
            s = json.loads((d / "summary.json").read_text())
            r = {"task": m.group(1), "arch": m.group(2), "seed": int(m.group(3)), "params": s["trainable_parameters"],
                 **{k: s["test"][k] for k in ("CC", "T_RRMSE", "S_RRMSE", "SDR")}}
            if (d / "per_segment_metrics.csv.gz").exists():
                r.update(seg_means(d, SEG))
            rows.append(r)
        ref = runs[runs.base.isin([4, 6, 16]) & runs.seed.isin([42, 43, 44])].assign(arch=lambda x: "cb_base" + x.base.astype(str))
        e5 = pd.concat([pd.DataFrame(rows), ref[["task", "arch", "seed", "params"] + metrics]], ignore_index=True)
        t = e5.groupby(["task", "arch"])[metrics + ["params"]].agg(["mean", "std", "count"])
        t.columns = [f"{m}_{s}" for m, s in t.columns]
        t.reset_index().to_csv(out / "emg_e5_baselines.csv", index=False)

    # item 9: capacity by test SNR
    rows = []
    for r in runs.itertuples():
        with gzip.open(a.runs_dir / r.run / "per_segment_metrics.csv.gz", "rt") as fh:
            s = pd.read_csv(fh, usecols=["target_snr_db"] + SNR_METRICS)
        for snr, gg in s.groupby("target_snr_db"):
            rows.append({"task": r.task, "base": r.base, "seed": r.seed, "snr_db": int(snr), **{k: float(gg[k].mean()) for k in SNR_METRICS}})
    bys = pd.DataFrame(rows)
    summ = bys.groupby(["task", "base", "snr_db"])[SNR_METRICS].agg(["mean", "std", "count"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.reset_index().to_csv(out / "emg_capacity_by_snr.csv", index=False)
    rows = []
    for (task, snr), g in bys.groupby(["task", "snr_db"]):
        for lo in (4, 6, 8):
            seeds = sorted(set(g[g.base == lo].seed) & set(g[g.base == 16].seed))
            for metric in SNR_METRICS:
                rows.append({"task": task, "snr_db": snr, **contrast_row(g, metric, lo, 16, seeds)})
    pd.DataFrame(rows).to_csv(out / "emg_capacity_by_snr_contrasts.csv", index=False)
    print("convergence (share converged):", runs.groupby("base")["converged"].mean().round(2).to_dict())
    print(pd.DataFrame(rows).query("metric == 'SDR' and comparison == 'base6_to_base16'")[["task", "snr_db", "increment", "ci_low", "ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
