#!/usr/bin/env python3
"""EMG (NinaPro DB2) capacity analysis .

Reads runs/emg/emg_{task}_cb_base{W}_seed{S}/{summary.json, per_segment_metrics.csv.gz}.
Writes to --output-dir:
  emg_runs_table.csv one row per run: shared test metrics (engine), SNR_IMP_dB and sEMG metrics
                             (RMSE_emg, PRD, ARV_RMSE, MF_RMSE; means over test segments), params
  emg_capacity_summary.csv mean/SD per task x width
  emg_capacity_adjacent.csv every consecutive width pair, paired t over shared seeds (>= 3); primary flag
                             for CC base6->8 and base8->16; classification with the margins for
                             CC/T_RRMSE/S_RRMSE/SDR; for the sEMG feature errors (no margin) the CI is
                             reported and "improves" = CI of the error reduction wholly > 0
  emg_hypotheses.csv H1c by the rule
Interval: same paired-t computation as analyze_ecg_capacity.paired (oriented, larger width better = +).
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
from scripts.analyze_capacity_margin_sensitivity import classify  # noqa: E402
from analyze_ecg_capacity import MARGINS  # noqa: E402

TASKS = ["ecg", "moa", "pli"]
HIGHER = {"CC", "SDR", "SNR_IMP_dB"}
SEG = ["SNR_IMP_dB", "RMSE_emg", "PRD", "ARV_RMSE", "MF_RMSE"]
NAME_RE = re.compile(r"^emg_(ecg|moa|pli)_cb_base(\d+)_seed(\d+)$")
PRIMARY = [(6, 8), (8, 16)]


def load_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(runs_dir.iterdir()):
        m = NAME_RE.match(d.name)
        if not m or not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        row = {"run": d.name, "task": m.group(1), "base": int(m.group(2)), "seed": int(m.group(3)),
               "params": s["trainable_parameters"], "best_epoch": s["best_epoch"], "epochs": len(s["history"])}
        for k in ["CC", "RMSE", "T_RRMSE", "S_RRMSE", "SDR"]:
            row[k] = s["test"][k]
        ps = d / "per_segment_metrics.csv.gz"
        if ps.exists():
            with gzip.open(ps, "rt") as fh:
                seg = pd.read_csv(fh, usecols=SEG)
            for k in SEG:
                row[k] = float(seg[k].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def paired(g: pd.DataFrame, metric: str, lo: int, hi: int, seeds: list[int]) -> dict:
    from scipy import stats
    sign = 1.0 if metric in HIGHER else -1.0
    wide = g[g.seed.isin(seeds)].pivot(index="seed", columns="base", values=metric) * sign
    if lo not in wide.columns or hi not in wide.columns:  # robustness: < 3 shared seeds (e.g. a failed run)
        return {"n_units": 0, "increment": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    d = (wide[hi] - wide[lo]).dropna()
    n = len(d)
    if n < 3:
        return {"n_units": n, "increment": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return {"n_units": n, "increment": d.mean(), "ci_low": d.mean() - half, "ci_high": d.mean() + half}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    out = a.output_dir; out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.runs_dir)
    runs.to_csv(out / "emg_runs_table.csv", index=False)
    metrics = ["CC", "T_RRMSE", "S_RRMSE", "SDR"] + [k for k in SEG if k in runs.columns]
    summ = runs.groupby(["task", "base"])[metrics + ["params"]].agg(["mean", "std", "count"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.reset_index().to_csv(out / "emg_capacity_summary.csv", index=False)
    rows = []
    for task in TASKS:
        g = runs[runs.task == task]
        ws = sorted(g.base.unique())
        for lo, hi in zip(ws[:-1], ws[1:]):
            seeds = sorted(set(g[g.base == lo].seed) & set(g[g.base == hi].seed))
            for metric in metrics:
                r = paired(g, metric, lo, hi, seeds)
                row = {"task": task, "metric": metric, "comparison": f"base{lo}_to_base{hi}", "lo": lo, "hi": hi,
                       "seeds": ";".join(map(str, seeds)), "primary": metric == "CC" and (lo, hi) in PRIMARY, **r}
                if np.isfinite(r["ci_low"]):
                    row["m_star"] = max(abs(r["ci_low"]), abs(r["ci_high"]))
                    if metric in MARGINS:
                        row["class"] = classify(r["ci_low"], r["ci_high"], MARGINS[metric])
                    else:
                        row["class"] = ("improves" if r["ci_low"] > 0 else "worsens" if r["ci_high"] < 0 else "no_detected_change")
                rows.append(row)
        # base8 -> base16 is not consecutive once base10/12 exist; add it explicitly (primary)
        seeds = sorted(set(g[g.base == 8].seed) & set(g[g.base == 16].seed))
        for metric in metrics:
            r = paired(g, metric, 8, 16, seeds)
            row = {"task": task, "metric": metric, "comparison": "base8_to_base16", "lo": 8, "hi": 16,
                   "seeds": ";".join(map(str, seeds)), "primary": metric == "CC", **r}
            if np.isfinite(r["ci_low"]):
                row["m_star"] = max(abs(r["ci_low"]), abs(r["ci_high"]))
                row["class"] = (classify(r["ci_low"], r["ci_high"], MARGINS[metric]) if metric in MARGINS else
                                "improves" if r["ci_low"] > 0 else "worsens" if r["ci_high"] < 0 else "no_detected_change")
            rows.append(row)
    adj = pd.DataFrame(rows).drop_duplicates(subset=["task", "metric", "comparison"], keep="last")
    adj.to_csv(out / "emg_capacity_adjacent.csv", index=False)

    # H1c ( rule)
    ev, wave_sat, feat_more = {}, 0, False
    for task in TASKS:
        r816 = adj[(adj.task == task) & (adj.comparison == "base8_to_base16")].set_index("metric")
        if r816.empty or "class" not in r816.columns:
            continue
        sat = all(r816.loc[m, "class"] in ("formal_practical_equivalence", "detected_decrease_not_equivalent",
                                           "detected_decrease_equivalent") for m in ("CC", "SDR") if m in r816.index)
        feat = any(r816.loc[m, "class"] == "improves" for m in ("ARV_RMSE", "MF_RMSE") if m in r816.index)
        s = runs[runs.task == task].groupby("base")[[c for c in ("CC", "ARV_RMSE", "MF_RMSE") if c in runs.columns]].mean()
        diverge = bool(s["CC"].idxmax() != s["ARV_RMSE"].idxmin() or s["CC"].idxmax() != s["MF_RMSE"].idxmin()) if "ARV_RMSE" in s else False
        ev[task] = {"waveform_saturated_8_16": bool(sat), "feature_improves_8_16": bool(feat),
                    "argmax_CC": int(s["CC"].idxmax()), "argmin_ARV": int(s["ARV_RMSE"].idxmin()) if "ARV_RMSE" in s else None,
                    "argmin_MF": int(s["MF_RMSE"].idxmin()) if "MF_RMSE" in s else None}
        wave_sat += sat
        feat_more |= bool(sat and (feat or diverge))
    pd.DataFrame([{"hypothesis": "H1c", "rule": "waveform CC/SDR saturated at 8->16 in >=2/3 tasks AND (feature error still "
                   "improves at 8->16 or best widths for ARV/MF differ from CC) in one of them",
                   "evidence": json.dumps(ev), "supported": bool(wave_sat >= 2 and feat_more)}]).to_csv(out / "emg_hypotheses.csv", index=False)
    print(adj[adj.primary][["task", "comparison", "increment", "ci_low", "ci_high", "class"]].to_string(index=False))
    print(json.dumps(ev, indent=1))


if __name__ == "__main__":
    main()
