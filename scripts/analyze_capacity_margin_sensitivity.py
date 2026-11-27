#!/usr/bin/env python3
"""Sensitivity of adjacent-width practical-equivalence classifications to the equivalence margin.

For every adjacent-width comparison (base2->4, 4->6, 6->8, 8->16) in each reconstruction setting:

  - the oriented increment (positive = larger width better) and its 95% interval:
      EEGDenoiseNet: paired t over matched training seeds, all five metrics;
      Mixed-1M CC: paired t over matched training seeds;
      BCI IV-2a/2b: subject-bootstrap intervals from scripts/analyze_bci_capacity_sensitivity.py;
  - the critical margin m* = max(|CI low|, |CI high|): the comparison is practically equivalent for any
    symmetric margin larger than m*, so readers can apply their own tolerance;
  - the classification at 0.5x, 1x, and 2x the selected margin;
  - the selected margin as a percentage of the total base2->base16 gain and as a multiple of the
    between-seed SD at base16.

Synthetic inputs are run tables written by scripts/collect_run_summaries.py. Width is read from the
"base<N>" token in run_dir/output_dir and the EEGDenoiseNet artifact from the data path.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SELECTED = {"CC": 0.005, "T_RRMSE": 0.005, "S_RRMSE": 0.005, "SDR": 0.10, "RMSE": None}
HIGHER_BETTER = {"CC", "SDR"}
PAIRS = [(2, 4), (4, 6), (6, 8), (8, 16)]
SCALES = [0.5, 1.0, 2.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eegdenoisenet-runs", type=Path, required=True, help="collect_run_summaries.py CSV.")
    parser.add_argument("--eegdenoisenet-seeds", default="42,43,44,45,46")
    parser.add_argument("--mixed1m-runs", type=Path, default=None, help="collect_run_summaries.py CSV.")
    parser.add_argument("--mixed1m-seeds", default="42,43,44")
    parser.add_argument(
        "--bci-capacity",
        type=Path,
        default=None,
        help="capacity_zero-shot_subject_capacity_rows.csv from scripts/analyze_bci_capacity_sensitivity.py.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args()


def parse_seeds(raw: str) -> set[int]:
    return {int(part) for part in raw.replace(",", " ").split()}


def classify(lo: float, hi: float, margin: float) -> str:
    if -margin < lo and hi < margin:
        return "formal_practical_equivalence"
    if lo > 0:
        return "positive_gain_not_equivalent"
    if hi < 0:
        return "detected_decrease_not_equivalent"
    return "inconclusive"


def run_width(row: pd.Series) -> int | None:
    match = re.search(r"base(\d+)", f"{row['run_dir']} {row['output_dir']}")
    return int(match.group(1)) if match else None


def load_runs(path: Path, seeds: set[int]) -> pd.DataFrame:
    runs = pd.read_csv(path)
    runs["base"] = runs.apply(run_width, axis=1)
    runs = runs[runs["seed"].isin(seeds) & runs["base"].notna()].copy()
    runs["base"] = runs["base"].astype(int)
    for metric in SELECTED:
        runs[metric] = runs[f"test_{metric}"]
    return runs


def eegdenoisenet_artifact(data: str) -> str:
    text = str(data).lower()
    if "eog" in text and "emg" not in text:
        return "eog"
    if "emg" in text and "eog" not in text:
        return "emg"
    raise ValueError(f"Cannot infer EEGDenoiseNet artifact from data path: {data}")


def seed_rows(df: pd.DataFrame, setting: str, metrics: list[str]) -> list[dict]:
    if df.duplicated(["seed", "base"]).any():
        raise ValueError(f"{setting}: more than one run per seed and width.")
    rows = []
    for metric in metrics:
        sign = 1.0 if metric in HIGHER_BETTER else -1.0
        wide = df.pivot(index="seed", columns="base", values=metric) * sign
        seed_sd16 = float(wide[16].std(ddof=1))
        total = float((wide[16] - wide[2]).mean())
        for lo_w, hi_w in PAIRS:
            d = (wide[hi_w] - wide[lo_w]).dropna()
            n = len(d)
            half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
            rows.append(dict(setting=setting, metric=metric, comparison=f"base{lo_w}_to_base{hi_w}",
                             n_units=n, unit="matched training seeds", increment=d.mean(),
                             ci_low=d.mean() - half, ci_high=d.mean() + half,
                             total_gain_base2_to_base16=total, between_seed_sd_base16=seed_sd16))
    return rows


def bci_rows(bci: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for (dataset, metric), g in bci.groupby(["dataset", "metric"]):
        g = g.set_index("comparison")
        total = sum(g.loc[f"base{a}_to_base{b}", "mean_incremental_improvement"] for a, b in PAIRS)
        for lo_w, hi_w in PAIRS:
            r = g.loc[f"base{lo_w}_to_base{hi_w}"]
            rows.append(dict(setting=dataset.replace("BCI_IV", "BCI IV-"), metric=metric,
                             comparison=f"base{lo_w}_to_base{hi_w}", n_units=int(r["n_subjects"]),
                             unit="subjects (bootstrap)", increment=r["mean_incremental_improvement"],
                             ci_low=r["ci95_low_subject_bootstrap"], ci_high=r["ci95_high_subject_bootstrap"],
                             total_gain_base2_to_base16=total, between_seed_sd_base16=np.nan))
    return rows


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    eegdn = load_runs(args.eegdenoisenet_runs, parse_seeds(args.eegdenoisenet_seeds))
    eegdn["artifact"] = eegdn["data"].map(eegdenoisenet_artifact)
    for artifact in ["eog", "emg"]:
        rows += seed_rows(eegdn[eegdn.artifact == artifact], f"EEGDenoiseNet {artifact.upper()}", list(SELECTED))
    if args.mixed1m_runs is not None:
        rows += seed_rows(load_runs(args.mixed1m_runs, parse_seeds(args.mixed1m_seeds)), "Mixed-1M", ["CC"])
    if args.bci_capacity is not None:
        rows += bci_rows(pd.read_csv(args.bci_capacity))

    out = pd.DataFrame(rows)
    out.insert(0, "run_id", args.run_id)
    out["critical_margin_m_star"] = np.maximum(out["ci_low"].abs(), out["ci_high"].abs())
    out["selected_margin"] = out["metric"].map(SELECTED)
    out["selected_margin_pct_of_total_gain"] = 100 * out["selected_margin"] / out["total_gain_base2_to_base16"]
    out["selected_margin_over_seed_sd"] = out["selected_margin"] / out["between_seed_sd_base16"]
    for s in SCALES:
        out[f"class_{s}x_margin"] = [
            classify(lo, hi, m * s) if pd.notna(m) else "" for lo, hi, m in
            zip(out["ci_low"], out["ci_high"], out["selected_margin"])]
    out.to_csv(args.output_dir / "capacity_margin_sensitivity.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["setting", "metric", "comparison", "increment", "ci_low", "ci_high", "critical_margin_m_star",
            "class_0.5x_margin", "class_1.0x_margin", "class_2.0x_margin"]
    print(out[out.metric != "RMSE"][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
