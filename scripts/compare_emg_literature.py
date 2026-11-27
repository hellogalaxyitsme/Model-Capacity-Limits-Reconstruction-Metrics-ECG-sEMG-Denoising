#!/usr/bin/env python3
"""EMG literature table : our runs vs TrustEMG-Net's published single-contaminant results.

Ours: per task (ecg/moa/pli) x model (backbone widths, baseline baselines), mean over seeds of the per-segment means of
SNR_IMP_dB, RMSE_emg (reported x1e-2), PRD, ARV_RMSE (x1e-3) and MF_RMSE, all test SNRs pooled (2/-2/-6/-10/-14 dB),
i.e. the same aggregation as a single-type column of TrustEMG-Net Table VI. Published rows:
data/literature/emg_trustemg_published_results.csv (Tables III and VI, verbatim).
Comparability (stated in the 'comparability' column): approximately protocol-matched only. Differences: TrustEMG-Net
uses 4-fold subject CV (we use its fold with test subjects 31-40), its MOA test noise also includes Machado et al.
channels 9-12, its clean test set has 3,180 segments (ours 3,610), and its metric aggregation is not fully specified.
Output: emg_literature_comparison.csv
"""

from __future__ import annotations

import argparse
import gzip
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["SNR_IMP_dB", "RMSE_emg", "PRD", "ARV_RMSE", "MF_RMSE"]


def collect(runs_dir: Path, rx: re.Pattern, label) -> list[dict]:
    rows = []
    if not runs_dir.exists():
        return rows
    for d in sorted(runs_dir.iterdir()):
        m = rx.match(d.name)
        f = d / "per_segment_metrics.csv.gz"
        if not m or not f.exists():
            continue
        with gzip.open(f, "rt") as fh:
            s = pd.read_csv(fh, usecols=COLS)
        rows.append({"task": m.group(1), "model": label(m), "seed": int(m.group(m.lastindex)), **{k: float(s[k].mean()) for k in COLS}})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, required=True, help="runs/emg")
    ap.add_argument("--e5-dir", type=Path, help="runs/emg_e5")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    rows = collect(a.runs_dir, re.compile(r"^emg_(ecg|moa|pli)_cb_base(\d+)_seed(\d+)$"), lambda m: f"backbone base{m.group(2)}")
    if a.e5_dir:
        rows += collect(a.e5_dir, re.compile(r"^emg_(ecg|moa|pli)_([a-z]+\d*)_seed(\d+)$"), lambda m: f"{m.group(2)} (controlled)")
    ours = pd.DataFrame(rows)
    g = ours.groupby(["task", "model"])
    t = g[COLS].mean().reset_index()
    t["n_seeds"] = g.size().to_numpy()
    t["RMSE_x1e-2"], t["ARV_RMSE_x1e-3"], t["MF_RMSE_Hz"], t["source"] = t.RMSE_emg * 100, t.ARV_RMSE * 1000, t.MF_RMSE, "this study"
    t["comparability"] = "ours: test subjects 31-40, NSTDB-only MOA test noise"
    lit = pd.read_csv(ROOT / "data" / "literature" / "emg_trustemg_published_results.csv")
    lit["comparability"] = "published (approximately protocol-matched; see header)"
    keep = ["source", "model", "task", "SNR_IMP_dB", "RMSE_x1e-2", "PRD", "ARV_RMSE_x1e-3", "MF_RMSE_Hz", "comparability"]
    out = pd.concat([t[keep + ["n_seeds"]], lit[keep + ["params", "note"]]], ignore_index=True).sort_values(["task", "source", "model"])
    out.to_csv(a.output_dir / "emg_literature_comparison.csv", index=False)
    print(out[keep[:-1]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
