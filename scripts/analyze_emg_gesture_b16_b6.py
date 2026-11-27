#!/usr/bin/env python3
"""DB2 gesture: paired base16 - base6 contrast .

Per subject: mean accuracy over denoiser seeds at base16 minus the same at base6, per input state and classifier.
unit_stats as in analyze_ecg_downstream (t-test p, bootstrap CI); BH within classifier (exploratory).
Output: emg_gesture_b16_vs_b6_posthoc.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_ecg_downstream import bh, unit_stats  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(20261125)
    df = pd.read_csv(a.rows)
    rows = []
    for (clf, st), g in df[df.width.notna()].groupby(["classifier", "input_state"]):
        p = g.groupby(["subject", "width"])["accuracy"].mean().unstack()
        if 6 not in p or 16 not in p:
            continue
        d = (p[16] - p[6]).dropna().to_numpy()
        rows.append({"classifier": clf, "input_state": st, "contrast": "base16-base6", "label": "post hoc (DB2)",
                     "acc_b6_mean": float(p[6].mean()), "acc_b16_mean": float(p[16].mean()), **unit_stats(d, rng)})
    out = pd.DataFrame(rows)
    out["q_bh"] = np.nan
    for _, g in out.groupby("classifier"):
        out.loc[g.index, "q_bh"] = bh(g["p_t"].to_numpy())
    out.to_csv(a.out_dir / "emg_gesture_b16_vs_b6_posthoc.csv", index=False)
    print(out[["classifier", "input_state", "acc_b6_mean", "acc_b16_mean", "effect", "ci_boot_low", "ci_boot_high", "p_t", "q_bh"]].to_string(index=False))


if __name__ == "__main__":
    main()
