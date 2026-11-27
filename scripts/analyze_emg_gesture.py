#!/usr/bin/env python3
"""EMG downstream statistics : gesture recognition, F-EMG family and H3b.

Effect per subject = mean over denoiser seeds of accuracy(denoised/denoised) - accuracy(input/input), for
each input state (clean, snr-10, snr0, snr10), classifier and width; positive = denoising helps.
Unit-level statistics as in analyze_ecg_downstream.unit_stats (t-test primary p, Wilcoxon, 10,000-resample
bootstrap CI, MDE, LOO, PI). Families (each BH-FDR, Holm as sensitivity):
  F-EMG primary: TD_LDA x {clean, snr-10, snr0, snr10} x {base6, base16} = 8 tests;
  secondary: TD_SVM (same 8); exploratory: widths 2, 4, 8.
H3b supported if, at both base6 and base16, the snr-10 TD_LDA effect is BH-supported > 0 and the clean
effect is <= 0 (BH-supported negative, or point estimate <= 0).
Outputs: emg_gesture_effects.csv, emg_gesture_h3b.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_ecg_downstream import bh, holm, unit_stats  # noqa: E402

STATES = ["clean", "snr-10", "snr0", "snr10"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261125)
    df = pd.read_csv(a.rows)
    rows = []
    for clf in sorted(df.classifier.unique()):
        for st in STATES:
            d0 = df[(df.classifier == clf) & (df.input_state == st)]
            if d0.empty:
                continue
            base = d0[d0.condition == "input"].set_index("subject")["accuracy"]
            for w in sorted(d0.width.dropna().unique()):
                den = d0[d0.width == w].groupby("subject")["accuracy"].mean()
                d = (den - base.reindex(den.index)).to_numpy()
                fam = ("F-EMG primary" if clf == "TD_LDA" else f"secondary {clf}") if int(w) in (6, 16) else "exploratory width sweep"
                rows.append({"classifier": clf, "input_state": st, "width": int(w), "family": fam,
                             "acc_input_mean": float(base.mean()), "acc_denoised_mean": float(den.mean()),
                             **unit_stats(d, rng)})
    out = pd.DataFrame(rows)
    out["q_bh"] = np.nan; out["p_holm"] = np.nan
    for fam, g in out.groupby(["family", "classifier"]):
        out.loc[g.index, "q_bh"] = bh(g["p_t"].to_numpy())
        out.loc[g.index, "p_holm"] = holm(g["p_t"].to_numpy())
    out["bh_supported"] = out["q_bh"] < 0.05
    out.to_csv(a.out_dir / "emg_gesture_effects.csv", index=False)
    if "TD_LDA" not in set(df.classifier):  # e.g. CNN1D-only rows; H3b is defined on TD_LDA only
        print(out[["classifier", "input_state", "width", "effect", "ci_boot_low", "ci_boot_high", "p_t", "q_bh"]].to_string(index=False))
        return
    ok, ev = True, {}
    for w in (6, 16):
        p = out[(out.family == "F-EMG primary") & (out.width == w)].set_index("input_state")
        if not {"snr-10", "clean"} <= set(p.index):
            ok = False; continue
        low = bool(p.loc["snr-10", "bh_supported"] and p.loc["snr-10", "effect"] > 0)
        clean = bool(p.loc["clean", "effect"] <= 0 or (p.loc["clean", "bh_supported"] and p.loc["clean", "effect"] < 0))
        ev[f"base{w}"] = {"snr-10_helps": low, "clean_not_helped": clean,
                          "snr-10_effect": float(p.loc["snr-10", "effect"]), "clean_effect": float(p.loc["clean", "effect"])}
        ok &= low and clean
    pd.DataFrame([{"hypothesis": "H3b", "rule": "at base6 and base16: snr-10 TD_LDA effect BH-supported > 0 and clean effect <= 0",
                   "evidence": str(ev), "supported": ok}]).to_csv(a.out_dir / "emg_gesture_h3b.csv", index=False)
    print(out[out.family == "F-EMG primary"][["input_state", "width", "effect", "ci_boot_low", "ci_boot_high", "p_t", "q_bh"]].to_string(index=False))
    print("H3b supported:", ok, ev)


if __name__ == "__main__":
    main()
