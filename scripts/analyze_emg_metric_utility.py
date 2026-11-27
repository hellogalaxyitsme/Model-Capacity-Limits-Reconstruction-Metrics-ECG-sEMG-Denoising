#!/usr/bin/env python3
"""metric-utility for EMG : within-subject metric-utility slopes on DB2 gesture recognition.

Same estimator as the ECG same-condition analysis (analyze_ecg_metric_utility.py; functions imported unchanged from the shared
analyze_metric_utility_inference_sensitivity.py): y = accuracy(denoised) - accuracy(contaminated input) for the same
subject and input state; x = reconstruction metric of the denoised output against the unmodified recording, oriented
so higher = better (ARV_RMSE, MF_RMSE, PRD sign-flipped). Model y = a_subject + b x + e; observations = every
mixed denoiser (5 widths x 3 seeds, subject-disjoint fold) per subject; clusters = subjects (n = 40).
Tests per classifier: input state {snr-10, snr0, snr10} x metric {CC, SDR, ARV_RMSE, MF_RMSE} = 12; CR1/t_{G-1}
(primary), CR2/Satterthwaite, MC Webb wild cluster bootstrap (99,999 draws), two-stage t/Wilcoxon, each with its own
BH-FDR within the classifier family. TD_LDA is primary, TD_SVM secondary.
Inputs: --acc merged emg_gesture_per_subject.csv (all widths); --recon merged reconstruction rows.
Outputs: emg_metric_utility_tests.csv, emg_metric_utility_summary.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_ecg_metric_utility import wcb_mc  # noqa: E402
from analyze_metric_utility_inference_sensitivity import (bh_fdr, cluster_pieces, cr1_test,  # noqa: E402
                                                          cr2_satterthwaite_test, two_stage)

METRICS = {"CC": 1, "SDR": 1, "ARV_RMSE": -1, "MF_RMSE": -1}
STATES = ["snr-10", "snr0", "snr10"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", type=Path, required=True)
    ap.add_argument("--recon", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261125)
    acc = pd.read_csv(a.acc)
    rec = pd.read_csv(a.recon)
    rows = []
    for clf in ("TD_LDA", "TD_SVM"):
        A = acc[acc.classifier == clf]
        base = A[A.condition == "input"].set_index(["subject", "input_state"])["accuracy"]
        den = A[A.condition != "input"].merge(rec[rec.condition != "input"], on=["subject", "input_state", "condition"],
                                              suffixes=("", "_rec"))
        den["delta"] = den["accuracy"].to_numpy() - base.reindex(pd.MultiIndex.from_frame(den[["subject", "input_state"]])).to_numpy()
        for st in STATES:
            g = den[den.input_state == st]
            for metric, sign in METRICS.items():
                d = pd.DataFrame({"subject": g["subject"].astype(str).to_numpy(),
                                  "fidelity_oriented_metric_value": sign * g[metric].to_numpy(),
                                  "delta_accuracy_vs_noisy_noisy": g["delta"].to_numpy()}).dropna()
                if d.empty:
                    continue
                c = cluster_pieces(d)
                row = {"classifier": clf, "input_state": st, "metric": metric, "n_observations": c["n"],
                       "n_subjects": len(c["subjects"]), "slope_oriented": c["beta"]}
                if np.allclose(c["u"], 0) or c["D"] <= 0:
                    rows.append({**row, "cr1_p": 1.0, "cr2_p": 1.0, "wcb_webb_mc_p": 1.0, "two_stage_t_p": 1.0,
                                 "two_stage_wilcoxon_p": 1.0, "note": "degenerate"})
                    continue
                se1, t1, p1 = cr1_test(c)
                se2, t2, df2, p2 = cr2_satterthwaite_test(c)
                slopes, p_ts_t, p_ts_w = two_stage(c)
                sd_x = float(np.sqrt(c["D"] / max(c["n"] - len(c["subjects"]), 1)))
                rows.append({**row, "slope_per_within_sd": c["beta"] * sd_x, "cr1_se": se1, "cr1_t": t1,
                             "cr1_df": len(c["subjects"]) - 1, "cr1_p": p1, "cr2_se": se2, "cr2_satterthwaite_df": df2,
                             "cr2_p": p2, "wcb_webb_mc_p": wcb_mc(c, t1, rng), "two_stage_mean_subject_slope": float(np.mean(slopes)),
                             "two_stage_subjects_positive": int(np.sum(slopes > 0)), "two_stage_t_p": p_ts_t,
                             "two_stage_wilcoxon_p": p_ts_w, "note": ""})
    out = pd.DataFrame(rows)
    for clf, g in out.groupby("classifier"):
        for m in ["cr1", "cr2", "wcb_webb_mc", "two_stage_t", "two_stage_wilcoxon"]:
            out.loc[g.index, f"{m}_q"] = bh_fdr(g[f"{m}_p"].to_numpy())
    for m in ["cr1", "cr2", "wcb_webb_mc", "two_stage_t", "two_stage_wilcoxon"]:
        out[f"{m}_sig"] = out[f"{m}_q"] < 0.05
    out.to_csv(a.out_dir / "emg_metric_utility_tests.csv", index=False)
    s = out.groupby("classifier")[[c for c in out.columns if c.endswith("_sig")]].sum().reset_index()
    s["n_tests"] = out.groupby("classifier").size().to_numpy()
    s.to_csv(a.out_dir / "emg_metric_utility_summary.csv", index=False)
    print(out[["classifier", "input_state", "metric", "slope_oriented", "cr1_p", "cr1_q", "wcb_webb_mc_q"]].to_string(index=False))


if __name__ == "__main__":
    main()
