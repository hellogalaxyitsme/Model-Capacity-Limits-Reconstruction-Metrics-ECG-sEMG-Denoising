#!/usr/bin/env python3
"""same-condition / H4 statistics : within-record metric-utility slopes.

Rows from evaluate_ecg_metric_utility.py. For each dataset endpoint (QTDB delineation MAE, MIT-BIH
R-peak F1) x noise type x reconstruction metric: y = utility change of the denoised output versus the
contaminated input (same record, noise, contamination seed), oriented so higher = better (MAE change
sign-flipped); x = reconstruction metric of the denoised output, oriented so higher = better (T_RRMSE,
S_RRMSE sign-flipped). Model y = a_record + b x + e (within-record demeaning), observations = 15 continuous mixed-noise
checkpoints x 3 contamination seeds per record.
Inference, as in shared (functions imported unchanged from analyze_metric_utility_inference_sensitivity.py):
CR1 with t_{G-1} (primary); CR2/Satterthwaite; two-stage record slopes (t and exact Wilcoxon); each
method with its own BH-FDR over the 30-test family. Deviation: the shared wild cluster bootstrap enumerates
all 6^G Webb weight vectors, infeasible for G = 14 / 22, so here it uses 99,999 random Webb draws (seed
20261124), p = (1 + #{|t*| >= |t|}) / (1 + draws).
H4 supported if CR1 BH-FDR-supported slopes exist for some metric x endpoint x noise combinations and
not others. Output: b6_metric_utility_tests.csv, b6_h4.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_metric_utility_inference_sensitivity import (WEBB, bh_fdr, cluster_pieces, cr1_test,  # noqa: E402
                                                          cr2_satterthwaite_test, two_stage)

METRICS = {"CC": 1, "T_RRMSE": -1, "S_RRMSE": -1, "SDR": 1, "SNR_IMP_dB": 1}
ENDPOINT_SIGN = {"composite_mae_ms": -1, "rpeak_f1": 1}
DRAWS = 99_999


def wcb_mc(c: dict, t_obs: float, rng: np.random.Generator) -> float:
    S, A, D = c["S"], c["A"], c["D"]
    g = len(S)
    count, done = 0, 0
    while done < DRAWS:
        m = min(20_000, DRAWS - done)
        w = WEBB[rng.integers(0, 6, size=(m, g))]
        a_star = w * A
        b_star = a_star.sum(axis=1) / D
        u_star = a_star - b_star[:, None] * S
        se_star = np.sqrt(g / (g - 1) * np.sum(u_star ** 2, axis=1) / D ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            count += int(np.sum(np.abs(b_star / se_star) >= abs(t_obs) - 1e-12))
        done += m
    return (1 + count) / (1 + DRAWS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261124)
    df = pd.read_csv(a.rows)
    key = ["dataset", "record", "noise", "cseed"]
    base = df[df.condition == "noisy"].set_index(key)["endpoint_value"]
    den = df[df.condition != "noisy"].copy()
    den["delta"] = den["endpoint_value"].to_numpy() - base.reindex(pd.MultiIndex.from_frame(den[key])).to_numpy()
    rows = []
    for (ds, ep, noise), g in den.groupby(["dataset", "endpoint", "noise"]):
        for metric, msign in METRICS.items():
            d = pd.DataFrame({"subject": g["record"].astype(str).to_numpy(),
                              "fidelity_oriented_metric_value": msign * g[metric].to_numpy(),
                              "delta_accuracy_vs_noisy_noisy": ENDPOINT_SIGN[ep] * g["delta"].to_numpy()}).dropna()
            c = cluster_pieces(d)
            if np.allclose(c["u"], 0) or c["D"] <= 0:
                rows.append({"dataset": ds, "endpoint": ep, "noise": noise, "metric": metric, "n_observations": c["n"],
                             "n_records": len(c["subjects"]), "slope_oriented": c["beta"], "cr1_p": 1.0, "cr2_p": 1.0,
                             "wcb_webb_mc_p": 1.0, "two_stage_t_p": 1.0, "two_stage_wilcoxon_p": 1.0, "note": "degenerate"})
                continue
            se1, t1, p1 = cr1_test(c)
            se2, t2, df2, p2 = cr2_satterthwaite_test(c)
            slopes, p_ts_t, p_ts_w = two_stage(c)
            sd_x = float(np.sqrt(c["D"] / max(c["n"] - len(c["subjects"]), 1)))
            rows.append({"dataset": ds, "endpoint": ep, "noise": noise, "metric": metric, "n_observations": c["n"],
                         "n_records": len(c["subjects"]), "slope_oriented": c["beta"],
                         "slope_per_within_sd": c["beta"] * sd_x,
                         "cr1_se": se1, "cr1_t": t1, "cr1_df": len(c["subjects"]) - 1, "cr1_p": p1,
                         "cr2_se": se2, "cr2_satterthwaite_df": df2, "cr2_p": p2,
                         "wcb_webb_mc_p": wcb_mc(c, t1, rng),
                         "two_stage_mean_record_slope": float(np.mean(slopes)),
                         "two_stage_records_positive": int(np.sum(slopes > 0)),
                         "two_stage_t_p": p_ts_t, "two_stage_wilcoxon_p": p_ts_w, "note": ""})
    out = pd.DataFrame(rows)
    for m in ["cr1", "cr2", "wcb_webb_mc", "two_stage_t", "two_stage_wilcoxon"]:
        out[f"{m}_q"] = bh_fdr(out[f"{m}_p"].to_numpy())
        out[f"{m}_sig"] = out[f"{m}_q"] < 0.05
    out.to_csv(a.out_dir / "b6_metric_utility_tests.csv", index=False)
    n_sig, n = int(out["cr1_sig"].sum()), len(out)
    h4 = pd.DataFrame([{"hypothesis": "H4", "rule": "CR1 BH-FDR-supported slopes for some, not all, metric x endpoint x noise",
                        "n_tests": n, "n_supported_cr1": n_sig,
                        **{f"n_supported_{m}": int(out[f"{m}_sig"].sum()) for m in ["cr2", "wcb_webb_mc", "two_stage_t", "two_stage_wilcoxon"]},
                        "supported": bool(0 < n_sig < n)}])
    h4.to_csv(a.out_dir / "b6_h4.csv", index=False)
    print(out[["dataset", "noise", "metric", "slope_oriented", "cr1_p", "cr1_q", "cr2_q", "wcb_webb_mc_q"]].to_string(index=False))
    print(h4.to_string(index=False))


if __name__ == "__main__":
    main()
