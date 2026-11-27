#!/usr/bin/env python3
"""Width-fixed-effects decomposition of sEMG within-subject metric-utility slopes.

Tests whether the +10 dB metric-utility sign reversal on NinaPro DB2 (TD_LDA, TD_SVM)
persists after removing width fixed effects (pure within-width checkpoint variation)
versus between-width variation, using CR1 cluster-robust SEs, Monte Carlo Webb wild
cluster bootstrap (99,999 draws), and Benjamini-Hochberg FDR within each classifier.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_metric_utility_inference_sensitivity import bh_fdr  # noqa: E402

METRICS = {"CC": 1, "SDR": 1, "ARV_RMSE": -1, "MF_RMSE": -1}
STATES = ["snr-10", "snr0", "snr10"]
WEBB6 = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def cr1_and_wcb(subjects: np.ndarray, x_dm: np.ndarray, y_dm: np.ndarray, k_fe: int, rng: np.random.Generator, n_boot: int = 99999):
    """CR1 cluster-robust test and Webb wild cluster bootstrap for demeaned regression."""
    N = len(x_dm)
    uniq, inv = np.unique(subjects, return_inverse=True)
    G = len(uniq)
    D = float(np.sum(x_dm ** 2))
    if D <= 1e-20:
        return dict(beta=np.nan, sd_x=0.0, slope_per_sd=np.nan, cr1_se=np.nan, cr1_t=0.0, cr1_p=1.0, wcb_p=1.0)
    beta = float(np.sum(x_dm * y_dm) / D)
    resid = y_dm - beta * x_dm
    u = np.bincount(inv, weights=x_dm * resid, minlength=G)
    dof_corr = (G / (G - 1)) * ((N - 1) / max(N - k_fe - 1, 1))
    se = float(np.sqrt(dof_corr * np.sum(u ** 2) / (D ** 2)))
    t_obs = beta / se if se > 0 else 0.0
    p_cr1 = float(2 * stats.t.sf(abs(t_obs), df=G - 1))
    sd_x = float(np.sqrt(D / max(N - k_fe, 1)))

    # Restricted wild cluster bootstrap (H0: beta = 0 -> e0 = y_dm)
    u0 = np.bincount(inv, weights=x_dm * y_dm, minlength=G)
    # Draw Webb-6 weights in batches for speed
    exceed = 0
    batch = 5000
    rem = n_boot
    while rem > 0:
        b = min(batch, rem)
        w = WEBB6[rng.integers(0, 6, size=(b, G))]
        num = w @ u0  # (b,)
        # Under H0, cluster score for draw b is w_g * u0_g - (beta*_b) * S_g, where S_g = sum_{i in g} x_dm_i^2
        S_g = np.bincount(inv, weights=x_dm ** 2, minlength=G)
        beta_b = num / D
        u_b = w * u0[None, :] - beta_b[:, None] * S_g[None, :]
        se_b = np.sqrt(dof_corr * np.sum(u_b ** 2, axis=1) / (D ** 2))
        t_b = np.where(se_b > 0, beta_b / se_b, 0.0)
        exceed += int(np.sum(np.abs(t_b) >= abs(t_obs)))
        rem -= b
    p_wcb = float((exceed + 1) / (n_boot + 1))
    return dict(beta=beta, sd_x=sd_x, slope_per_sd=beta * sd_x, cr1_se=se, cr1_t=t_obs, cr1_p=p_cr1, wcb_p=p_wcb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", type=Path, required=True)
    ap.add_argument("--recon", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=99999)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)

    acc = pd.read_csv(a.acc)
    rec = pd.read_csv(a.recon)
    rows = []

    for clf in ("TD_LDA", "TD_SVM"):
        A = acc[acc.classifier == clf]
        base = A[A.condition == "input"].set_index(["subject", "input_state"])["accuracy"]
        den = A[A.condition != "input"].merge(rec[rec.condition != "input"], on=["subject", "input_state", "condition"], suffixes=("", "_rec"))
        den["delta"] = den["accuracy"].to_numpy() - base.reindex(pd.MultiIndex.from_frame(den[["subject", "input_state"]])).to_numpy()
        for st in STATES:
            g = den[den.input_state == st].copy()
            G = g["subject"].nunique()
            W = g["width"].nunique()
            for metric, sign in METRICS.items():
                g["x"] = sign * g[metric]
                # 1. Within-width two-way FE (subject + width FE; balanced panel exact demeaning)
                x_sw = (g["x"] - g.groupby("subject")["x"].transform("mean")
                        - g.groupby("width")["x"].transform("mean") + g["x"].mean()).to_numpy()
                y_sw = (g["delta"] - g.groupby("subject")["delta"].transform("mean")
                        - g.groupby("width")["delta"].transform("mean") + g["delta"].mean()).to_numpy()
                res_wfe = cr1_and_wcb(g["subject"].astype(str).to_numpy(), x_sw, y_sw, k_fe=G + W - 1, rng=rng, n_boot=a.n_boot)

                # 2. Between-width (subject-width means demeaned by subject)
                gw = g.groupby(["subject", "width"], as_index=False)[["x", "delta"]].mean()
                x_bw = (gw["x"] - gw.groupby("subject")["x"].transform("mean")).to_numpy()
                y_bw = (gw["delta"] - gw.groupby("subject")["delta"].transform("mean")).to_numpy()
                res_bw = cr1_and_wcb(gw["subject"].astype(str).to_numpy(), x_bw, y_bw, k_fe=G, rng=rng, n_boot=a.n_boot)

                for spec, res, n_obs in [("within_width_FE", res_wfe, len(g)), ("between_width", res_bw, len(gw))]:
                    t_crit = float(stats.t.ppf(0.975, df=G - 1))
                    ci_lo = (res["beta"] - t_crit * res["cr1_se"]) * res["sd_x"]
                    ci_hi = (res["beta"] + t_crit * res["cr1_se"]) * res["sd_x"]
                    rows.append({
                        "classifier": clf, "input_state": st, "metric": metric, "specification": spec,
                        "n_observations": n_obs, "n_subjects": G,
                        "slope_oriented": res["beta"], "sd_x": res["sd_x"],
                        "slope_per_sd": res["slope_per_sd"], "ci95_lo_per_sd": ci_lo, "ci95_hi_per_sd": ci_hi,
                        "cr1_se": res["cr1_se"], "cr1_t": res["cr1_t"], "cr1_p": res["cr1_p"], "wcb_p": res["wcb_p"],
                    })

    out = pd.DataFrame(rows)
    for (clf, spec), idx in out.groupby(["classifier", "specification"]).groups.items():
        out.loc[idx, "cr1_q"] = bh_fdr(out.loc[idx, "cr1_p"].to_numpy())
        out.loc[idx, "wcb_q"] = bh_fdr(out.loc[idx, "wcb_p"].to_numpy())
    out["cr1_sig"] = out["cr1_q"] < 0.05
    out["wcb_sig"] = out["wcb_q"] < 0.05
    out.to_csv(a.out_dir / "emg_metric_utility_width_fe.csv", index=False)
    print(out[out.specification == "within_width_FE"][["classifier", "input_state", "metric", "slope_per_sd", "cr1_t", "cr1_q", "wcb_q"]].to_string(index=False))


if __name__ == "__main__":
    main()
