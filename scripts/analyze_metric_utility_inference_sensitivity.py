#!/usr/bin/env python3
"""Small-cluster inference sensitivity for the same-condition metric-utility association tests.

The primary association model is y_si = a_s + b x_si + e_si, fitted by within-subject demeaning,
with b tested by a CR1 cluster score sandwich against t_{G-1} (G subjects). Every slope is re-tested
with three alternative small-cluster methods, each corrected by BH-FDR across the same test family:

  1. CR2 (Bell-McCaffrey) variance with Satterthwaite degrees of freedom (Pustejovsky-Tipton).
  2. Restricted (b = 0) wild cluster bootstrap-t with Webb six-point weights, enumerating all 6^G
     weight vectors, so the p-value is exact for this bootstrap scheme.
  3. Two-stage subject slopes: one OLS slope per subject, then a two-sided one-sample t-test and an
     exact Wilcoxon signed-rank test across subjects.

With subject fixed effects absorbed and a single regressor, the CR2 adjustment acts on each subject's
centred predictor as the scalar c_s = (1 - L_s)^(-1/2), L_s = sum_i x_si^2 / D, so CR2 and its
Satterthwaite degrees of freedom have closed forms. --check-cr2 compares them with a brute-force
implementation on the full subject-dummy design.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
CHUNK = 500_000
METHODS = ["cr1", "cr2", "wcb_webb", "two_stage_t", "two_stage_wilcoxon"]
KEYS = ["classifier", "recipe", "metric"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--joined-rows",
        type=Path,
        required=True,
        help="metric-utility_metric_utility_joined_long_rows.csv from scripts/analyze_metric_utility.py.",
    )
    parser.add_argument(
        "--subject-intercept-tests",
        type=Path,
        default=None,
        help="Optional metric-utility_subject_intercept_metric_tests.csv; CR1 results are checked against it.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--check-cr2", action="store_true", help="Verify the closed-form CR2 against brute force.")
    return parser.parse_args()


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    q_sorted = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def webb_weight_chunks(n_clusters: int):
    """Yield every Webb weight vector over n_clusters in chunks (mixed-radix enumeration)."""
    radix = 6 ** np.arange(n_clusters)
    total = 6 ** n_clusters
    for start in range(0, total, CHUNK):
        k = np.arange(start, min(start + CHUNK, total))
        yield WEBB[(k[:, None] // radix) % 6]


def cluster_pieces(df: pd.DataFrame) -> dict[str, Any]:
    """Within-subject centring and the cluster-level sums every method needs."""
    x = df["fidelity_oriented_metric_value"].to_numpy(float)
    y = df["delta_accuracy_vs_noisy_noisy"].to_numpy(float)
    subj = df["subject"].to_numpy()
    xc = x - df.groupby("subject")["fidelity_oriented_metric_value"].transform("mean").to_numpy()
    yc = y - df.groupby("subject")["delta_accuracy_vs_noisy_noisy"].transform("mean").to_numpy()
    subjects = sorted(set(subj))
    S = np.array([np.sum(xc[subj == s] ** 2) for s in subjects])
    A = np.array([np.sum(xc[subj == s] * yc[subj == s]) for s in subjects])
    D = S.sum()
    beta = A.sum() / D
    return {"subjects": subjects, "S": S, "A": A, "D": D, "beta": beta, "u": A - beta * S, "n": len(x)}


def cr1_test(c: dict[str, Any]) -> tuple[float, float, float]:
    g = len(c["subjects"])
    se = np.sqrt(g / (g - 1) * np.sum(c["u"] ** 2) / c["D"] ** 2)
    t = c["beta"] / se
    return se, t, 2 * stats.t.sf(abs(t), df=g - 1)


def cr2_satterthwaite_test(c: dict[str, Any]) -> tuple[float, float, float, float]:
    S, D, u = c["S"], c["D"], c["u"]
    L = S / D
    c2 = 1.0 / (1.0 - L)
    se = np.sqrt(np.sum(c2 * u ** 2) / D ** 2)
    t = c["beta"] / se
    # Satterthwaite df under a working model of independent homoskedastic errors:
    # G_gh = (c_g c_h / D) (delta_gh L_g - L_g L_h); df = tr(G)^2 / tr(G^2).
    cvec = np.sqrt(c2)
    G = (np.outer(cvec, cvec) / D) * (np.diag(L) - np.outer(L, L))
    df = np.trace(G) ** 2 / np.trace(G @ G)
    return se, t, df, 2 * stats.t.sf(abs(t), df=df)


def wild_cluster_bootstrap(c: dict[str, Any], t_obs: float) -> float:
    """Restricted wild cluster bootstrap-t with CR1 studentisation over all 6^G weight vectors."""
    S, A, D = c["S"], c["A"], c["D"]
    g = len(S)
    count = 0
    for w in webb_weight_chunks(g):
        a_star = w * A
        b_star = a_star.sum(axis=1) / D
        u_star = a_star - b_star[:, None] * S
        se_star = np.sqrt(g / (g - 1) * np.sum(u_star ** 2, axis=1) / D ** 2)
        count += np.sum(np.abs(b_star / se_star) >= abs(t_obs) - 1e-12)
    return count / 6 ** g


def two_stage(c: dict[str, Any]) -> tuple[np.ndarray, float, float]:
    slopes = c["A"] / c["S"]
    t_p = stats.ttest_1samp(slopes, 0.0).pvalue
    w_p = stats.wilcoxon(slopes, alternative="two-sided", method="exact").pvalue
    return slopes, t_p, w_p


def pinv_sqrt(m: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    vals, vecs = np.linalg.eigh(m)
    inv = np.where(vals > tol, 1.0 / np.sqrt(np.clip(vals, tol, None)), 0.0)
    return (vecs * inv) @ vecs.T


def cr2_brute_force(df: pd.DataFrame) -> tuple[float, float, float]:
    """CR2 slope, SE, and Satterthwaite df from the full subject-dummy design matrix."""
    subj = df["subject"].to_numpy()
    subjects = sorted(set(subj))
    x = df["fidelity_oriented_metric_value"].to_numpy(float)
    y = df["delta_accuracy_vs_noisy_noisy"].to_numpy(float)
    X = np.column_stack([(subj == s).astype(float) for s in subjects] + [x])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    H = X @ XtX_inv @ X.T
    k = X.shape[1] - 1
    meat = np.zeros((X.shape[1], X.shape[1]))
    cols = []
    for s in subjects:
        g = subj == s
        adj = pinv_sqrt(np.eye(g.sum()) - H[np.ix_(g, g)])
        v = X[g].T @ adj @ e[g]
        meat += np.outer(v, v)
        p = np.zeros(len(y))
        p[g] = (adj @ X[g] @ XtX_inv)[:, k]
        cols.append(p)
    V = XtX_inv @ meat @ XtX_inv
    W = np.column_stack(cols)
    G = W.T @ (np.eye(len(y)) - H) @ W
    return b[k], np.sqrt(V[k, k]), np.trace(G) ** 2 / np.trace(G @ G)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joined = pd.read_csv(args.joined_rows)

    rows = []
    worst_cr2 = 0.0
    for (clf, recipe, metric), df in joined.groupby(KEYS, sort=True):
        c = cluster_pieces(df)
        se1, t1, p1 = cr1_test(c)
        se2, t2, df2, p2 = cr2_satterthwaite_test(c)
        p_wcb = wild_cluster_bootstrap(c, t1)
        slopes, p_ts_t, p_ts_w = two_stage(c)
        if args.check_cr2:
            b_bf, se_bf, df_bf = cr2_brute_force(df)
            rel = max(abs(c["beta"] - b_bf) / abs(b_bf), abs(se2 - se_bf) / se_bf, abs(df2 - df_bf) / df_bf)
            worst_cr2 = max(worst_cr2, rel)
        rows.append({
            "run_id": args.run_id,
            "classifier": clf,
            "recipe": recipe,
            "metric": metric,
            "n_observations": c["n"],
            "n_subjects": len(c["subjects"]),
            "slope_oriented": c["beta"],
            "cr1_se": se1, "cr1_t": t1, "cr1_df": len(c["subjects"]) - 1, "cr1_p": p1,
            "cr2_se": se2, "cr2_t": t2, "cr2_satterthwaite_df": df2, "cr2_p": p2,
            "max_subject_leverage_share": float(np.max(c["S"] / c["D"])),
            "wcb_webb_p": p_wcb,
            "wcb_webb_weight_vectors": 6 ** len(c["subjects"]),
            "two_stage_mean_subject_slope": float(np.mean(slopes)),
            "two_stage_subjects_positive": int(np.sum(slopes > 0)),
            "two_stage_t_p": p_ts_t,
            "two_stage_wilcoxon_p": p_ts_w,
        })
    out = pd.DataFrame(rows)
    for method in METHODS:
        out[f"{method}_q"] = bh_fdr(out[f"{method}_p"].to_numpy())
        out[f"{method}_sig"] = out[f"{method}_q"] < args.alpha

    checks: dict[str, Any] = {"run_id": args.run_id, "n_tests": len(out), "alpha": args.alpha}
    if args.check_cr2:
        checks["cr2_closed_form_max_relative_difference"] = worst_cr2
    if args.subject_intercept_tests is not None:
        ref = pd.read_csv(args.subject_intercept_tests)
        merged = out.merge(ref, on=KEYS, how="inner")
        checks.update({
            "cr1_rows_matched": len(merged),
            "cr1_max_abs_slope_diff": float((merged["slope_oriented"] - merged["subject_intercept_slope_oriented"]).abs().max()),
            "cr1_max_abs_se_diff": float((merged["cr1_se"] - merged["subject_intercept_cluster_se"]).abs().max()),
            "cr1_max_abs_p_diff": float((merged["cr1_p"] - merged["subject_intercept_p_two_sided"]).abs().max()),
            "cr1_max_abs_q_diff": float((merged["cr1_q"] - merged["bh_fdr_q_subject_intercept"]).abs().max()),
        })

    sig_cols = [f"{method}_sig" for method in METHODS]
    counts = out.groupby(["classifier", "recipe"])[sig_cols].sum().reset_index()
    checks["significant_tests"] = {col: int(out[col].sum()) for col in sig_cols}

    out.to_csv(args.output_dir / "metric-utility-inference_sensitivity_tests.csv", index=False)
    counts.to_csv(args.output_dir / "metric-utility-inference_significant_counts.csv", index=False)
    (args.output_dir / "metric-utility-inference_summary.json").write_text(
        json.dumps(checks, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(checks, indent=2, sort_keys=True))
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
