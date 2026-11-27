#!/usr/bin/env python3
"""ECG downstream statistics .

Effect = denoised/denoised minus raw/raw, oriented so that NEGATIVE = degradation (error endpoints are
sign-flipped). Denoiser checkpoints (seeds 42-44) are averaged within unit first.
Unit-level endpoints (records): downstream R-peak F1, downstream beat accuracy, downstream SDNN/RMSSD absolute error
(MIT-BIH DS2, n=22), B4 composite delineation MAE (QTDB, n=14): two-sided one-sample t-test (primary p),
exact/auto Wilcoxon (sensitivity), 10,000-resample unit bootstrap CI, t-interval, MDE (80 % power),
leave-one-unit-out range, 95 % prediction interval; MIT-BIH also without record 202.
Pooled endpoints: PTB-XL macro AUROC (probabilities averaged over checkpoints; 10,000-resample patient
bootstrap), CinC 2017 challenge F1 (mean over checkpoints of F1 difference; 10,000-resample recording
bootstrap); p = two-sided bootstrap p.
Family F-ECG (primary, BH-FDR; Holm as sensitivity): 7 endpoints x base6/base16 = 14 tests.
Exploratory family: same endpoints x base2/4/8 (own BH-FDR). Secondary endpoints: descriptive.
Outputs: ecg_downstream_effects.csv, ecg_downstream_h3a.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RNG_SEED = 20261124
B = 10_000
PTB_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    adj = np.maximum.accumulate((n - np.arange(n)) * p[o])
    out = np.empty(n); out[o] = np.minimum(adj, 1)
    return out


def unit_stats(d: np.ndarray, rng: np.random.Generator) -> dict:
    d = d[np.isfinite(d)]
    n = len(d); m = d.mean(); sd = d.std(ddof=1); se = sd / np.sqrt(n)
    tq = stats.t.ppf(0.975, n - 1)
    boot = d[rng.integers(0, n, size=(B, n))].mean(1)
    try:
        w_p = stats.wilcoxon(d, method="auto").pvalue if np.any(d != 0) else 1.0
    except ValueError:
        w_p = np.nan
    loo = np.array([np.delete(d, i).mean() for i in range(n)])
    loo_p = np.array([stats.ttest_1samp(np.delete(d, i), 0).pvalue for i in range(n)])
    mde = (stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) * se
    return {"n_units": n, "effect": m, "sd_units": sd, "p_t": stats.ttest_1samp(d, 0).pvalue, "p_wilcoxon": w_p,
            "ci_boot_low": np.percentile(boot, 2.5), "ci_boot_high": np.percentile(boot, 97.5),
            "ci_t_low": m - tq * se, "ci_t_high": m + tq * se, "mde_80": mde,
            "loo_effect_min": loo.min(), "loo_effect_max": loo.max(), "loo_p_max": loo_p.max(),
            "pi95_low": m - tq * sd * np.sqrt(1 + 1 / n), "pi95_high": m + tq * sd * np.sqrt(1 + 1 / n),
            "std_effect": m / sd if sd > 0 else np.nan}


def per_unit_diff(df: pd.DataFrame, unit: str, col: str, width: int, sign: float) -> pd.Series:
    raw = df[df.condition == "raw"].set_index(unit)[col]
    den = df[df.width == width].groupby(unit)[col].mean()
    return sign * (den - raw.reindex(den.index))


def boot_p(boot: np.ndarray) -> float:
    return float(min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mitbih", type=Path, required=True)
    ap.add_argument("--qtdb", type=Path, required=True)
    ap.add_argument("--ptbxl", type=Path, required=True)
    ap.add_argument("--cinc", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    mit = pd.read_csv(a.mitbih); mit = mit[mit.split == "DS2"]
    qt = pd.read_csv(a.qtdb)
    ptb = pd.read_csv(a.ptbxl)
    cinc = pd.read_csv(a.cinc)
    unit_eps = [("E6a_rpeak_F1", mit, "record", "f1", +1, "rhythm"),
                ("E6c_beat_accuracy", mit, "record", "beat_acc", +1, "morphology"),
                ("E6b_SDNN_abs_error", mit, "record", "sdnn_abs_err", -1, "rhythm-secondary"),
                ("E6b_RMSSD_abs_error", mit, "record", "rmssd_abs_err", -1, "rhythm-secondary"),
                ("B4_delineation_composite_MAE", qt, "record", "composite_mae_ms", -1, "morphology")]
    secondary = [("B4_delineation_composite3_MAE_posthoc", qt, "record", "composite3_mae_ms", -1),
                 ("E6b_SDNN_abs_error_NN_reference", mit, "record", "nn_sdnn_abs_err", -1),
                 ("E6b_RMSSD_abs_error_NN_reference", mit, "record", "nn_rmssd_abs_err", -1)] + \
                [(f"B4_{k}_MAE", qt, "record", f"{k}_mae_ms", -1) for k in ("P_on", "QRS_on", "QRS_off", "T_off")]
    rows = []
    widths = sorted(int(w) for w in mit.width.dropna().unique())
    for w in widths:
        for name, df, unit, col, sign, group in unit_eps:
            d = per_unit_diff(df, unit, col, w, sign)
            rows.append({"endpoint": name, "group": group, "width": w, "unit": unit, "kind": "unit",
                         **unit_stats(d.to_numpy(), rng), "p_primary": None})
            if df is mit:
                d2 = d.drop(index=202, errors="ignore")
                r2 = unit_stats(d2.to_numpy(), rng)
                rows[-1].update({"excl202_effect": r2["effect"], "excl202_p_t": r2["p_t"]})
        for name, df, unit, col, sign in secondary:
            d = per_unit_diff(df, unit, col, w, sign)
            rows.append({"endpoint": name, "group": "secondary", "width": w, "unit": unit, "kind": "unit",
                         **unit_stats(d.to_numpy(), rng)})
        # PTB-XL macro AUROC, patient bootstrap
        from sklearn.metrics import roc_auc_score
        raw = ptb[ptb.condition == "raw"].set_index("ecg_id")
        den = ptb[ptb.width == w].groupby("ecg_id")[[f"p_{c}" for c in PTB_CLASSES]].mean().reindex(raw.index)
        Yt = raw[[f"y_{c}" for c in PTB_CLASSES]].to_numpy()
        Pr, Pd = raw[[f"p_{c}" for c in PTB_CLASSES]].to_numpy(), den.to_numpy()
        pid = raw["patient_id"].to_numpy()
        upid, inv = np.unique(pid, return_inverse=True)
        groups = [np.flatnonzero(inv == g) for g in range(len(upid))]

        def macro(y, p):
            return np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(5) if 0 < y[:, k].sum() < len(y)])
        eff = macro(Yt, Pd) - macro(Yt, Pr)
        bs = np.empty(B)
        for b in range(B):
            idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            bs[b] = macro(Yt[idx], Pd[idx]) - macro(Yt[idx], Pr[idx])
        rows.append({"endpoint": "PTBXL_macro_AUROC", "group": "morphology", "width": w, "unit": "patient",
                     "kind": "pooled", "n_units": len(upid), "effect": eff, "ci_boot_low": np.percentile(bs, 2.5),
                     "ci_boot_high": np.percentile(bs, 97.5), "p_boot": boot_p(bs)})
        # CinC 2017 challenge F1, recording bootstrap (v3 labels; orig labels as secondary)
        for lab, grp in [("v3", "rhythm"), ("orig", "secondary")]:
            rawc = cinc[cinc.condition == "raw"].set_index("record")
            seeds = sorted(cinc[cinc.width == w].seed.dropna().unique())
            y = rawc[f"label_{lab}"].to_numpy(); pr = rawc[f"pred_{lab}"].to_numpy()
            pds = [cinc[(cinc.width == w) & (cinc.seed == s)].set_index("record").reindex(rawc.index)[f"pred_{lab}"].to_numpy()
                   for s in seeds]

            def cf1(yy, pp):
                f = []
                for c in "NAO":
                    tp = np.sum((yy == c) & (pp == c)); den_ = np.sum(yy == c) + np.sum(pp == c)
                    f.append(2 * tp / den_ if den_ else np.nan)
                return np.nanmean(f)
            eff = np.mean([cf1(y, p) for p in pds]) - cf1(y, pr)
            bs = np.empty(B)
            for b in range(B):
                idx = rng.integers(0, len(y), len(y))
                bs[b] = np.mean([cf1(y[idx], p[idx]) for p in pds]) - cf1(y[idx], pr[idx])
            rows.append({"endpoint": f"CinC2017_challenge_F1_{lab}", "group": grp, "width": w, "unit": "recording",
                         "kind": "pooled", "n_units": len(y), "effect": eff, "ci_boot_low": np.percentile(bs, 2.5),
                         "ci_boot_high": np.percentile(bs, 97.5), "p_boot": boot_p(bs)})
    out = pd.DataFrame(rows)
    out["p_primary"] = np.where(out["kind"] == "unit", out.get("p_t"), out.get("p_boot"))
    primary_eps = ["E6a_rpeak_F1", "E6c_beat_accuracy", "B4_delineation_composite_MAE", "PTBXL_macro_AUROC",
                   "CinC2017_challenge_F1_v3", "E6b_SDNN_abs_error", "E6b_RMSSD_abs_error"]
    fam = out["endpoint"].isin(primary_eps) & out["width"].isin([6, 16])
    out["family"] = np.where(fam, "F-ECG primary", np.where(out["endpoint"].isin(primary_eps), "exploratory width sweep", "secondary"))
    for f in out["family"].unique():
        m = out["family"] == f
        out.loc[m, "q_bh"] = bh(out.loc[m, "p_primary"].to_numpy())
        out.loc[m, "p_holm"] = holm(out.loc[m, "p_primary"].to_numpy())
    out["bh_supported"] = out["q_bh"] < 0.05
    out.to_csv(a.out_dir / "ecg_downstream_effects.csv", index=False)
    p16 = out[(out.family == "F-ECG primary") & (out.width == 16)].set_index("endpoint")
    morph = ["B4_delineation_composite_MAE", "PTBXL_macro_AUROC", "E6c_beat_accuracy"]
    rhythm = ["E6a_rpeak_F1", "CinC2017_challenge_F1_v3"]
    deg = lambda e: bool(p16.loc[e, "bh_supported"] and p16.loc[e, "effect"] < 0)
    h3a = any(deg(e) for e in morph) and not any(deg(e) for e in rhythm)
    pd.DataFrame([{"hypothesis": "H3a", "rule": "base16: >=1 morphology endpoint BH-FDR-supported degradation and no rhythm endpoint",
                   "morphology_degraded": {e: deg(e) for e in morph}, "rhythm_degraded": {e: deg(e) for e in rhythm},
                   "supported": h3a}]).to_csv(a.out_dir / "ecg_downstream_h3a.csv", index=False)
    show = ["endpoint", "width", "n_units", "effect", "ci_boot_low", "ci_boot_high", "p_primary", "q_bh", "bh_supported"]
    print(out[out.family == "F-ECG primary"][show].to_string(index=False))
    print("H3a supported:", h3a)


if __name__ == "__main__":
    main()
