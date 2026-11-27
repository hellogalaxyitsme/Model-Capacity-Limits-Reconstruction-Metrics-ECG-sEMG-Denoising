#!/usr/bin/env python3
"""PTB-XL neural-classifier family .

Same estimator as the frozen deterministic PTB-XL endpoint in analyze_ecg_downstream.py: effect = macro
AUROC(denoised/denoised) - macro AUROC(raw/raw) on fold 10, probabilities averaged over the 3 runs of each
condition (classifier seeds for raw; paired classifier/denoiser seeds for denoised), 10,000-resample
patient bootstrap (seed 20261124), two-sided bootstrap p; BH-FDR over the widths tested. Per-seed
effects (classifier seed s vs raw seed s) are reported descriptively with a t-interval over seeds.
Output: ecg_ptbxl_neural_effects.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
B = 10_000


def macro(y, p):
    return np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(5) if 0 < y[:, k].sum() < len(y)])


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261124)
    df = pd.read_csv(a.probs)
    pc = [f"p_{c}" for c in CLASSES]
    raw_all = df[df.condition == "raw"]
    raw = raw_all.groupby("ecg_id")[pc].mean()
    meta = raw_all.drop_duplicates("ecg_id").set_index("ecg_id").reindex(raw.index)
    Y = meta[[f"y_{c}" for c in CLASSES]].to_numpy()
    upid, inv = np.unique(meta["patient_id"].to_numpy(), return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(upid))]
    rows = []
    for w in sorted(df.width.dropna().unique()):
        den = df[df.width == w].groupby("ecg_id")[pc].mean().reindex(raw.index)
        Pr, Pd = raw.to_numpy(), den.to_numpy()
        eff = macro(Y, Pd) - macro(Y, Pr)
        bs = np.empty(B)
        for b in range(B):
            idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            bs[b] = macro(Y[idx], Pd[idx]) - macro(Y[idx], Pr[idx])
        per_seed = []
        for s in sorted(df[df.width == w].clf_seed.unique()):
            r = raw_all[raw_all.clf_seed == s].set_index("ecg_id").reindex(raw.index)[pc].to_numpy()
            d = df[(df.width == w) & (df.clf_seed == s)].set_index("ecg_id").reindex(raw.index)[pc].to_numpy()
            per_seed.append(macro(Y, d) - macro(Y, r))
        ps = np.array(per_seed); n = len(ps)
        half = stats.t.ppf(0.975, n - 1) * ps.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append({"endpoint": "PTBXL_macro_AUROC_xresnet1d101", "width": int(w), "unit": "patient", "n_units": len(upid),
                     "auroc_raw": macro(Y, Pr), "auroc_denoised": macro(Y, Pd), "effect": eff,
                     "ci_boot_low": np.percentile(bs, 2.5), "ci_boot_high": np.percentile(bs, 97.5),
                     "p_boot": float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))),
                     "per_seed_effects": ";".join(f"{v:.5f}" for v in ps), "seed_t_low": ps.mean() - half,
                     "seed_t_high": ps.mean() + half})
    out = pd.DataFrame(rows)
    out["q_bh_family"] = bh(out["p_boot"].to_numpy())
    out.to_csv(a.out_dir / "ecg_ptbxl_neural_effects.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
