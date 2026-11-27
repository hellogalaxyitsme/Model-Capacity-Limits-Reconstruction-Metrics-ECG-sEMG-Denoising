#!/usr/bin/env python3
"""CPSC2018 replication statistics (CPSC2018): same estimator as the frozen PTB-XL endpoint.

Effect = macro AUROC(denoised/denoised) - macro AUROC(raw/raw), denoised probabilities averaged over the 3
checkpoints of a width; 10,000-resample recording (= patient) bootstrap, seed 20261124, two-sided
bootstrap p. Family: base6 and base16 (BH-FDR, the CPSC2018 replication family); other widths exploratory
(own BH-FDR). If --ptbxl-effects (ecg_downstream_effects.csv) is given, the PTB-XL effect for the same
width is listed and sign agreement reported (descriptive).
Output: ecg_e9_cpsc2018_effects.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

B = 10_000


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", type=Path, required=True)
    ap.add_argument("--ptbxl-effects", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261124)
    df = pd.read_csv(a.probs)
    classes = [c[2:] for c in df.columns if c.startswith("p_")]
    pc, yc = [f"p_{c}" for c in classes], [f"y_{c}" for c in classes]
    raw = df[df.condition == "raw"].set_index("ecg_id")
    Y = raw[yc].to_numpy()
    n = len(Y)

    def macro(y, p):
        return np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)])
    ptb = None
    if a.ptbxl_effects and a.ptbxl_effects.exists():
        e = pd.read_csv(a.ptbxl_effects)
        ptb = e[e.endpoint == "PTBXL_macro_AUROC"].set_index("width")["effect"]
    rows = []
    for w in sorted(df.width.dropna().unique()):
        den = df[df.width == w].groupby("ecg_id")[pc].mean().reindex(raw.index)
        Pr, Pd = raw[pc].to_numpy(), den.to_numpy()
        eff = macro(Y, Pd) - macro(Y, Pr)
        bs = np.empty(B)
        for b in range(B):
            idx = rng.integers(0, n, n)
            bs[b] = macro(Y[idx], Pd[idx]) - macro(Y[idx], Pr[idx])
        row = {"endpoint": "CPSC2018_macro_AUROC", "width": int(w), "n_units": n, "auroc_raw": macro(Y, Pr),
               "auroc_denoised": macro(Y, Pd), "effect": eff, "ci_boot_low": np.percentile(bs, 2.5),
               "ci_boot_high": np.percentile(bs, 97.5), "p_boot": float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))),
               "family": "E9_primary" if int(w) in (6, 16) else "E9_exploratory"}
        if ptb is not None and int(w) in ptb.index:
            row["ptbxl_effect"] = float(ptb.loc[int(w)])
            row["sign_agrees_with_ptbxl"] = bool(np.sign(row["ptbxl_effect"]) == np.sign(eff))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["q_bh_family"] = np.nan
    for fam, g in out.groupby("family"):
        out.loc[g.index, "q_bh_family"] = bh(g["p_boot"].to_numpy())
    out.to_csv(a.out_dir / "ecg_e9_cpsc2018_effects.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
