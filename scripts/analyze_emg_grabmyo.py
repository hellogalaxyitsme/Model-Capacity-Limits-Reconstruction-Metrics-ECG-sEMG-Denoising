#!/usr/bin/env python3
"""GRABMyo statistics : GRABMyo real recordings.

Per-subject accuracy: within-session = mean over the 3 sessions; denoised = mean over the denoisers of a width
(folds A/B x seeds). Contrasts per electrode set (forearm, wrist), split (within, crossday), classifier:
den_w - raw, den_w - conv (every width), conv - raw, and den16 - den6. Unit = subject (n = 43); unit_stats as in
analyze_ecg_downstream (t-test primary p, bootstrap CI, ...). Families, BH-FDR within each (Holm sensitivity):
  F-resource primary: TD_LDA, within, {forearm, wrist} x {den-raw, den-conv} x {6, 16} = 8 tests;
  secondary: same for crossday and for TD_SVM; conv - raw; artefact indices (den - raw, log10 ratio);
  exploratory: other widths; den16 - den6 (pre-specified exploratory).
H3c (non-inferiority): at base6 and base16, for both electrode sets, TD_LDA within den-raw CI low > -0.01.
Outputs: grabmyo_effects.csv, grabmyo_artifact_effects.csv, grabmyo_h3c.csv, grabmyo_accuracy_summary.csv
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

MARGIN = 0.01


def per_subject(df: pd.DataFrame) -> pd.DataFrame:
    """-> subject, electrode_set, split, classifier, cond ('raw', 'conv', 'den<w>'), accuracy."""
    df = df.copy()
    df["cond"] = np.where(df.condition == "den", "den" + df.width.fillna(0).astype(int).astype(str), df.condition)
    g = df.groupby(["subject", "electrode_set", "split", "classifier", "cond", "fold", "seed"], dropna=False)["accuracy"].mean()
    g = g.reset_index().groupby(["subject", "electrode_set", "split", "classifier", "cond"])["accuracy"].mean()
    return g.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", type=Path, required=True)
    ap.add_argument("--indices", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261125)
    ps = per_subject(pd.read_csv(a.acc))
    ps.groupby(["electrode_set", "split", "classifier", "cond"])["accuracy"].agg(["mean", "std", "count"]).reset_index() \
      .to_csv(a.out_dir / "grabmyo_accuracy_summary.csv", index=False)
    rows = []
    for (es, split, clf), g in ps.groupby(["electrode_set", "split", "classifier"]):
        p = g.pivot(index="subject", columns="cond", values="accuracy")
        widths = sorted(int(c[3:]) for c in p.columns if c.startswith("den"))
        pairs = [(f"den{w}", ref, w) for w in widths for ref in ("raw", "conv")] + [("conv", "raw", None)]
        if {"den6", "den16"} <= set(p.columns):
            pairs.append(("den16", "den6", None))
        for x, ref, w in pairs:
            if x not in p or ref not in p:
                continue
            d = (p[x] - p[ref]).dropna().to_numpy()
            if x == "den16" and ref == "den6":
                fam = "exploratory den16-den6"
            elif w in (6, 16) and clf == "TD_LDA" and split == "within":
                fam = "F-E10 primary"
            elif w in (6, 16) or w is None:
                fam = f"secondary {clf} {split}"
            else:
                fam = "exploratory width sweep"
            rows.append({"electrode_set": es, "split": split, "classifier": clf, "contrast": f"{x}-{ref}", "width": w,
                         "family": fam, "acc_x_mean": float(p[x].mean()), "acc_ref_mean": float(p[ref].mean()), **unit_stats(d, rng)})
    out = pd.DataFrame(rows)
    out["q_bh"] = np.nan; out["p_holm"] = np.nan
    for _, g in out.groupby("family"):
        out.loc[g.index, "q_bh"] = bh(g["p_t"].to_numpy()); out.loc[g.index, "p_holm"] = holm(g["p_t"].to_numpy())
    out["bh_supported"] = out["q_bh"] < 0.05
    out.to_csv(a.out_dir / "grabmyo_effects.csv", index=False)

    ok, ev = True, {}
    for w in (6, 16):
        for es in ("forearm", "wrist"):
            r = out[(out.family == "F-E10 primary") & (out.contrast == f"den{w}-raw") & (out.electrode_set == es)]
            if r.empty:
                ok = False; continue
            lo = float(r.iloc[0]["ci_boot_low"])
            ev[f"base{w}_{es}"] = {"effect": float(r.iloc[0]["effect"]), "ci_low": lo, "noninferior": lo > -MARGIN}
            ok &= lo > -MARGIN
    pd.DataFrame([{"hypothesis": "H3c", "rule": f"base6 and base16, forearm and wrist: TD_LDA within den-raw CI low > -{MARGIN}",
                   "evidence": str(ev), "supported": ok}]).to_csv(a.out_dir / "grabmyo_h3c.csv", index=False)

    ix = pd.read_csv(a.indices)
    ix["cond"] = np.where(ix.condition == "den", "den" + ix.width.fillna(0).astype(int).astype(str), ix.condition)
    ix = ix.groupby(["subject", "electrode_set", "cond"])[["mains_ratio", "lf_ratio"]].mean().reset_index()
    arows = []
    for es, g in ix.groupby("electrode_set"):
        for m in ("mains_ratio", "lf_ratio"):
            p = g.pivot(index="subject", columns="cond", values=m)
            for c in p.columns:
                if c == "raw":
                    continue
                d = (np.log10(p[c] + 1e-12) - np.log10(p["raw"] + 1e-12)).dropna().to_numpy()
                arows.append({"electrode_set": es, "index": m, "contrast": f"{c}-raw (log10)", "raw_median": float(p["raw"].median()),
                              "x_median": float(p[c].median()), **unit_stats(d, rng)})
    ao = pd.DataFrame(arows)
    ao["q_bh"] = bh(ao["p_t"].to_numpy())
    ao.to_csv(a.out_dir / "grabmyo_artifact_effects.csv", index=False)
    print(out[out.family == "F-E10 primary"][["electrode_set", "contrast", "acc_x_mean", "acc_ref_mean", "effect", "ci_boot_low",
                                              "ci_boot_high", "q_bh"]].to_string(index=False))
    print(out[out.family == "exploratory den16-den6"][["electrode_set", "split", "classifier", "effect", "ci_boot_low", "ci_boot_high", "p_t"]].to_string(index=False))
    print(ao[["electrode_set", "index", "contrast", "raw_median", "x_median", "effect", "q_bh"]].to_string(index=False))
    print("H3c supported:", ok, ev)


if __name__ == "__main__":
    main()
