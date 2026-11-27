#!/usr/bin/env python3
"""Planned ECG secondary endpoints that were computed but not tested .

(1) CinC 2017 share of recordings predicted 'Noisy' (B5 secondary): per recording, indicator(pred == '~') for each
    condition; effect per recording = mean over the 3 denoiser checkpoints of a width minus raw; unit = recording
    (n = 8,528); unit_stats (t, Wilcoxon, bootstrap CI) as in analyze_ecg_downstream. Labels v3 and original.
(2) MIT-BIH DS2 global macro-F1 of beat classification (B3 secondary): from per-record confusion matrices
    (cm_XY columns), macro-F1 over N/S/V/F of the pooled matrix; effect = mean over checkpoints of a width minus raw;
    95% record-bootstrap CI (10,000 resamples of the 22 DS2 records, same resample for raw and denoised).
BH-FDR within each endpoint family over widths. Output: ecg_downstream_secondary.csv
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

CLS = ["N", "S", "V", "F"]


def macro_f1(cm: np.ndarray) -> float:
    f = []
    for i in range(4):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return float(np.mean(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cinc-predictions", type=Path, required=True)
    ap.add_argument("--mitbih-per-record", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261125)
    rows = []
    p = pd.read_csv(a.cinc_predictions)
    for lab in ("v3", "orig"):
        p[f"noisy_{lab}"] = (p[f"pred_{lab}"] == "~").astype(float)
        raw = p[p.condition == "raw"].set_index("record")[f"noisy_{lab}"]
        for w in sorted(p.width.dropna().unique()):
            den = p[p.width == w].groupby("record")[f"noisy_{lab}"].mean()
            d = (den - raw.reindex(den.index)).to_numpy()
            rows.append({"endpoint": f"CinC2017_frac_pred_noisy_{lab}", "width": int(w), "raw_value": float(raw.mean()),
                         "denoised_value": float(den.mean()), **unit_stats(d, rng)})
    m = pd.read_csv(a.mitbih_per_record)
    m = m[m["split"] == "DS2"] if "split" in m else m
    cmcols = [f"cm_{x}{y}" for x in CLS for y in CLS]
    recs = sorted(m.record.unique())

    def arr(sub: pd.DataFrame) -> np.ndarray:  # (records, 16) in the fixed record order
        return sub.set_index("record").loc[recs, cmcols].to_numpy(dtype=float)

    def cm_of(A: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return A[idx].sum(0).reshape(4, 4)
    raw = arr(m[m.condition == "raw"])
    boots = rng.integers(0, len(recs), size=(10_000, len(recs)))
    allidx = np.arange(len(recs))
    for w in sorted(m.width.dropna().unique()):
        cks = [arr(g) for _, g in m[m.width == w].groupby("seed")]
        eff = np.mean([macro_f1(cm_of(A, allidx)) for A in cks]) - macro_f1(cm_of(raw, allidx))
        bs = np.array([np.mean([macro_f1(cm_of(A, b)) for A in cks]) - macro_f1(cm_of(raw, b)) for b in boots])
        rows.append({"endpoint": "MITBIH_DS2_global_macroF1", "width": int(w), "raw_value": macro_f1(cm_of(raw, allidx)),
                     "denoised_value": eff + macro_f1(cm_of(raw, allidx)), "effect": eff,
                     "ci_boot_low": float(np.quantile(bs, 0.025)), "ci_boot_high": float(np.quantile(bs, 0.975)),
                     "p_boot": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))), "n_units": len(recs)})
    out = pd.DataFrame(rows)
    out["p_primary"] = out["p_t"].fillna(out["p_boot"]) if "p_t" in out else out["p_boot"]
    out["q_bh"] = np.nan
    for _, g in out.groupby("endpoint"):
        out.loc[g.index, "q_bh"] = bh(g["p_primary"].to_numpy())
    out.to_csv(a.out_dir / "ecg_downstream_secondary.csv", index=False)
    print(out[["endpoint", "width", "raw_value", "denoised_value", "effect", "ci_boot_low", "ci_boot_high", "p_primary", "q_bh"]].to_string(index=False))


if __name__ == "__main__":
    main()
