#!/usr/bin/env python3
"""Mechanistic Hudgins feature-stabilization analysis for NinaPro DB2 sEMG denoising.

Quantifies per-subject (n = 40) within-class variance tr(S_W), between-class scatter tr(S_B),
and Fisher discriminant ratio J = tr(S_B) / tr(S_W) across Hudgins time-domain feature groups
(MAV, WL, ZC, SSC, and standardized all-48 combined) for input vs. denoised widths (base2..base16)
at clean, +10 dB, 0 dB, and -10 dB. Tests whether narrow-width mild smoothing stabilizes high-SNR
feature variance and raises class separability even while lowering sample-wise waveform fidelity.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_emg_gesture import TRAIN_REPS, TEST_REPS, contaminate, denoise, load_model, td_features  # noqa: E402
from prepare_emg_ninapro_db2 import NoiseBank, load_emg  # noqa: E402


def fisher_metrics(F: np.ndarray, L: np.ndarray) -> dict[str, float]:
    """Compute standardized within-class variance, between-class scatter, and Fisher ratio J."""
    mu = F.mean(axis=0, keepdims=True)
    sd = F.std(axis=0, keepdims=True) + 1e-12
    Z = (F - mu) / sd
    classes = np.unique(L)
    n_tot = len(Z)
    sw = 0.0
    sb = 0.0
    for c in classes:
        Zc = Z[L == c]
        nc = len(Zc)
        if nc < 2:
            continue
        mc = Zc.mean(axis=0)
        sw += float(np.sum((Zc - mc) ** 2)) / n_tot
        sb += (nc / n_tot) * float(np.sum(mc ** 2))
    # Also unstandardized raw within-class trace (mean across channels) to measure absolute smoothing
    raw_sw = 0.0
    for c in classes:
        Fc = F[L == c]
        if len(Fc) < 2:
            continue
        raw_sw += float(np.sum((Fc - Fc.mean(axis=0)) ** 2)) / n_tot
    return {
        "tr_sw_norm": sw,
        "tr_sb_norm": sb,
        "fisher_J": sb / (sw + 1e-12),
        "raw_tr_sw": raw_sw,
        "mean_val": float(F.mean()),
    }


def extract_subject_stats(emg: np.ndarray, lab: np.ndarray, rep: np.ndarray) -> list[dict]:
    trm = np.isin(rep, TRAIN_REPS)
    thr = 0.01 * emg[trm].std(axis=0)
    F, L, R = td_features(emg, lab, rep, thr)
    te = np.isin(R, TEST_REPS)
    Fte, Lte = F[te], L[te]
    C = emg.shape[1]
    groups = {
        "ALL": Fte,
        "MAV": Fte[:, 0:C],
        "WL": Fte[:, C:2 * C],
        "ZC": Fte[:, 2 * C:3 * C],
        "SSC": Fte[:, 3 * C:4 * C],
    }
    return [{"feature_group": g, **fisher_metrics(mat, Lte)} for g, mat in groups.items()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db2-dir", type=Path, required=True)
    ap.add_argument("--nsrd-dir", type=Path, required=True)
    ap.add_argument("--nstdb-dir", type=Path, required=True)
    ap.add_argument("--denoiser-runs", type=Path, required=True)
    ap.add_argument("--widths", default="2,4,6,8,16")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--snrs", default="-10,0,10")
    ap.add_argument("--subjects", default="1-40")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")

    lo, hi = (int(v) for v in a.subjects.split("-"))
    widths = [int(w) for w in a.widths.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    snrs = [float(s) for s in a.snrs.split(",")]
    states = ["clean"] + [f"snr{int(s)}" for s in snrs]

    models = {}
    for fold in ("A", "B"):
        for w in widths:
            for s in seeds:
                d = a.denoiser_runs / f"emg_mixed{fold}_cb_base{w}_seed{s}"
                if (d / "best.pt").exists():
                    models[(fold, w, s)] = load_model(d, dev)

    bank = NoiseBank(a.nsrd_dir, a.nstdb_dir, "test", np.random.default_rng(0))
    rows = []
    for subj in range(lo, hi + 1):
        emg, lab, rep = load_emg(a.db2_dir, subj, 1, list(range(12)))
        fold = "B" if subj <= 20 else "A"
        for st in states:
            if st == "clean":
                inp = emg
            else:
                snr_val = float(st.replace("snr", ""))
                bank.rng = np.random.default_rng([subj, int(snr_val) + 100])
                inp = contaminate(emg, snr_val, bank)
            for rec in extract_subject_stats(inp, lab, rep):
                rows.append({"subject": subj, "input_state": st, "condition": "input", "width": 0, "seed": 0, **rec})
            for w in widths:
                for s in seeds:
                    m = models.get((fold, w, s))
                    if m is None:
                        continue
                    est = denoise(m, inp, dev)
                    for rec in extract_subject_stats(est, lab, rep):
                        rows.append({"subject": subj, "input_state": st, "condition": f"base{w}_seed{s}",
                                     "width": w, "seed": s, **rec})
        print(f"[feature-stab] subject {subj}/{hi} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.out_dir / "emg_feature_stabilization_per_subject.csv", index=False)

    # Paired summary: base2 vs base16 and base2/base6/base16 vs input
    avg = df.groupby(["subject", "input_state", "width", "feature_group"], as_index=False)[
        ["tr_sw_norm", "tr_sb_norm", "fisher_J", "raw_tr_sw"]
    ].mean()
    summary = []
    for st in states:
        for fg in ("ALL", "MAV", "WL", "ZC", "SSC"):
            sub = avg[(avg.input_state == st) & (avg.feature_group == fg)]
            piv = sub.pivot(index="subject", columns="width", values="fisher_J")
            piv_sw = sub.pivot(index="subject", columns="width", values="raw_tr_sw")
            for w1, w2, label in [(2, 16, "base2_vs_base16"), (2, 0, "base2_vs_input"),
                                  (6, 0, "base6_vs_input"), (16, 0, "base16_vs_input")]:
                if w1 in piv.columns and w2 in piv.columns:
                    dj = (piv[w1] - piv[w2]).dropna().to_numpy()
                    dsw_ratio = np.log10((piv_sw[w1] + 1e-12) / (piv_sw[w2] + 1e-12)).dropna().to_numpy()
                    t_j, p_j = stats.ttest_1samp(dj, 0.0)
                    t_sw, p_sw = stats.ttest_1samp(dsw_ratio, 0.0)
                    summary.append({
                        "input_state": st, "feature_group": fg, "contrast": label, "n_subjects": len(dj),
                        "mean_J_w1": float(piv[w1].mean()), "mean_J_w2": float(piv[w2].mean()),
                        "delta_J": float(dj.mean()), "p_delta_J": float(p_j),
                        "log10_raw_sw_ratio": float(dsw_ratio.mean()), "p_sw_ratio": float(p_sw),
                    })
    sdf = pd.DataFrame(summary)
    sdf.to_csv(a.out_dir / "emg_feature_stabilization_summary.csv", index=False)
    print(sdf[sdf.contrast == "base2_vs_base16"][
        ["input_state", "feature_group", "delta_J", "p_delta_J", "log10_raw_sw_ratio", "p_sw_ratio"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
