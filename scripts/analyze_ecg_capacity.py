#!/usr/bin/env python3
"""ECG standard-benchmark capacity analysis .

Reads runs/ecg/<run>/{summary.json, deepfilter_metrics_summary.csv, per_segment_metrics.csv.gz}.
Writes to --output-dir:
  ecg_runs_table.csv one row per run (test metrics, params, best epoch, convergence flag)
  ecg_capacity_summary.csv mean +/- SD per task x split x width (controlled backbone)
  ecg_capacity_adjacent.csv adjacent-width paired-t intervals, classification at 0.5x/1x/2x margin,
                                m*, primary flag, Bonferroni (6 primary) classification
  ecg_noise_pool_ablation.csv noise-pool contrasts base4->6 and base6->16 at fractions 0.25/0.5/1.0 (seeds 42-44)
  ecg_optimization_controls.csv optimization-control per-seed deltas vs matched 25-epoch runs + base16-base6 sign check
  ecg_baselines.csv baseline mean +/- SD per model x task
  ecg_hypotheses.csv H1a, H1b, H2 evaluated by the frozen operational rules
Interval computation: identical to seed_rows in scripts/analyze_capacity_margin_sensitivity.py
(asserted on the capacity primary set).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_capacity_margin_sensitivity import classify, seed_rows  # noqa: E402

MARGINS = {"CC": 0.005, "T_RRMSE": 0.005, "S_RRMSE": 0.005, "SDR": 0.10}
HIGHER = {"CC", "SDR", "SNR_IMP_dB", "COS_SIM"}
PRIMARY_W = [2, 4, 6, 8, 16]
PAIRS = [(2, 4), (4, 6), (6, 8), (8, 16)]
PRIMARY_CONTRASTS = [(6, 8), (8, 16)]
TASKS = ["bw", "em", "ma"]
NAME_RE = re.compile(r"^ecg_(bw|em|ma)(nv2|frac025|frac05)?_(cb|pt\d+|fir|tcn|dflanld|fcndae|drnn|eegdncnn|descod)"
                     r"(?:_base(\d+))?_seed(\d+)(?:_(ep75|lr3e-4))?$")
VARIANT = {None: "nv1", "nv2": "nv2", "frac025": "frac0.25", "frac05": "frac0.5"}


def converged(history: list[dict]):
    if not history or "SDR" not in history[0].get("val", {}):
        return np.nan  # e.g. DeScoD-ECG (published recipe selects by validation loss)
    sdr = np.array([h["val"]["SDR"] for h in history])
    tail = sdr[int(np.floor(0.8 * len(sdr))) - 1:] if len(sdr) > 1 else sdr
    return bool(sdr.max() - tail.mean() <= max(0.10, tail.std(ddof=1) if len(tail) > 1 else 0.0))


def load_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(runs_dir.iterdir()):
        m = NAME_RE.match(d.name)
        if not m or not (d / "summary.json").exists():
            continue
        task, var, arch, base, seed, ctrl = m.groups()
        s = json.loads((d / "summary.json").read_text())
        row = {"run": d.name, "task": task, "split": VARIANT[var], "arch": arch,
               "base": int(base) if base else np.nan, "seed": int(seed), "control": ctrl or "",
               "params": s["trainable_parameters"], "best_epoch": s["best_epoch"],
               "epochs": len(s["history"]), "converged": converged(s["history"])}
        for k in ["CC", "RMSE", "T_RRMSE", "S_RRMSE", "SDR"]:
            row[k] = s["test"][k]
        ps = d / "per_segment_metrics.csv.gz"
        if ps.exists():
            with gzip.open(ps, "rt") as fh:
                seg = pd.read_csv(fh, usecols=["SNR_IMP_dB"])
            row["SNR_IMP_dB"] = float(seg["SNR_IMP_dB"].mean())
        dfm = d / "deepfilter_metrics_summary.csv"
        if dfm.exists():
            t = pd.read_csv(dfm)
            r = t[(t["group"] == "all") & (t["input"] == "model")].iloc[0]
            for k in ["SSD", "MAD", "PRD", "COS_SIM"]:
                row[k] = r[f"{k}_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, metric: str, lo: int, hi: int, seeds: list[int], conf: float = 0.95) -> dict:
    sign = 1.0 if metric in HIGHER else -1.0
    wide = df[df["seed"].isin(seeds)].pivot(index="seed", columns="base", values=metric) * sign
    d = (wide[hi] - wide[lo]).dropna()
    n = len(d)
    if n != len(seeds):
        return {"n_units": n, "increment": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    half = stats.t.ppf(1 - (1 - conf) / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return {"n_units": n, "increment": d.mean(), "ci_low": d.mean() - half, "ci_high": d.mean() + half}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.runs_dir)
    runs.to_csv(out / "ecg_runs_table.csv", index=False)
    cb = runs[(runs["arch"] == "cb") & (runs["control"] == "")].copy()
    cb["base"] = cb["base"].astype(int)
    metrics = list(MARGINS) + ["SNR_IMP_dB"]

    # capacity summary
    summ = (cb.groupby(["task", "split", "base"])[metrics + ["SSD", "MAD", "PRD", "COS_SIM", "params"]]
            .agg(["mean", "std", "count"]))
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.reset_index().to_csv(out / "ecg_capacity_summary.csv", index=False)

    # adjacent comparisons
    rows = []
    t_bonf = 1 - 0.05 / len(PRIMARY_CONTRASTS) / len(TASKS)
    for task in TASKS:
        for split, seeds in [("nv1", [42, 43, 44, 45, 46]), ("nv1_seeds42-44", [42, 43, 44]),
                             ("nv2", [42, 43, 44])]:
            g = cb[(cb["task"] == task) & (cb["split"] == split.split("_")[0]) & (cb["base"].isin(PRIMARY_W))
                   & (cb["seed"].isin(seeds))]
            if g.empty:
                continue
            complete = all(((g["base"] == w).sum() == len(seeds)) for w in PRIMARY_W)
            if split == "nv1" and complete:  # assert identity with the shared implementation
                ref = pd.DataFrame(seed_rows(g, "check", ["CC"]))
                mine = [paired(g, "CC", lo, hi, seeds) for lo, hi in PAIRS]
                assert np.allclose(ref["ci_low"], [m["ci_low"] for m in mine])
            for metric in metrics:
                for lo, hi in PAIRS:
                    r = paired(g, metric, lo, hi, seeds)
                    margin = MARGINS.get(metric)
                    is_primary = split == "nv1" and metric == "CC" and (lo, hi) in PRIMARY_CONTRASTS
                    row = {"task": task, "split": split, "metric": metric, "comparison": f"base{lo}_to_base{hi}",
                           "primary": is_primary, "unit": "matched training seeds", **r,
                           "m_star": max(abs(r["ci_low"]), abs(r["ci_high"])) if np.isfinite(r["ci_low"]) else np.nan,
                           "margin": margin}
                    if margin is not None and np.isfinite(r["ci_low"]):
                        for sc in (0.5, 1.0, 2.0):
                            row[f"class_{sc}x_margin"] = classify(r["ci_low"], r["ci_high"], sc * margin)
                    if is_primary and np.isfinite(r["ci_low"]):
                        rb = paired(g, metric, lo, hi, seeds, conf=1 - 0.05 / 6)
                        row["bonferroni6_ci_low"], row["bonferroni6_ci_high"] = rb["ci_low"], rb["ci_high"]
                        row["bonferroni6_class"] = classify(rb["ci_low"], rb["ci_high"], margin)
                    rows.append(row)
    adj = pd.DataFrame(rows)
    adj.to_csv(out / "ecg_capacity_adjacent.csv", index=False)

    # Fine-grid curve : every consecutive pair of the widths
    # present on nv1, paired over the seeds both widths share (>= 3), same classification rule and margins.
    rows = []
    for task in TASKS:
        g = cb[(cb["task"] == task) & (cb["split"] == "nv1")]
        ws = sorted(g["base"].unique())
        for lo, hi in zip(ws[:-1], ws[1:]):
            seeds = sorted(set(g[g["base"] == lo]["seed"]) & set(g[g["base"] == hi]["seed"]))
            if len(seeds) < 3:
                continue
            for metric in metrics:
                r = paired(g, metric, lo, hi, seeds)
                margin = MARGINS.get(metric)
                row = {"task": task, "metric": metric, "comparison": f"base{lo}_to_base{hi}", "lo": lo, "hi": hi,
                       "seeds": ";".join(map(str, seeds)), **r, "margin": margin,
                       "m_star": max(abs(r["ci_low"]), abs(r["ci_high"])) if np.isfinite(r["ci_low"]) else np.nan}
                if margin is not None and np.isfinite(r["ci_low"]):
                    row["class_1.0x_margin"] = classify(r["ci_low"], r["ci_high"], margin)
                rows.append(row)
    pd.DataFrame(rows).to_csv(out / "ecg_capacity_adjacent_fine.csv", index=False)

    # noise-pool noise-pool ablation
    rows = []
    for task in TASKS:
        for split in ["frac0.25", "frac0.5", "nv1"]:
            g = cb[(cb["task"] == task) & (cb["split"] == split)]
            for metric in list(MARGINS):
                for lo, hi in [(4, 6), (6, 16)]:
                    r = paired(g, metric, lo, hi, [42, 43, 44])
                    row = {"task": task, "train_noise_fraction": {"nv1": 1.0}.get(split, split.replace("frac", "")),
                           "metric": metric, "comparison": f"base{lo}_to_base{hi}", **r}
                    if np.isfinite(r["ci_low"]):
                        row["class"] = classify(r["ci_low"], r["ci_high"], MARGINS[metric])
                    means = g[g["seed"].isin([42, 43, 44])].groupby("base")[metric].mean()
                    for w in (4, 6, 16):
                        row[f"mean_base{w}"] = means.get(w, np.nan)
                    rows.append(row)
    pd.DataFrame(rows).to_csv(out / "ecg_noise_pool_ablation.csv", index=False)

    # optimization-control optimization controls
    rows = []
    ctrl = runs[(runs["arch"] == "cb") & (runs["control"] != "")]
    for _, r in ctrl.iterrows():
        ref = cb[(cb["task"] == r["task"]) & (cb["split"] == "nv1") & (cb["base"] == r["base"]) & (cb["seed"] == r["seed"])]
        if ref.empty:
            continue
        ref = ref.iloc[0]
        rows.append({"run": r["run"], "task": r["task"], "base": int(r["base"]), "seed": r["seed"], "control": r["control"],
                     "SDR_25ep": ref["SDR"], "SDR_control": r["SDR"], "delta_SDR": r["SDR"] - ref["SDR"],
                     "CC_25ep": ref["CC"], "CC_control": r["CC"], "delta_CC": r["CC"] - ref["CC"],
                     "best_epoch": r["best_epoch"], "epochs": r["epochs"], "converged": r["converged"]})
    e4 = pd.DataFrame(rows)
    if not e4.empty:
        for task in TASKS:
            for seed in (42, 43):
                c75 = e4[(e4["task"] == task) & (e4["seed"] == seed) & (e4["control"] == "ep75")].set_index("base")
                c25 = cb[(cb["task"] == task) & (cb["split"] == "nv1") & (cb["seed"] == seed)].set_index("base")
                if {6, 16} <= set(c75.index) and {6, 16} <= set(c25.index):
                    same = np.sign(c75.loc[16, "CC_control"] - c75.loc[6, "CC_control"]) == np.sign(c25.loc[16, "CC"] - c25.loc[6, "CC"])
                    e4.loc[(e4["task"] == task) & (e4["seed"] == seed) & (e4["control"] == "ep75"),
                           "base16_minus_base6_sign_preserved"] = bool(same)
    e4.to_csv(out / "ecg_optimization_controls.csv", index=False)

    # baseline baselines
    base_runs = runs[(runs["split"] == "nv1") & (runs["control"] == "") & (runs["arch"] != "cb")]
    cmp = pd.concat([base_runs, cb[(cb["split"] == "nv1") & cb["seed"].isin([42, 43, 44])].assign(
        arch=lambda x: "cb_base" + x["base"].astype(str))])
    e5 = cmp.groupby(["task", "arch"])[metrics + ["SSD", "MAD", "PRD", "COS_SIM", "params"]].agg(["mean", "std", "count"])
    e5.columns = [f"{m}_{s}" for m, s in e5.columns]
    e5.reset_index().to_csv(out / "ecg_baselines.csv", index=False)

    # hypotheses (frozen operational rules, the study protocol
    def cls(task, comp, col="class_1.0x_margin"):
        r = adj[(adj["task"] == task) & (adj["split"] == "nv1") & (adj["metric"] == "CC") & (adj["comparison"] == comp)]
        return r[col].iloc[0] if len(r) and col in r and isinstance(r[col].iloc[0], str) else "missing"
    hyp = []
    h1a_parts = {t: (cls(t, "base6_to_base8"), cls(t, "base8_to_base16")) for t in ("bw", "ma")}
    h1a = all(c == "formal_practical_equivalence" for pair in h1a_parts.values() for c in pair)
    hyp.append({"hypothesis": "H1a", "rule": "BW and MA: CC base6->8 and base8->16 both practically saturated",
                "evidence": json.dumps(h1a_parts), "supported": h1a})
    h1b_c = cls("em", "base8_to_base16")
    hyp.append({"hypothesis": "H1b", "rule": "EM: CC base8->16 positive gain, not equivalent",
                "evidence": h1b_c, "supported": h1b_c == "positive_gain_not_equivalent"})
    abl = pd.read_csv(out / "ecg_noise_pool_ablation.csv")
    changes = []
    for (task, comp), g in abl[abl["metric"] == "CC"].groupby(["task", "comparison"]):
        if "class" in g and g["class"].nunique(dropna=True) > 1:
            changes.append(f"{task} {comp}: " + ", ".join(f"{f}={c}" for f, c in zip(g["train_noise_fraction"], g["class"])))
    for task in TASKS:
        for comp in [f"base{lo}_to_base{hi}" for lo, hi in PAIRS]:
            c1 = adj[(adj["task"] == task) & (adj["split"] == "nv1_seeds42-44") & (adj["metric"] == "CC") & (adj["comparison"] == comp)]
            c2 = adj[(adj["task"] == task) & (adj["split"] == "nv2") & (adj["metric"] == "CC") & (adj["comparison"] == comp)]
            if len(c1) and len(c2) and "class_1.0x_margin" in adj and c1["class_1.0x_margin"].iloc[0] != c2["class_1.0x_margin"].iloc[0]:
                changes.append(f"{task} {comp}: nv1={c1['class_1.0x_margin'].iloc[0]}, nv2={c2['class_1.0x_margin'].iloc[0]}")
    hyp.append({"hypothesis": "H2 (classification part)", "rule": "at least one CC classification changes across "
                "noise fractions or noise versions (3-seed comparisons)", "evidence": " | ".join(changes) or "none",
                "supported": bool(changes)})
    pd.DataFrame(hyp).to_csv(out / "ecg_hypotheses.csv", index=False)
    print(pd.DataFrame(hyp).to_string(index=False))


if __name__ == "__main__":
    main()
