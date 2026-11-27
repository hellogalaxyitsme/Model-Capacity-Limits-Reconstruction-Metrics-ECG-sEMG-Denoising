#!/usr/bin/env python3
"""exploratory relabelling of capacity contrasts as 'no further gain' . Does not change any registered verdict.

H1a counts only formal practical equivalence as saturation; a detected decrease beyond the margin fails it.
H1c counts a decrease as saturation. To report both modalities on one scale, every adjacent contrast is
labelled 'no further gain' if its class is formal_practical_equivalence or any detected_decrease*, 'gain' if
positive_gain*, else 'inconclusive'. Inputs: ecg_capacity_adjacent.csv and emg_capacity_adjacent.csv (+ optional
emg_ceiling_contrasts.csv). Output: capacity_nogain_posthoc.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def label(c: str) -> str:
    if not isinstance(c, str):
        return "na"
    if c == "formal_practical_equivalence" or c.startswith("detected_decrease"):
        return "no further gain"
    if c.startswith("positive_gain"):
        return "gain"
    return "inconclusive"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ecg-adjacent", type=Path, required=True)
    ap.add_argument("--emg-adjacent", type=Path, required=True)
    ap.add_argument("--emg-ceiling", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    e = pd.read_csv(a.ecg_adjacent)
    e = e[e["split"] == "nv1"] if "split" in e else e
    if "class" not in e and "class_1.0x_margin" in e:  # ECG adjacent file names the registered-margin class this way
        e = e.rename(columns={"class_1.0x_margin": "class"})
    e = e.assign(modality="ECG")[["modality", "task", "metric", "comparison", "increment", "ci_low", "ci_high", "class"]]
    parts = [e]
    for f in (a.emg_adjacent, a.emg_ceiling):
        if f and f.exists():
            m = pd.read_csv(f)
            parts.append(m.assign(modality="EMG")[["modality", "task", "metric", "comparison", "increment", "ci_low", "ci_high", "class"]])
    out = pd.concat(parts, ignore_index=True)
    out = out[out.metric.isin(["CC", "SDR", "T_RRMSE", "S_RRMSE"])].drop_duplicates(["modality", "task", "metric", "comparison"])
    out["posthoc_label"] = out["class"].map(label)
    out["note"] = "POST HOC; registered verdicts unchanged"
    out.to_csv(a.out_dir / "capacity_nogain_posthoc.csv", index=False)
    print(out[out.comparison.isin(["base6_to_base8", "base8_to_base16", "base16_to_base24", "base24_to_base32"])
              & (out.metric.isin(["CC", "SDR"]))][["modality", "task", "metric", "comparison", "class", "posthoc_label"]].to_string(index=False))


if __name__ == "__main__":
    main()
