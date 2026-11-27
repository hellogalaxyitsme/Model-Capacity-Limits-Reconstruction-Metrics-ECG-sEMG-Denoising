"""Shared helpers for ECG downstream evaluation .

Denoising of arbitrary-length recordings with a fixed-length (512-sample, 360 Hz) denoiser:
resample to 360 Hz (polyphase), 512-sample windows at stride 256 with the final window aligned to
the end, each window divided by its own SD (+1e-8) as in training, denoised, rescaled, and
overlapping outputs averaged uniformly (as in the shared denoise_fixed_length_array); then resampled
back to the native rate and trimmed to the original length.
"""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from .models.factory import build_model_from_config

FS_MODEL = 360
WIN = 512
STRIDE = 256


def _ratio(fs_from: float, fs_to: float) -> tuple[int, int]:
    f = Fraction(fs_to / fs_from).limit_denominator(1000)
    return f.numerator, f.denominator


def resample(x: np.ndarray, fs_from: float, fs_to: float) -> np.ndarray:
    if fs_from == fs_to:
        return np.asarray(x, dtype=np.float64)
    up, down = _ratio(fs_from, fs_to)
    return resample_poly(np.asarray(x, dtype=np.float64), up, down)


def load_denoiser(run_dir: Path, device: torch.device) -> torch.nn.Module:
    cfg = json.loads((Path(run_dir) / "config.resolved.json").read_text())
    model = build_model_from_config(cfg, WIN)
    ck = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state"])
    return model.to(device).eval()


def window_starts(n: int) -> list[int]:
    if n <= WIN:
        return [0]
    starts = list(range(0, n - WIN + 1, STRIDE))
    if starts[-1] != n - WIN:
        starts.append(n - WIN)
    return starts


@torch.no_grad()
def denoise_360(model: torch.nn.Module, x: np.ndarray, device: torch.device, batch: int = 4096) -> np.ndarray:
    """Denoise a 1-D signal already at 360 Hz."""
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    pad = 0
    if n < WIN:
        pad = WIN - n
        x = np.pad(x, (0, pad), mode="edge")
    starts = window_starts(len(x))
    wins = np.stack([x[s:s + WIN] for s in starts])
    sig = wins.std(axis=1, keepdims=True) + 1e-8
    norm = (wins / sig).astype(np.float32)
    out = np.empty_like(norm)
    for i in range(0, len(norm), batch):
        out[i:i + batch] = model(torch.from_numpy(norm[i:i + batch])[:, None, :].to(device))[:, 0, :].cpu().numpy()
    out *= sig
    acc = np.zeros(len(x), dtype=np.float64)
    cnt = np.zeros(len(x), dtype=np.float64)
    for s, w in zip(starts, out):
        acc[s:s + WIN] += w
        cnt[s:s + WIN] += 1.0
    y = acc / np.maximum(cnt, 1.0)
    return y[:n] if pad else y


@torch.no_grad()
def denoise_many_360(model: torch.nn.Module, xs: list[np.ndarray], device: torch.device, batch: int = 8192) -> list[np.ndarray]:
    """Same computation as denoise_360 applied to each signal of xs, with the windows of all signals
    pooled into large GPU batches (avoids per-call latency for many short signals)."""
    padded, starts_all = [], []
    for x in xs:
        x = np.asarray(x, dtype=np.float32)
        n = len(x)
        if n < WIN:
            x = np.pad(x, (0, WIN - n), mode="edge")
        padded.append((x, n))
        st = window_starts(len(x))
        starts_all.append(st)
    wins = np.concatenate([np.stack([x[s:s + WIN] for s in st]) for (x, _), st in zip(padded, starts_all)])
    sig = wins.std(axis=1, keepdims=True) + 1e-8
    norm = (wins / sig).astype(np.float32)
    out = np.empty_like(norm)
    for i in range(0, len(norm), batch):
        out[i:i + batch] = model(torch.from_numpy(norm[i:i + batch])[:, None, :].to(device))[:, 0, :].cpu().numpy()
    out *= sig
    res, pos = [], 0
    for (x, n), st in zip(padded, starts_all):
        acc = np.zeros(len(x), dtype=np.float64)
        cnt = np.zeros(len(x), dtype=np.float64)
        for s in st:
            acc[s:s + WIN] += out[pos]
            cnt[s:s + WIN] += 1.0
            pos += 1
        y = acc / np.maximum(cnt, 1.0)
        res.append(y[:n])
    return res


def denoise_signal(model: torch.nn.Module, x: np.ndarray, fs: float, device: torch.device) -> np.ndarray:
    """Denoise a 1-D signal at its native rate (resample to 360 Hz and back)."""
    n = len(x)
    y = denoise_360(model, resample(x, fs, FS_MODEL), device)
    y = resample(y, FS_MODEL, fs)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)), mode="edge")
    return y[:n]


def checkpoint_dirs(runs_root: Path, widths: list[int], seeds: list[int], prefix: str = "ecg_cont_cb") -> list[dict]:
    out = []
    for w in widths:
        for s in seeds:
            d = Path(runs_root) / f"{prefix}_base{w}_seed{s}"
            if (d / "best.pt").exists():
                out.append({"width": w, "seed": s, "run_dir": d, "condition": f"base{w}_seed{s}"})
    return out


def parse_condition(cond: str) -> tuple[int | None, int | None]:
    m = re.match(r"base(\d+)_seed(\d+)", cond)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)
