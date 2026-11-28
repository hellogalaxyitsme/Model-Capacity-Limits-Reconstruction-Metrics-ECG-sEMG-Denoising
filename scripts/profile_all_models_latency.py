#!/usr/bin/env python3
"""Idle-machine complexity and latency profiler for DSConv, controlled baselines, and DeScoD-ECG."""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "descod_ecg"))

import torch
from torch import nn

from ecg_emg_denoise_benchmark.models import (
    LinearFIRDenoiser,
    PatchTransformerDenoiser,
    TinyDenoiser,
    TinyTCNDenoiser,
    build_eegdn_baseline,
    count_trainable_parameters,
    )
from ecg_emg_denoise_benchmark.models.ecg_baselines import DeepFilterLANLD, DRNN, FCNDAE
from main_model import DDPM
from denoising_model_small import ConditionalModel

DESCOD_CFG = {
    "train": {"feats": 80, "epochs": 400, "batch_size": 96, "lr": 1.0e-3},
    "diffusion": {"beta_start": 0.0001, "beta_end": 0.5, "num_steps": 50, "schedule": "quad"},
}


def state_kb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024.0


@torch.inference_mode()
def bench_forward(fn, x: torch.Tensor, device: torch.device, warmup: int, repeats: int) -> dict:
    for _ in range(warmup):
        _ = fn(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": float(statistics.mean(times)),
        "median_ms": float(statistics.median(times)),
        "std_ms": float(statistics.stdev(times)) if len(times) > 1 else 0.0,
        "per_seg_ms": float(statistics.mean(times) / x.shape[0]),
    }


def build_specs(length: int):
    specs = []
    for b in [1, 2, 4, 5, 6, 8, 16, 24, 32]:
        specs.append((
            f"DSConv_base{b}",
            lambda b=b: TinyDenoiser(base=b, extra_bottleneck_blocks=2, use_dwt=False, use_gate=False, use_attn=True, use_artifact_head=False, conv_block="ds"),
            length,
        ))
    if length == 512:
        specs.extend([
            ("Linear_FIR", lambda: LinearFIRDenoiser(kernel_size=33), 512),
            ("Tiny_TCN", lambda: TinyTCNDenoiser(hidden=4, kernel_size=9), 512),
            ("PatchTrans_d16", lambda: PatchTransformerDenoiser(d_model=16, nhead=4, num_layers=1, dim_feedforward=32, patch_stride=4, max_tokens=512), 512),
            ("PatchTrans_d32", lambda: PatchTransformerDenoiser(d_model=32, nhead=4, num_layers=1, dim_feedforward=64, patch_stride=4, max_tokens=512), 512),
            ("PatchTrans_d48", lambda: PatchTransformerDenoiser(d_model=48, nhead=4, num_layers=1, dim_feedforward=96, patch_stride=4, max_tokens=512), 512),
            ("DeepFilter_LANLD", lambda: DeepFilterLANLD(), 512),
            ("FCN_DAE", lambda: FCNDAE(), 512),
            ("DRNN", lambda: DRNN(), 512),
            ("EEGDN_CNN", lambda: build_eegdn_baseline("eegdn_cnn", datanum=512), 512),
        ])
    return specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-csv", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)

    rows = []
    # 1. Single-pass models on CPU (1-thread, batch=1) and CUDA (batch=1, batch=64)
    for length in (512, 2000):
        for name, ctor, L in build_specs(length):
            # CPU batch=1
            m = ctor().eval()
            params = count_trainable_parameters(m)
            kb = state_kb(m)
            x_cpu = torch.randn(1, 1, L)
            r_cpu = bench_forward(m, x_cpu, torch.device("cpu"), warmup=15, repeats=50)
            rows.append({"model": name, "length": L, "device": "cpu_1t", "batch": 1, "params": params, "size_kb": kb, **r_cpu})
            print(f"[CPU] {name:18s} L={L:4d} params={params:8d} size={kb:7.1f}KB lat={r_cpu['mean_ms']:8.3f} ms", flush=True)

            if torch.cuda.is_available():
                dev = torch.device("cuda")
                m_g = ctor().to(dev).eval()
                for bs in (1, 64):
                    x_g = torch.randn(bs, 1, L, device=dev)
                    r_g = bench_forward(m_g, x_g, dev, warmup=15, repeats=50)
                    rows.append({"model": name, "length": L, "device": "cuda", "batch": bs, "params": params, "size_kb": kb, **r_g})
                del m_g
                torch.cuda.empty_cache()

    # 2. DeScoD-ECG (50 reverse diffusion steps, 1-shot and 10-shot)
    for dev_name, batches, warmup, repeats in [
        ("cpu", [1], 1, 3),
        ("cuda", [1, 64], 2, 10),
    ]:
        if dev_name == "cuda" and not torch.cuda.is_available():
            continue
        dev = torch.device(dev_name)
        ddpm = DDPM(ConditionalModel(DESCOD_CFG["train"]["feats"]).to(dev), DESCOD_CFG, dev).to(dev).eval()
        params = sum(p.numel() for p in ddpm.model.parameters() if p.requires_grad)
        kb = state_kb(ddpm.model)
        for bs in batches:
            x = torch.randn(bs, 1, 512, device=dev)
            r1 = bench_forward(ddpm.denoising, x, dev, warmup=warmup, repeats=repeats)
            rows.append({
                "model": "DeScoD_ECG_1shot", "length": 512,
                "device": "cpu_1t" if dev_name == "cpu" else "cuda", "batch": bs,
                "params": params, "size_kb": kb, **r1,
            })
            # 10-shot is exactly 10 sequential denoising draws averaged
            r10 = {k: v * 10.0 for k, v in r1.items()}
            rows.append({
                "model": "DeScoD_ECG_10shot", "length": 512,
                "device": "cpu_1t" if dev_name == "cpu" else "cuda", "batch": bs,
                "params": params, "size_kb": kb, **r10,
            })
            print(f"[{dev_name.upper()}] DeScoD-ECG bs={bs:2d} 1-shot={r1['per_seg_ms']:.2f} ms/seg, 10-shot={r10['per_seg_ms']:.2f} ms/seg", flush=True)
        del ddpm
        if dev_name == "cuda":
            torch.cuda.empty_cache()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.output_csv} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
