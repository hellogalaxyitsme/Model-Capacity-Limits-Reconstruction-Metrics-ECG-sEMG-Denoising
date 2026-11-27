"""Rebuild a trained model from its config.resolved.json (mirrors the dispatch in training/engine.py).

Used by evaluation scripts. Evaluators check that the recomputed test CC equals the engine's
summary value, so any divergence from engine.py is detected.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from .controlled_backbone import LinearFIRDenoiser, PatchTransformerDenoiser, TinyDenoiser, TinyTCNDenoiser
from .ecg_baselines import ECG_BASELINES, build_ecg_baseline
from .eegdn_baselines import build_eegdn_baseline
from .microwavenet import MicroWaveNet


def build_model_from_config(config: dict[str, Any], length: int) -> nn.Module:
    model_type = str(config.get("model_type", "controlled_backbone")).strip().lower()
    if model_type in {"controlled_backbone", "tinydenoiser", "tiny_denoiser"}:
        return TinyDenoiser(
            base=int(config.get("base", 16)),
            extra_bottleneck_blocks=int(config.get("extra_blocks", 2)),
            use_dwt=bool(config.get("use_dwt", True)),
            use_gate=bool(config.get("use_gate", True)),
            use_attn=bool(config.get("use_attn", True)),
            use_artifact_head=bool(config.get("use_artifact_head", True)),
            conv_block=str(config.get("conv_block", "ds")),
        )
    if model_type in {"linear_fir", "linear_fir_denoiser", "fir"}:
        return LinearFIRDenoiser(kernel_size=int(config.get("kernel_size", 33)))
    if model_type in {"tiny_tcn", "tiny_tcn_denoiser", "tcn_tiny"}:
        return TinyTCNDenoiser(hidden=int(config.get("hidden", 4)), kernel_size=int(config.get("kernel_size", 9)))
    if model_type in {"patch_transformer", "patch_transformer_denoiser", "tiny_transformer"}:
        return PatchTransformerDenoiser(
            d_model=int(config.get("d_model", 32)),
            nhead=int(config.get("nhead", 4)),
            num_layers=int(config.get("num_layers", 1)),
            dim_feedforward=int(config.get("dim_feedforward", int(config.get("d_model", 32)) * 2)),
            patch_stride=int(config.get("patch_stride", 4)),
            max_tokens=int(config.get("max_tokens", 512)),
        )
    if model_type in {"microwavenet", "micro_wave_net"}:
        return MicroWaveNet()
    if model_type in ECG_BASELINES:
        return build_ecg_baseline(model_type)
    return build_eegdn_baseline(model_type=model_type, datanum=length)
