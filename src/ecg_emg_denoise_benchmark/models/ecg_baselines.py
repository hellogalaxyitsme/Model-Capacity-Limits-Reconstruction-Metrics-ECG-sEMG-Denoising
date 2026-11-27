"""PyTorch ports of the published ECG denoising baselines from the DeepFilter study.

Architectures follow the Keras definitions in DeepFilter (Romero et al. 2021,
github.com/fperdigon/DeepFilter, deepFilter/dl_models.py). They are trained here with the
controlled pipeline (pseudo-Huber loss, AdamW, warm-up/cosine, SDR checkpoint selection),
not with their published losses or early-stopping schedule, so comparisons are
architecture-only controlled comparisons.

* ``DeepFilterLANLD``: "Multibranch LANLD" (best model in DeepFilter), LANL and dilated LANL
  modules with dropout 0.4 and batch norm.
* ``FCNDAE``: fully convolutional denoising autoencoder (Chiang et al. 2019) as implemented in
  DeepFilter; Keras 'same' padding reproduced for even kernels.
* ``DRNN``: LSTM(64) + Dense(64, ReLU) x2 + Dense(1) (Antczak 2018) as implemented in DeepFilter.
Input/output shape: (B, 1, T) -> (B, 1, T).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _Branches(nn.Module):
    """Parallel linear and ReLU Conv1d branches, concatenated along channels."""

    def __init__(self, cin: int, per_branch: int, kernels: list[int], dilation: int) -> None:
        super().__init__()
        self.lin = nn.ModuleList(
            nn.Conv1d(cin, per_branch, k, padding=(k // 2) * dilation, dilation=dilation) for k in kernels)
        self.nl = nn.ModuleList(
            nn.Conv1d(cin, per_branch, k, padding=(k // 2) * dilation, dilation=dilation) for k in kernels)
        self.cout = per_branch * len(kernels) * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([c(x) for c in self.lin] + [F.relu(c(x)) for c in self.nl], dim=1)


class DeepFilterLANLD(nn.Module):
    def __init__(self, dropout: float = 0.4) -> None:
        super().__init__()
        layers, cin = [], 1
        for width, dilated in [(64, False), (64, True), (32, False), (32, True), (16, False), (16, True)]:
            if dilated:
                mod = _Branches(cin, width // 6, [5, 9, 15], dilation=3)
            else:
                mod = _Branches(cin, width // 8, [3, 5, 9, 15], dilation=1)
            layers += [mod, nn.Dropout(dropout), nn.BatchNorm1d(mod.cout, eps=1e-3, momentum=0.01)]
            cin = mod.cout
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv1d(cin, 1, 9, padding=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def _same_pad(k: int, s: int, length: int) -> tuple[int, int]:
    out = -(-length // s)
    total = max((out - 1) * s + k - length, 0)
    return total // 2, total - total // 2


class _ConvSame(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, s: int, act: bool) -> None:
        super().__init__()
        self.k, self.s = k, s
        self.conv = nn.Conv1d(cin, cout, k, stride=s)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(F.pad(x, _same_pad(self.k, self.s, x.shape[-1])))
        return F.elu(x) if self.act else x


class _ConvTSame(nn.Module):
    """Transposed conv with Keras 'same' output length (= input length x stride)."""

    def __init__(self, cin: int, cout: int, k: int, s: int, act: bool) -> None:
        super().__init__()
        self.s = s
        self.conv = nn.ConvTranspose1d(cin, cout, k, stride=s)
        self.k = k
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target = x.shape[-1] * self.s
        y = self.conv(x)
        crop = y.shape[-1] - target
        y = y[..., crop // 2: crop // 2 + target]
        return F.elu(y) if self.act else y


class FCNDAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        enc = [(1, 40, 2), (40, 20, 2), (20, 20, 2), (20, 20, 2), (20, 40, 2), (40, 1, 1)]
        dec = [(1, 1, 1), (1, 40, 2), (40, 20, 2), (20, 20, 2), (20, 20, 2), (20, 40, 2)]
        mods: list[nn.Module] = []
        for cin, cout, s in enc:
            mods += [_ConvSame(cin, cout, 16, s, act=True), nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)]
        for cin, cout, s in dec:
            mods += [_ConvTSame(cin, cout, 16, s, act=True), nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)]
        mods.append(_ConvTSame(40, 1, 16, 1, act=False))
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DRNN(nn.Module):
    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x.transpose(1, 2))
        return self.mlp(h).transpose(1, 2)


ECG_BASELINES = {"deepfilter_lanld": DeepFilterLANLD, "fcn_dae": FCNDAE, "drnn": DRNN}


def build_ecg_baseline(model_type: str) -> nn.Module:
    return ECG_BASELINES[model_type]()
