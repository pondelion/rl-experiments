"""ネットワークで共通に使う部品(重みの初期化、観測の正規化)。"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Module:
    """重みを直交行列で初期化する(PPO の標準的な実装の CleanRL と同じ)。"""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class RunningMeanStd(nn.Module):
    """観測の各次元の平均・分散を、データが来るたびに更新しながら持つ。

    値は学習しないパラメータ(buffer)として持つので、state_dict と ONNX に一緒に入る。
    更新の式は、2 つの集団の平均・分散をまとめる並列アルゴリズム(Chan et al.)。

    Args:
        shape: 観測の形(例: (8,))。
        clip: 正規化した値をこの範囲(±clip)に収める。
    """

    def __init__(self, shape: tuple[int, ...], clip: float = 10.0) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """観測のまとまり x(形 (バッチ, *shape))で平均・分散を更新する。"""
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / total)
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """観測を平均 0・分散 1 にそろえ、±clip に収める。"""
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)
