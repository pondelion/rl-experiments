"""マス目の盤面(各マスの中身の番号)を特徴ベクトルにするネットワーク。

入力は Unity の観測そのまま: 形 (B, 高さ × 幅) の、マスの中身の番号(0, 1, 2, ... の小数)。
1. 番号ごとの特徴の表(固定の 0/1。例: 倉庫番なら「壁・目標・箱・人」の 4 つ)を引いて、(B, C, 高さ, 幅) の画像にする。
   ONNX では Gather(表を引く演算)になるので、Unity の Inference Engine でもそのまま動く。
2. 残差のある畳み込み(IMPALA の ResNet の形。盤面が小さいので、解像度は下げない)を通し、全結合で out_dim にする。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .layers import layer_init


class ResidualBlock(nn.Module):
    """ReLU → 3x3 畳み込み → ReLU → 3x3 畳み込み を、入力に足す(IMPALA と同じ形)。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv0 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv1(torch.relu(self.conv0(torch.relu(x))))


class GridEncoder(nn.Module):
    """マスの中身の番号の盤面 → 特徴ベクトル (B, out_dim)。

    Args:
        height, width: 盤面のマスの数。
        code_features: 番号ごとの特徴の表。形 (番号の数, C) の 0/1 の配列。行 k が番号 k のマスの特徴。
        channels: 畳み込みのチャンネル数。
        blocks: 残差のブロックの数。
        out_dim: 出力の特徴ベクトルの次元。
    """

    def __init__(self, height: int, width: int, code_features: np.ndarray,
                 channels: int = 64, blocks: int = 3, out_dim: int = 256) -> None:
        super().__init__()
        self.height, self.width = height, width
        self.obs_dim = height * width  # ML-Agents に書き出すときの obs_0 の形 (B, obs_dim)
        self.register_buffer("table", torch.tensor(code_features, dtype=torch.float32))
        in_chans = self.table.shape[1]
        self.stem = nn.Conv2d(in_chans, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.fc = nn.Sequential(layer_init(nn.Linear(channels * height * width, out_dim)), nn.ReLU())
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, H*W) の番号 → 表を引いて (B, H*W, C) → (B, C, H, W)
        feat = self.table[x.long()]
        feat = feat.permute(0, 2, 1).reshape(x.shape[0], -1, self.height, self.width)
        h = torch.relu(self.blocks(self.stem(feat)))
        return self.fc(h.flatten(1))
