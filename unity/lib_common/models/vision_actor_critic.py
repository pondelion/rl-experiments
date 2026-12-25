"""画像を観測にする PPO の方策・価値のネットワーク。

- 画像の特徴: timm の画像モデル(ImageNet で事前学習した重みから始める)の最後の特徴マップを、
  1x1 の畳み込みでチャンネルを減らしてから平らにして、全結合に通す。全体の平均(global pooling)にしないのは、
  「画面のどこに的があるか」(向きを変える量に直結する)を残すため。
- 行動: 複数の離散の枝(例: 前後 3・左右 3・向き 5・撃つ 2)。枝ごとのカテゴリ分布で、対数確率とエントロピーは
  枝の和にする(CleanRL の ppo_multidiscrete と同じ)。
- 方策と価値は画像の特徴を共有する(CleanRL の ppo_atari と同じ)。

画像の形の記号: B = バッチ、C = チャンネル、H・W = 高さ・幅。
"""

from __future__ import annotations

import timm
import torch
from torch import nn
from torch.distributions import Categorical

from .layers import layer_init


class TimmEncoder(nn.Module):
    """timm の画像モデルで、0〜1 の RGB 画像 (B, 3, H, W) を特徴ベクトル (B, out_dim) にする。

    BatchNorm の統計(平均・分散)は事前学習の値のまま固定する(学習中も推論のふるまいにする)。
    PPO では、データを集めたときと更新のときで同じ入力に同じ出力を返す必要があり、
    BatchNorm がミニバッチの統計を使うとそれが崩れるため。BatchNorm の重み(倍率・ずれ)は学習する。

    Args:
        name: timm のモデルの名前(例: "mobilenetv4_conv_small.e2400_r224_in1k")。
        image_size: 入力の画像の高さ・幅(正方形)。
        pretrained: ImageNet で事前学習した重みから始めるか。
        reduced_channels: 最後の特徴マップを 1x1 の畳み込みで減らした後のチャンネルの数。
        out_dim: 出力の特徴ベクトルの次元。
    """

    def __init__(self, name: str, image_size: int = 84, pretrained: bool = True,
                 reduced_channels: int = 64, out_dim: int = 256) -> None:
        super().__init__()
        # 分類の頭を除いた本体だけ作り、最後の特徴マップ(縮小率 32)を出す
        self.backbone = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(-1,))
        cfg = self.backbone.pretrained_cfg
        # ImageNet の平均・標準偏差での正規化もネットワークの中で行う(ONNX に一緒に入れるため)
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

        with torch.no_grad():
            feat = self.backbone(torch.zeros(1, 3, image_size, image_size))[-1]
        _, channels, fh, fw = feat.shape  # 84 x 84 の入力なら、縮小率 32 で 3 x 3
        self.reduce = nn.Sequential(layer_init(nn.Conv2d(channels, reduced_channels, 1)), nn.ReLU())
        self.fc = nn.Sequential(layer_init(nn.Linear(reduced_channels * fh * fw, out_dim)), nn.ReLU())
        self.out_dim = out_dim

    def train(self, mode: bool = True) -> "TimmEncoder":
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()  # 統計は固定(クラスの説明を参照)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) の 0〜1 の画像 → (B, out_dim)。"""
        x = (x - self.mean) / self.std
        feat = self.reduce(self.backbone(x)[-1])  # (B, reduced_channels, fh, fw)
        return self.fc(feat.flatten(1))  # (B, C, fh, fw) → (B, C*fh*fw)


class MultiDiscreteActorCritic(nn.Module):
    """画像から、複数の離散の枝の行動の分布と、状態の価値を出す。

    Args:
        encoder: 画像を特徴ベクトルにする部分(方策と価値で共有する)。
        branches: 枝ごとの選択肢の数(例: [3, 3, 5, 2])。
    """

    def __init__(self, encoder: TimmEncoder, branches: list[int]) -> None:
        super().__init__()
        self.encoder = encoder
        self.branches = list(branches)
        # 最初はどの行動もほぼ同じ確率になるよう、出力の重みを小さく初期化する(CleanRL と同じ)
        self.actor = layer_init(nn.Linear(encoder.out_dim, sum(branches)), std=0.01)
        self.critic = layer_init(nn.Linear(encoder.out_dim, 1), std=1.0)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) → 価値 (B,)。"""
        return self.critic(self.encoder(x)).squeeze(-1)

    def branch_logits(self, hidden: torch.Tensor) -> list[torch.Tensor]:
        """特徴 (B, D) → 枝ごとのロジット [(B, 枝 1 の数), (B, 枝 2 の数), ...]。"""
        return list(torch.split(self.actor(hidden), self.branches, dim=-1))

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        """行動を選び(action が与えられたらそれを使い)、対数確率・エントロピー・価値を返す。

        Args:
            x: (B, 3, H, W) の 0〜1 の画像。
            action: (B, 枝の数) の行動。None なら分布から選ぶ。

        Returns:
            行動 (B, 枝の数)、対数確率 (B,)、エントロピー (B,)、価値 (B,)。
        """
        hidden = self.encoder(x)
        dists = [Categorical(logits=logits) for logits in self.branch_logits(hidden)]
        if action is None:
            action = torch.stack([d.sample() for d in dists], dim=-1)
        logp = torch.stack([d.log_prob(a) for d, a in zip(dists, action.unbind(-1))], dim=-1).sum(-1)
        entropy = torch.stack([d.entropy() for d in dists], dim=-1).sum(-1)
        return action, logp, entropy, self.critic(hidden).squeeze(-1)

    @torch.no_grad()
    def greedy_action(self, x: torch.Tensor) -> torch.Tensor:
        """枝ごとに最も確率が高い選択肢 (B, 枝の数)。評価に使う(Unity の DeterministicInference と同じ)。"""
        hidden = self.encoder(x)
        return torch.stack([logits.argmax(-1) for logits in self.branch_logits(hidden)], dim=-1)
