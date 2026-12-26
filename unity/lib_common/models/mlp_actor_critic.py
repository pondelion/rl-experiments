"""数値の観測・連続値の行動の PPO の方策・価値のネットワーク(MLP)。

ネットワークの構成と既定値は、PPO の標準的な実装(CleanRL の ppo_continuous_action)に合わせる。
観測の正規化だけは、環境の包み(wrapper)ではなくネットワークの中に持たせる。こうすると、
正規化の平均・分散が ONNX に一緒に入り、Unity の中でも学習時と同じ正規化で推論できる。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal

from .layers import RunningMeanStd, layer_init


class ActorCritic(nn.Module):
    """方策(行動の正規分布の平均)と価値(状態の良さの見積もり)の 2 つのネットワーク。

    行動は「平均はネットワークの出力、標準偏差は状態によらない学習するパラメータ」の正規分布から引く。

    Args:
        obs_dim: 観測の次元数。
        act_dim: 行動の次元数。
        hidden: 隠れ層の幅(2 層)。
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.obs_rms = RunningMeanStd((obs_dim,))
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            # 最初は平均がほぼ 0(どの方向にも偏らない)になるよう、小さく初期化する
            layer_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """観測(生の値、形 (バッチ, obs_dim))→ 価値(形 (バッチ,))。"""
        return self.critic(self.obs_rms(obs)).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """行動を引き(action を与えたらそれを使い)、その対数確率・エントロピー・価値を返す。

        Args:
            obs: 生の観測。形 (バッチ, obs_dim)。
            action: 対数確率を求めたい行動。None なら分布から新しく引く。形 (バッチ, act_dim)。

        Returns:
            行動 (バッチ, act_dim)、対数確率 (バッチ,)、エントロピー (バッチ,)、価値 (バッチ,)。
        """
        x = self.obs_rms(obs)
        mean = self.actor_mean(x)
        std = torch.exp(self.actor_logstd.expand_as(mean))
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x).squeeze(-1)


class MlpEncoder(nn.Module):
    """数値の観測を特徴ベクトルにする部分(観測の正規化 + 全結合 2 層)。

    vision_actor_critic の MultiDiscreteActorCritic・RecurrentMultiDiscreteActorCritic の encoder として、
    画像の TimmEncoder の代わりに使える(どちらも out_dim を持ち、(B, 入力) → (B, out_dim) を返す)。
    観測の正規化の平均・分散はネットワークの中に持つので、ONNX に一緒に入る。

    Args:
        obs_dim: 観測の次元数。
        hidden: 1 層目の幅。
        out_dim: 出力の特徴の次元数。
    """

    def __init__(self, obs_dim: int, hidden: int = 256, out_dim: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.out_dim = out_dim
        self.obs_rms = RunningMeanStd((obs_dim,))
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.ReLU(),
            layer_init(nn.Linear(hidden, out_dim)), nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """生の観測 (B, obs_dim) → 特徴 (B, out_dim)。"""
        return self.net(self.obs_rms(x))
