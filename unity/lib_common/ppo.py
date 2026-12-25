"""連続値の行動の PPO の方策・価値のネットワークと、Unity の Agent が読む形の ONNX への書き出し。

ネットワークの構成と既定値は、PPO の標準的な実装(CleanRL の ppo_continuous_action)に合わせる。
観測の正規化だけは、環境の包み(wrapper)ではなくネットワークの中に持たせる。こうすると、
正規化の平均・分散が ONNX に一緒に入り、Unity の中でも学習時と同じ正規化で推論できる。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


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


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Linear:
    """重みを直交行列で初期化する(PPO の標準的な実装と同じ)。"""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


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


class MLAgentsPolicyExport(nn.Module):
    """ActorCritic の方策を、ML-Agents の Agent が読む ONNX の入出力の形に包む。

    入力: obs_0(観測。形 (バッチ, obs_dim))
    出力(この順。名前は書き出し時に付ける):
        version_number                   モデルの形式の番号。ML-Agents 2.0 以降の形式は 3
        memory_size                      再帰(LSTM)の記憶の大きさ。使わないので 0
        continuous_actions               確率的に引いた行動。学習時と同じく ±1 に切る
        continuous_action_output_shape   連続値の行動の次元数
        deterministic_continuous_actions 分布の平均(ばらつきなし)。±1 に切る

    Unity の Agent は、BehaviorParameters の「Deterministic Inference」の設定で、
    continuous_actions と deterministic_continuous_actions のどちらを使うかを選ぶ。
    """

    MODEL_EXPORT_VERSION = 3

    def __init__(self, model: ActorCritic) -> None:
        super().__init__()
        self.model = model
        act_dim = model.actor_logstd.shape[1]
        self.register_buffer("version_number", torch.tensor([float(self.MODEL_EXPORT_VERSION)]))
        self.register_buffer("memory_size", torch.tensor([0.0]))
        self.register_buffer("continuous_action_output_shape", torch.tensor([float(act_dim)]))

    def forward(self, obs_0: torch.Tensor):
        mean = self.model.actor_mean(self.model.obs_rms(obs_0))
        std = torch.exp(self.model.actor_logstd)
        sampled = mean + torch.randn_like(mean) * std
        return (
            self.version_number,
            self.memory_size,
            torch.clamp(sampled, -1.0, 1.0),
            self.continuous_action_output_shape,
            torch.clamp(mean, -1.0, 1.0),
        )


def export_onnx(model: ActorCritic, obs_dim: int, path: str) -> None:
    """方策を Unity の Agent が読む形の ONNX に書き出す(CPU で書き出す)。"""
    export = MLAgentsPolicyExport(model).cpu().eval()
    dummy = torch.zeros(1, obs_dim)
    output_names = [
        "version_number",
        "memory_size",
        "continuous_actions",
        "continuous_action_output_shape",
        "deterministic_continuous_actions",
    ]
    torch.onnx.export(
        export,
        (dummy,),
        path,
        # ML-Agents の学習器と同じ opset。Unity の Inference Engine が読める範囲に合わせる
        opset_version=9,
        input_names=["obs_0"],
        output_names=output_names,
        dynamic_axes={"obs_0": {0: "batch"}, "continuous_actions": {0: "batch"},
                      "deterministic_continuous_actions": {0: "batch"}},
        dynamo=False,
    )
