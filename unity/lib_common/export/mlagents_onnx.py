"""学習した方策を、ML-Agents の Unity の Agent(Inference Engine)が読む形の ONNX に書き出す。

入出力の名前・形・順番は、ML-Agents の公式の書き出し(mlagents/trainers/torch_entities/networks.py と
action_model.py)と同じにする。出力は次の順:
- version_number: モデルの形式の番号。ML-Agents 2.0 以降の形式は 3
- memory_size: 再帰(LSTM)の記憶の大きさ。使わないので 0
- 行動(連続値なら continuous_*、離散なら discrete_*):分布から選んだ行動、行動の形、最も確からしい行動

Unity の Agent は、BehaviorParameters の「Deterministic Inference」の設定で、分布から選んだ行動と
最も確からしい行動のどちらを使うかを選ぶ。
"""

from __future__ import annotations

import torch
from torch import nn

from ..models.mlp_actor_critic import ActorCritic
from ..models.vision_actor_critic import MultiDiscreteActorCritic

MODEL_EXPORT_VERSION = 3


class ContinuousPolicyExport(nn.Module):
    """ActorCritic(数値の観測・連続値の行動)の方策を ML-Agents の形に包む。

    入力: obs_0(観測。形 (バッチ, obs_dim))
    出力: version_number、memory_size、continuous_actions(引いた行動を ±1 に切る)、
        continuous_action_output_shape(行動の次元数)、deterministic_continuous_actions(分布の平均を ±1 に切る)
    """

    def __init__(self, model: ActorCritic) -> None:
        super().__init__()
        self.model = model
        act_dim = model.actor_logstd.shape[1]
        self.register_buffer("version_number", torch.tensor([float(MODEL_EXPORT_VERSION)]))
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


class DiscretePolicyExport(nn.Module):
    """MultiDiscreteActorCritic(画像の観測・複数の離散の枝の行動)の方策を ML-Agents の形に包む。

    入力: obs_0 (B, 3, H, W) の 0〜1 の画像、action_masks (B, 枝の選択肢の数の合計)(1 = 選べる、0 = 選べない)
    出力: version_number、memory_size、discrete_actions (B, 枝の数) の分布から選んだ行動、
        discrete_action_output_shape(枝ごとの選択肢の数)、deterministic_discrete_actions (B, 枝の数) の最も確率が高い行動
    """

    def __init__(self, model: MultiDiscreteActorCritic) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("version_number", torch.tensor([float(MODEL_EXPORT_VERSION)]))
        self.register_buffer("memory_size", torch.tensor([0.0]))
        self.register_buffer("discrete_shape", torch.tensor([model.branches], dtype=torch.float32))

    def forward(self, obs_0: torch.Tensor, action_masks: torch.Tensor):
        hidden = self.model.encoder(obs_0)
        masks = torch.split(action_masks, self.model.branches, dim=-1)
        sampled, greedy = [], []
        for logits, mask in zip(self.model.branch_logits(hidden), masks):
            # 選べない選択肢の確率を 0 にして、残りで合計 1 に直す(公式と同じ)
            probs = torch.softmax(logits, dim=-1) * mask
            probs = probs / probs.sum(-1, keepdim=True)
            sampled.append(torch.multinomial(probs, 1))
            greedy.append(torch.argmax(probs, dim=-1, keepdim=True))
        return (self.version_number, self.memory_size, torch.cat(sampled, dim=1),
                self.discrete_shape, torch.cat(greedy, dim=1))


def export_continuous(model: ActorCritic, obs_dim: int, path: str) -> None:
    """数値の観測・連続値の行動の方策を書き出す(CPU で)。"""
    wrapper = ContinuousPolicyExport(model).cpu().eval()
    torch.onnx.export(
        wrapper, (torch.zeros(1, obs_dim),), path,
        input_names=["obs_0"],
        output_names=["version_number", "memory_size", "continuous_actions",
                      "continuous_action_output_shape", "deterministic_continuous_actions"],
        dynamic_axes={"obs_0": {0: "batch"}, "continuous_actions": {0: "batch"},
                      "deterministic_continuous_actions": {0: "batch"}},
        opset_version=9,  # ML-Agents の学習器と同じ
        dynamo=False,  # 新しい書き出し(dynamo)は onnxscript が要るので、従来の方式を使う
    )


def export_discrete(model: MultiDiscreteActorCritic, image_size: int, path: str) -> None:
    """画像の観測・複数の離散の枝の行動の方策を書き出す(CPU で、推論のふるまいで)。"""
    wrapper = DiscretePolicyExport(model).cpu().eval()
    obs = torch.rand(1, 3, image_size, image_size)
    masks = torch.ones(1, sum(model.branches))
    torch.onnx.export(
        wrapper, (obs, masks), path,
        input_names=["obs_0", "action_masks"],
        output_names=["version_number", "memory_size", "discrete_actions",
                      "discrete_action_output_shape", "deterministic_discrete_actions"],
        dynamic_axes={"obs_0": {0: "batch"}, "action_masks": {0: "batch"},
                      "discrete_actions": {0: "batch"}, "deterministic_discrete_actions": {0: "batch"}},
        opset_version=15,  # Inference Engine の資料が勧める 15 以上(対応は 7〜25)
        dynamo=False,
    )
