"""学習した方策を、ML-Agents の Unity の Agent(Inference Engine)が読む形の ONNX に書き出す。

入出力の名前・形・順番は、ML-Agents の公式の書き出し(mlagents/trainers/torch_entities/networks.py と
action_model.py)と同じにする。出力は次の順:
- version_number: モデルの形式の番号。ML-Agents 2.0 以降の形式は 3
- memory_size: 再帰(LSTM)の記憶の大きさ。使わないなら 0
- 行動(連続値なら continuous_*、離散なら discrete_*):分布から選んだ行動、行動の形、最も確からしい行動
- (LSTM を持つときだけ)recurrent_out: 次の記憶

Unity の Agent は、BehaviorParameters の「Deterministic Inference」の設定で、分布から選んだ行動と
最も確からしい行動のどちらを使うかを選ぶ。
"""

from __future__ import annotations

import torch
from torch import nn

from ..models.mlp_actor_critic import ActorCritic
from ..models.vision_actor_critic import MultiDiscreteActorCritic, RecurrentMultiDiscreteActorCritic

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
        sampled, greedy = self.actions(self.model.encoder(obs_0), action_masks)
        return self.version_number, self.memory_size, sampled, self.discrete_shape, greedy

    def actions(self, hidden: torch.Tensor, action_masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """特徴 (B, D) から、分布から選んだ行動と最も確率が高い行動(どちらも (B, 枝の数))。"""
        masks = torch.split(action_masks, self.model.branches, dim=-1)
        sampled, greedy = [], []
        for logits, mask in zip(self.model.branch_logits(hidden), masks):
            # 選べない選択肢の確率を 0 にして、残りで合計 1 に直す(公式と同じ)
            probs = torch.softmax(logits, dim=-1) * mask
            probs = probs / probs.sum(-1, keepdim=True)
            sampled.append(torch.multinomial(probs, 1))
            greedy.append(torch.argmax(probs, dim=-1, keepdim=True))
        return torch.cat(sampled, dim=1), torch.cat(greedy, dim=1)


class RecurrentDiscretePolicyExport(DiscretePolicyExport):
    """RecurrentMultiDiscreteActorCritic(LSTM を持つ方策)を ML-Agents の形に包む。

    ML-Agents の記憶の受け渡し(公式の LSTM の書き出しと同じ形):
    - 入力 recurrent_in (B, 1, 2 * hidden): 前の判断の後の LSTM の状態 h と c を最後の次元でつないだもの。
      Unity の Agent がエージェントごとに持ち、エピソードの始めは 0 にして渡す
    - 出力 recurrent_out (B, 1, 2 * hidden): 次の状態。memory_size は 2 * hidden
    LSTM の 1 ステップは行列の掛け算と活性化で書く(nn.LSTM と同じ計算。ONNX の LSTM の演算に頼らず、
    重みが全結合の扱いになって Unity の量子化の対象にもなる)。
    """

    def __init__(self, model: RecurrentMultiDiscreteActorCritic) -> None:
        super().__init__(model)
        self.memory_size.fill_(2 * model.hidden)

    def forward(self, obs_0: torch.Tensor, action_masks: torch.Tensor, recurrent_in: torch.Tensor):
        return self.recurrent_step(self.model.encoder(obs_0), action_masks, recurrent_in)

    def recurrent_step(self, feat: torch.Tensor, action_masks: torch.Tensor, recurrent_in: torch.Tensor):
        """特徴 (B, D) から LSTM を 1 ステップ進め、行動と次の記憶を出す。"""
        hidden = self.model.hidden
        h, c = recurrent_in[:, 0, :hidden], recurrent_in[:, 0, hidden:]  # (B, 1, 2 * hidden) → (B, hidden) が 2 つ
        lstm = self.model.lstm
        # nn.LSTM のゲートの順は 入力 i・忘却 f・候補 g・出力 o
        gates = (feat @ lstm.weight_ih_l0.T + lstm.bias_ih_l0
                 + h @ lstm.weight_hh_l0.T + lstm.bias_hh_l0)
        i, f, g, o = gates.chunk(4, dim=-1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        sampled, greedy = self.actions(h, action_masks)
        recurrent_out = torch.cat([h, c], dim=-1).unsqueeze(1)  # (B, 2 * hidden) → (B, 1, 2 * hidden)
        return self.version_number, self.memory_size, sampled, self.discrete_shape, greedy, recurrent_out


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
    """画像(または数値)の観測・複数の離散の枝の行動の方策を書き出す(CPU で、推論のふるまいで)。

    encoder が MlpEncoder(数値の観測)なら obs_0 は (B, obs_dim) になり、image_size は使わない。

    画像を重ねる方策は obs_0 が (B, 3 * 枚数, H, W) になる。LSTM を持つ方策は recurrent_in・recurrent_out が加わる。
    """
    recurrent = isinstance(model, RecurrentMultiDiscreteActorCritic)
    wrapper = (RecurrentDiscretePolicyExport if recurrent else DiscretePolicyExport)(model).cpu().eval()
    if hasattr(model.encoder, "obs_dim"):  # 数値の観測(MlpEncoder)。obs_0 は (B, obs_dim)、image_size は使わない
        obs = torch.zeros(1, model.encoder.obs_dim)
    else:
        obs = torch.rand(1, model.encoder.in_chans, image_size, image_size)
    inputs = (obs, torch.ones(1, sum(model.branches)))
    input_names = ["obs_0", "action_masks"]
    output_names = ["version_number", "memory_size", "discrete_actions",
                    "discrete_action_output_shape", "deterministic_discrete_actions"]
    dynamic_axes = {"obs_0": {0: "batch"}, "action_masks": {0: "batch"},
                    "discrete_actions": {0: "batch"}, "deterministic_discrete_actions": {0: "batch"}}
    if recurrent:
        inputs += (torch.zeros(1, 1, 2 * model.hidden),)
        input_names.append("recurrent_in")
        output_names.append("recurrent_out")
        dynamic_axes.update({"recurrent_in": {0: "batch"}, "recurrent_out": {0: "batch"}})
    torch.onnx.export(
        wrapper, inputs, path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=15,  # Inference Engine の資料が勧める 15 以上(対応は 7〜25)
        dynamo=False,
    )


class RecurrentImageVectorDiscretePolicyExport(RecurrentDiscretePolicyExport):
    """画像 + 数値の観測・LSTM を持つ離散の行動の方策(例: exp00007 の LanguageImageEncoder)を ML-Agents の形に包む。

    入力: obs_0(画像 (B, 3, H, W)、0〜1)、obs_1(数値 (B, V))、action_masks、recurrent_in。
    ML-Agents はセンサーを名前の順に並べるので、場面の側で画像のセンサーの名前が数値(VectorSensor)より先に来ること。
    encoder は features(画像, 数値) を持つこと。
    """

    def forward(self, obs_0: torch.Tensor, obs_1: torch.Tensor, action_masks: torch.Tensor, recurrent_in: torch.Tensor):
        return self.recurrent_step(self.model.encoder.features(obs_0, obs_1), action_masks, recurrent_in)


def export_recurrent_image_vector_discrete(model: RecurrentMultiDiscreteActorCritic, path: str) -> None:
    """画像 + 数値の観測・LSTM を持つ離散の行動の方策を書き出す(CPU で、推論のふるまいで)。"""
    wrapper = RecurrentImageVectorDiscretePolicyExport(model).cpu().eval()
    encoder = model.encoder
    hw = encoder.image_hw
    inputs = (torch.rand(1, 3, hw, hw), torch.zeros(1, encoder.vector_dim), torch.ones(1, sum(model.branches)),
              torch.zeros(1, 1, 2 * model.hidden))
    torch.onnx.export(
        wrapper, inputs, path,
        input_names=["obs_0", "obs_1", "action_masks", "recurrent_in"],
        output_names=["version_number", "memory_size", "discrete_actions", "discrete_action_output_shape",
                      "deterministic_discrete_actions", "recurrent_out"],
        dynamic_axes={name: {0: "batch"} for name in ["obs_0", "obs_1", "action_masks", "recurrent_in",
                                                     "discrete_actions", "deterministic_discrete_actions",
                                                     "recurrent_out"]},
        opset_version=15,
        dynamo=False,
    )


class ImageVectorContinuousPolicyExport(nn.Module):
    """ImageVectorContinuousActorCritic(画像 + 数値の観測・連続値の行動)の方策を ML-Agents の形に包む。

    入力: obs_0(画像。形 (B, 3, H, W)、0〜1)、obs_1(数値。形 (B, V))。ML-Agents はセンサーを名前の順に並べるので、
        場面の側で画像のセンサーの名前が数値(VectorSensor)より先に来ること(例: "FrontCamera")。
    出力: ContinuousPolicyExport と同じ。
    """

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model
        act_dim = model.actor_logstd.shape[1]
        self.register_buffer("version_number", torch.tensor([float(MODEL_EXPORT_VERSION)]))
        self.register_buffer("memory_size", torch.tensor([0.0]))
        self.register_buffer("continuous_action_output_shape", torch.tensor([float(act_dim)]))

    def forward(self, obs_0: torch.Tensor, obs_1: torch.Tensor):
        mean = self.model.actor_mean(self.model.features(obs_0, obs_1))
        std = torch.exp(self.model.actor_logstd)
        sampled = mean + torch.randn_like(mean) * std
        return (self.version_number, self.memory_size, torch.clamp(sampled, -1.0, 1.0),
                self.continuous_action_output_shape, torch.clamp(mean, -1.0, 1.0))


def export_image_vector_continuous(model, path: str) -> None:
    """画像 + 数値の観測・連続値の行動の方策を書き出す(CPU で、推論のふるまいで)。"""
    wrapper = ImageVectorContinuousPolicyExport(model).cpu().eval()
    hw = model.image_hw
    torch.onnx.export(
        wrapper, (torch.rand(1, 3, hw, hw), torch.zeros(1, model.vector_dim)), path,
        input_names=["obs_0", "obs_1"],
        output_names=["version_number", "memory_size", "continuous_actions",
                      "continuous_action_output_shape", "deterministic_continuous_actions"],
        dynamic_axes={"obs_0": {0: "batch"}, "obs_1": {0: "batch"}, "continuous_actions": {0: "batch"},
                      "deterministic_continuous_actions": {0: "batch"}},
        opset_version=15,
        dynamo=False,
    )


class MultiInputDiscretePolicyExport(DiscretePolicyExport):
    """数値の観測が複数のセンサーに分かれている方策(例: 光線のセンサー 2 つ + VectorSensor)を ML-Agents の形に包む。

    入力: obs_0, obs_1, ...(ML-Agents がセンサーの名前の順に並べたもの。学習のときに Python で受け取った順と同じ)、action_masks。
    センサーの観測をそれぞれ 1 行に伸ばしてから順につないで 1 本にし、encoder に入れる
    (学習のときの MultiAgentUnityVecEnv と同じつなぎ方。カメラの (B, C, H, W) も (B, C·H·W) に伸ばす)。
    """

    def forward(self, *inputs: torch.Tensor):
        obs, action_masks = torch.cat([x.flatten(1) for x in inputs[:-1]], dim=1), inputs[-1]
        sampled, greedy = self.actions(self.model.encoder(obs), action_masks)
        return self.version_number, self.memory_size, sampled, self.discrete_shape, greedy


def export_discrete_multi_input(model: MultiDiscreteActorCritic, obs_sizes: list, path: str) -> None:
    """センサーごとの観測の形 obs_sizes の、複数の離散の枝の行動の方策を書き出す。

    obs_sizes の要素は、数値の観測なら大きさ(例: [72, 312, 9])、カメラなら形 (C, H, W)(例: [(9, 64, 64), 9])。
    """
    wrapper = MultiInputDiscretePolicyExport(model).cpu().eval()
    obs_names = [f"obs_{i}" for i in range(len(obs_sizes))]
    shapes = [tuple(n) if isinstance(n, (tuple, list)) else (n,) for n in obs_sizes]
    inputs = tuple(torch.zeros(1, *s) for s in shapes) + (torch.ones(1, sum(model.branches)),)
    torch.onnx.export(
        wrapper, inputs, path,
        input_names=obs_names + ["action_masks"],
        output_names=["version_number", "memory_size", "discrete_actions",
                      "discrete_action_output_shape", "deterministic_discrete_actions"],
        dynamic_axes={**{n: {0: "batch"} for n in obs_names + ["action_masks"]},
                      "discrete_actions": {0: "batch"}, "deterministic_discrete_actions": {0: "batch"}},
        opset_version=15,
        dynamo=False,
    )
