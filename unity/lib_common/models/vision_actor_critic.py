"""画像を観測にする PPO の方策・価値のネットワーク。

- 画像の特徴: timm の画像モデル(ImageNet で事前学習した重みから始める)の最後の特徴マップを、
  1x1 の畳み込みでチャンネルを減らしてから平らにして、全結合に通す。全体の平均(global pooling)にしないのは、
  「画面のどこに的があるか」(向きを変える量に直結する)を残すため。
- 行動: 複数の離散の枝(例: 前後 3・左右 3・向き 5・撃つ 2)。枝ごとのカテゴリ分布で、対数確率とエントロピーは
  枝の和にする(CleanRL の ppo_multidiscrete と同じ)。
- 方策と価値は画像の特徴を共有する(CleanRL の ppo_atari と同じ)。
- 記憶: 画像を何枚か重ねて入れる(TimmEncoder の in_frames)か、画像の特徴を LSTM に通す
  (RecurrentMultiDiscreteActorCritic。CleanRL の ppo_atari_lstm と同じ)。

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
        in_frames: 重ねて入れる画像の枚数(入力は (B, 3 * in_frames, H, W)。古い順にチャンネルの方向に並べる)。
        stack_init: 画像を重ねるときの最初の畳み込みの重みの初期値。"repeat" = timm の既定(事前学習の重みを
            全部の画像に同じだけ分ける)、"latest" = 一番新しい画像だけに事前学習の重みを入れ、古い画像は 0。
    """

    def __init__(self, name: str, image_size: int = 84, pretrained: bool = True,
                 reduced_channels: int = 64, out_dim: int = 256, in_frames: int = 1,
                 stack_init: str = "repeat") -> None:
        super().__init__()
        # 分類の頭を除いた本体だけ作り、最後の特徴マップ(縮小率 32)を出す。
        # 画像を in_frames 枚重ねて入れるときは、最初の畳み込みの入力を 3 * in_frames チャンネルにする
        # (timm の in_chans。事前学習の 3 チャンネルの重みを繰り返して並べ、3 / in_chans 倍して使う)
        self.in_chans = 3 * in_frames
        self.backbone = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(-1,),
                                          in_chans=self.in_chans)
        cfg = self.backbone.pretrained_cfg
        if in_frames > 1 and stack_init == "latest":
            # 一番新しい画像(最後の 3 チャンネル)だけに事前学習の重みを入れ、古い画像の重みは 0 にする。
            # 学習の始めは画像 1 枚のときと同じ出力になり、古い画像の使い方は学習で覚える
            conv = self.backbone.get_submodule(cfg["first_conv"])
            with torch.no_grad():
                original = conv.weight[:, -3:] * in_frames  # timm が 1 / in_frames 倍したのを元に戻す
                conv.weight.zero_()
                conv.weight[:, -3:] = original
        # ImageNet の平均・標準偏差での正規化もネットワークの中で行う(ONNX に一緒に入れるため)。重ねた画像は 1 枚ずつ同じ値で
        self.register_buffer("mean", torch.tensor(cfg["mean"]).repeat(in_frames).view(1, self.in_chans, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).repeat(in_frames).view(1, self.in_chans, 1, 1))

        with torch.no_grad():
            feat = self.backbone(torch.zeros(1, self.in_chans, image_size, image_size))[-1]
        _, channels, fh, fw = feat.shape  # 84 x 84 の入力なら、縮小率 32 で 3 x 3
        self.reduce = nn.Sequential(layer_init(nn.Conv2d(channels, reduced_channels, 1)), nn.ReLU())
        self.fc = nn.Sequential(layer_init(nn.Linear(reduced_channels * fh * fw, out_dim)), nn.ReLU())
        self.out_dim = out_dim
        # 作った直後から BatchNorm の統計を固定する。nn.Module は学習のモードで作られるので、ここで train() を
        # 通さないと、最初に train() / eval() を呼ぶまで BatchNorm がバッチの統計を使い、統計も書き換えてしまう
        self.train()

    def train(self, mode: bool = True) -> "TimmEncoder":
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()  # 統計は固定(クラスの説明を参照)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3 * in_frames, H, W) の 0〜1 の画像 → (B, out_dim)。"""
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


class RecurrentMultiDiscreteActorCritic(MultiDiscreteActorCritic):
    """画像の特徴を LSTM に通してから、行動の分布と価値を出す(記憶を持つ方策)。

    CleanRL の ppo_atari_lstm と同じ形: 画像の特徴 → LSTM(1 層、隠れ状態 128)→ 方策・価値の頭。
    LSTM の状態は環境ごとに持ち、エピソードの始めの観測(done = 1)では 0 に戻してから使う。
    状態 state は (h, c) の組で、どちらも形 (1, B, hidden)(nn.LSTM と同じ。1 は層の数)。

    Args:
        encoder: 画像を特徴ベクトルにする部分。
        branches: 枝ごとの選択肢の数。
        hidden: LSTM の隠れ状態の次元。
    """

    def __init__(self, encoder: TimmEncoder, branches: list[int], hidden: int = 128) -> None:
        super().__init__(encoder, branches)
        self.lstm = nn.LSTM(encoder.out_dim, hidden)
        for name, param in self.lstm.named_parameters():  # CleanRL と同じ初期化
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)
        self.hidden = hidden
        self.actor = layer_init(nn.Linear(hidden, sum(branches)), std=0.01)
        self.critic = layer_init(nn.Linear(hidden, 1), std=1.0)

    def initial_state(self, batch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """エピソードの始めの状態(すべて 0)。"""
        zeros = torch.zeros(1, batch, self.hidden, device=device)
        return zeros, zeros.clone()

    def get_states(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):
        """時間の順に並んだ画像を LSTM に通す。

        Args:
            x: (T * B, 3, H, W) の画像。時間 T・環境 B の順に並べたもの(収集のときは T = 1)。
            state: 最初の時刻の前の状態 (h, c)、それぞれ (1, B, hidden)。
            done: (T * B,) の、その観測がエピソードの始めか(1 なら状態を 0 に戻してから使う)。

        Returns:
            LSTM の出力 (T * B, hidden) と、最後の時刻の後の状態。
        """
        batch = state[0].shape[1]
        feat = self.encoder(x).reshape(-1, batch, self.encoder.out_dim)  # (T * B, D) → (T, B, D)
        done = done.reshape(-1, batch)  # (T * B,) → (T, B)
        outputs = []
        h, c = state
        # どの環境もエピソードの始めにならない時刻の続きは、LSTM に 1 回でまとめて通す(1 時刻ずつ通すのと同じ結果で速い)。
        # 区切りは、いずれかの環境がエピソードの始めになる時刻
        starts = torch.nonzero(done.any(dim=1)).flatten().tolist()
        bounds = sorted(set([0] + starts + [len(feat)]))
        for t0, t1 in zip(bounds[:-1], bounds[1:]):
            keep = (1.0 - done[t0]).view(1, -1, 1)  # エピソードの始めの環境だけ状態を 0 にする
            out, (h, c) = self.lstm(feat[t0:t1], (keep * h, keep * c))
            outputs.append(out)
        return torch.cat(outputs).flatten(0, 1), (h, c)  # (T, B, hidden) → (T * B, hidden)

    def get_value(self, x, state, done) -> torch.Tensor:
        """価値 (T * B,)。"""
        return self.critic(self.get_states(x, state, done)[0]).squeeze(-1)

    def get_action_and_value(self, x, state, done, action: torch.Tensor | None = None):
        """MultiDiscreteActorCritic.get_action_and_value と同じものに、LSTM の次の状態を加えて返す。"""
        hidden, state = self.get_states(x, state, done)
        dists = [Categorical(logits=logits) for logits in self.branch_logits(hidden)]
        if action is None:
            action = torch.stack([d.sample() for d in dists], dim=-1)
        logp = torch.stack([d.log_prob(a) for d, a in zip(dists, action.unbind(-1))], dim=-1).sum(-1)
        entropy = torch.stack([d.entropy() for d in dists], dim=-1).sum(-1)
        return action, logp, entropy, self.critic(hidden).squeeze(-1), state

    @torch.no_grad()
    def greedy_action(self, x, state, done):
        """枝ごとに最も確率が高い選択肢 (B, 枝の数) と、LSTM の次の状態。"""
        hidden, state = self.get_states(x, state, done)
        return torch.stack([logits.argmax(-1) for logits in self.branch_logits(hidden)], dim=-1), state


class ImageVectorContinuousActorCritic(nn.Module):
    """画像と数値の観測から、連続値の行動の正規分布と状態の価値を出す(例: 前方カメラ + 車の速度計)。

    観測は 1 本の数値の列で受け取る: 先頭が画像を平らにしたもの(高さ・幅・チャンネルの順、0〜1)、続けて数値。
    数値は観測の正規化(RunningMeanStd)を通してから、画像の特徴とつなぐ。
    行動は CleanRL の ppo_continuous_action と同じく、平均はネットワークの出力、標準偏差は状態によらないパラメータ。

    Args:
        encoder: 画像を特徴ベクトルにする部分(方策と価値で共有する)。
        image_hw: 画像の高さ・幅。
        vector_dim: 数値の観測の数。
        act_dim: 行動の数。
        hidden: 画像の特徴と数値をつないだ後の全結合の幅。
    """

    def __init__(self, encoder: TimmEncoder, image_hw: int, vector_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        from .layers import RunningMeanStd
        self.encoder = encoder
        self.image_hw = image_hw
        self.image_size = image_hw * image_hw * 3
        self.vector_dim = vector_dim
        self.vec_rms = RunningMeanStd((vector_dim,))
        self.trunk = nn.Sequential(layer_init(nn.Linear(encoder.out_dim + vector_dim, hidden)), nn.ReLU())
        self.actor_mean = layer_init(nn.Linear(hidden, act_dim), std=0.01)
        self.critic = layer_init(nn.Linear(hidden, 1), std=1.0)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def split(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """平らな観測 (B, H*W*3 + V) → 画像 (B, 3, H, W) と数値 (B, V)。"""
        hw = self.image_hw
        # ML-Agents のカメラの観測は (C, H, W) の順で届く(観測の仕様の形も (3, H, W))
        image = obs[:, :self.image_size].view(-1, 3, hw, hw)  # (B, C*H*W) → (B, C, H, W)
        return image, obs[:, self.image_size:]

    def features(self, image: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        """画像 (B, 3, H, W) と生の数値 (B, V) → 共有の特徴 (B, hidden)。"""
        return self.trunk(torch.cat([self.encoder(image), self.vec_rms(vector)], dim=-1))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.features(*self.split(obs))).squeeze(-1)

    def mean_action(self, obs: torch.Tensor) -> torch.Tensor:
        """分布の平均(評価・Unity の Deterministic Inference と同じ)。"""
        return self.actor_mean(self.features(*self.split(obs)))

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        """行動を引き(action を与えたらそれを使い)、対数確率・エントロピー・価値を返す。"""
        from torch.distributions import Normal
        h = self.features(*self.split(obs))
        mean = self.actor_mean(h)
        dist = Normal(mean, torch.exp(self.actor_logstd.expand_as(mean)))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(h).squeeze(-1)
