"""画像と言葉の指示を合わせて特徴ベクトルにするネットワーク(exp00007 の言葉で指示する方策)。

入力は 1 行の数値の列(Unity の観測を順につないだもの): 画像 3 × H × W(0〜1、(C, H, W) の順)、持っているか 1、指示。
指示は次のどちらか:
- "tokens": 単語の番号の列。単語の埋め込みと GRU(どちらも学習する)で 1 本のベクトルにする
- "embedding": 文の埋め込み(例: all-MiniLM-L6-v2 の 384 次元。外で計算した固定のもの)。全結合で縮める

画像は IMPALA の CNN(Espeholt et al. 2018。3 段、各段 = 畳み込み → 最大値プーリング → 残差ブロック 2 つ)に通し、
2・3 段目の後で、指示のベクトルからチャンネルごとの倍率と足す値を作って掛ける(FiLM、Perez et al. 2018。
BabyAI などの「言葉で条件づける方策」の標準の作り)。出力 = [画像の特徴, 持っているか, 指示のベクトル]。

web で毎判断動かすので軽くする(64 × 64 の画像で畳み込みの掛け算 約 3,000 万回。後ろの LSTM(256)と合わせた方策全体の
重みは 約 136 万個 = fp32 で 5.4 MB)。
GRU は 1 単語ずつ行列の掛け算と活性化で書く(nn.GRU と同じ計算。ONNX の GRU の演算に頼らない)。
"""

from __future__ import annotations

import torch
from torch import nn

from .grid_encoder import ResidualBlock
from .layers import layer_init


class ImpalaStage(nn.Module):
    """3x3 畳み込み → 3x3 の最大値プーリング(縦横 1/2) → 残差ブロック 2 つ。"""

    def __init__(self, in_channels: int, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.blocks = nn.Sequential(ResidualBlock(channels), ResidualBlock(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.pool(self.conv(x)))


class LanguageImageEncoder(nn.Module):
    """画像 + 持っているか + 指示 の 1 行の観測 → 特徴ベクトル (B, out_dim)。

    Args:
        image_hw: 画像の高さ・幅。
        language: "tokens"(単語の番号)か "embedding"(文の埋め込み)。
        lang_in: 指示の部分の数(tokens なら単語の数、embedding なら埋め込みの次元)。
        token_map: tokens のとき、単語の番号 → 学習する埋め込みの番号 の表(0 = 空き、1 = 知らない単語)。
        lang_dim: 指示のベクトルの次元。
        channels: CNN の段ごとのチャンネル数。
        image_dim: 画像の特徴の次元。
    """

    def __init__(self, image_hw: int, language: str, lang_in: int, token_map: list[int] | None = None,
                 lang_dim: int = 128, channels: tuple[int, ...] = (16, 32, 32), image_dim: int = 256) -> None:
        super().__init__()
        self.image_hw, self.language, self.lang_in = image_hw, language, lang_in
        self.image_size = 3 * image_hw * image_hw
        self.vector_dim = 1 + lang_in  # ML-Agents に書き出すときの obs_1 の形 (B, vector_dim)
        if language == "tokens":
            self.register_buffer("token_map", torch.tensor(token_map, dtype=torch.long))
            self.word_embedding = nn.Embedding(int(max(token_map)) + 1, 32)
            self.gru = nn.GRUCell(32, lang_dim)
        else:
            self.lang_fc = nn.Sequential(layer_init(nn.Linear(lang_in, lang_dim)), nn.ReLU())
        self.lang_dim = lang_dim
        ins = (3,) + tuple(channels[:-1])
        self.stages = nn.ModuleList(ImpalaStage(i, c) for i, c in zip(ins, channels))
        # FiLM は 2・3 段目の後(1 段目の後は画素の細かい模様だけなので、指示で変えない)
        self.film = nn.ModuleList(nn.Linear(lang_dim, 2 * c) for c in channels[1:])
        for layer in self.film:  # 最初は倍率 1・足す値 0(条件づけなし)から始める
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        side = image_hw // 2 ** len(channels)
        self.fc = layer_init(nn.Linear(channels[-1] * side * side, image_dim))
        self.out_dim = image_dim + 1 + lang_dim

    def encode_language(self, lang: torch.Tensor) -> torch.Tensor:
        """指示の部分 (B, lang_in) → 指示のベクトル (B, lang_dim)。"""
        if self.language != "tokens":
            return self.lang_fc(lang)
        # 単語の番号は整数の値の小数で届くので、そのまま整数にする(Round を使わない。Unity の Windows の実行ファイルで
        # Round を含むモデルが起動時に落ちたため。exp00005 の盤面の表引きと同じ Cast → Gather だけにする)
        ids = self.token_map[lang.long()]  # (B, L) の単語の番号 → (B, L) の学習する埋め込みの番号
        emb = self.word_embedding(ids)  # (B, L) → (B, L, 32)
        mask = (lang > 0.5).float().unsqueeze(-1)  # (B, L, 1): 空きの単語では状態を変えない
        cell = self.gru
        gi = emb @ cell.weight_ih.T + cell.bias_ih  # (B, L, 32) → (B, L, 3 × lang_dim)
        h = torch.zeros(lang.shape[0], self.lang_dim, device=lang.device)
        for t in range(lang.shape[1]):
            # nn.GRUCell と同じ計算(ゲートの順は リセット r・更新 z・候補 n)
            gh = h @ cell.weight_hh.T + cell.bias_hh
            i_r, i_z, i_n = gi[:, t].chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)
            h_new = (1 - z) * n + z * h
            h = mask[:, t] * h_new + (1 - mask[:, t]) * h
        return h

    def features(self, image: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        """画像 (B, 3, H, W) と数値 (B, vector_dim) → 特徴 (B, out_dim)。"""
        holding, lang = vector[:, :1], vector[:, 1:]
        l = self.encode_language(lang)
        h = image
        for k, stage in enumerate(self.stages):
            h = stage(h)
            if k >= 1:
                gamma, beta = self.film[k - 1](l).chunk(2, dim=-1)  # (B, lang_dim) → (B, C) が 2 つ
                h = h * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = torch.relu(self.fc(torch.relu(h).flatten(1)))  # (B, C, H', W') → (B, C·H'·W') → (B, image_dim)
        return torch.cat([h, holding, l], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """1 行の観測 (B, 3·H·W + vector_dim) → 特徴 (B, out_dim)。"""
        hw = self.image_hw
        image = x[:, :self.image_size].reshape(-1, 3, hw, hw)  # (B, 3·H·W) → (B, 3, H, W)
        return self.features(image, x[:, self.image_size:])
