"""Prioritized Level Replay(PLR、Jiang et al. 2021)。学習の伸びしろが大きい面(レベル)を優先して出す、自動のカリキュラム。

面の数がとても多い(ほぼ無限の)ときの形で、公式の実装(facebookresearch/dcd の level_sampler.py の
sample_full_distribution)と同じ手順にする。

- 面を出すとき: 保持している面の割合が rho 以上なら、確率 min(保持の割合, replay_prob) で保持している面から選び直し(再生)、
  そうでなければ面の分布から新しい面を出す。
- 再生の選び方: 点数の順位の重み (1 / 順位)^(1 / temperature) と、古さ(最後に出してからのエピソード数)の重みを、
  (1 - staleness_coef) : staleness_coef で混ぜた確率。
- 点数: エピソードの各ステップの「正の価値の誤差」(GAE の優位度を 0 で切ったもの)の平均(positive value loss)。
  学習のスクリプトがエピソードの終わりに update(面, 点数) を呼ぶ。保持している面なら点数を置き換え、新しい面なら保持に加える。
  保持が満杯なら、出る確率が最も低い面と比べ、その点数以上なら入れ替える。
"""

from __future__ import annotations

from typing import Callable

import numpy as np


class PrioritizedLevelReplay:
    """
    Args:
        new_level: 面の分布から新しい面を 1 つ選ぶ関数(乱数の生成器 → 面の番号)。
        buffer_size: 保持する面の数。
        replay_prob: 再生する確率の上限。
        rho: 再生を始める、保持の割合の下限。
        temperature: 点数の順位の重みの温度(小さいほど上位に偏る)。
        staleness_coef: 古さの重みを混ぜる割合。
        staleness_temperature: 古さの重みの温度(古さ^(1 / 温度))。
        seed: 乱数の種。
        weight_refresh: 選ぶ確率を何回の「出す・点数の更新」ごとに計算し直すか。1 なら毎回(公式と同じ)。
            保持がとても多いとき(数万面以上)は毎回の計算(並べ替え)が重いので、数百回ごとにする。
            その間の確率のずれは、保持の数に比べて小さい回数の分の古さ・点数の変化だけ。

    既定値は dcd の論文の設定(MiniGrid の PLR の設定)と同じ。
    """

    def __init__(self, new_level: Callable[[np.random.Generator], int], buffer_size: int = 4000,
                 replay_prob: float = 0.5, rho: float = 0.5, temperature: float = 0.1,
                 staleness_coef: float = 0.3, staleness_temperature: float = 1.0, seed: int = 0,
                 weight_refresh: int = 1) -> None:
        self.new_level = new_level
        self.size = buffer_size
        self.replay_prob = replay_prob
        self.rho = rho
        self.temperature = temperature
        self.staleness_coef = staleness_coef
        self.staleness_temperature = staleness_temperature
        self.rng = np.random.default_rng(seed)
        self.levels = np.full(buffer_size, -1, np.int64)
        self.scores = np.zeros(buffer_size)
        self.last_sampled = np.zeros(buffer_size, np.int64)  # 最後に出したときの、出した面の通し番号
        self.index: dict[int, int] = {}  # 面の番号 → 保持の位置
        self.filled = 0
        self.sample_count = 0  # これまでに出した面の数(古さを数える時計)
        self.replayed = 0
        self.weight_refresh = weight_refresh
        self._cache: np.ndarray | None = None  # 計算しておいた選ぶ確率
        self._cache_age = 0  # 計算してからの「出す・点数の更新」の回数
        self.issued_replay: dict[int, bool] = {}  # 出した面 → 再生で出したか(学習のスクリプトの記録用)

    @property
    def proportion_filled(self) -> float:
        return self.filled / self.size

    def weights(self) -> np.ndarray:
        """保持している面(先頭から filled 個)を再生で選ぶ確率。"""
        n = self.filled
        scores = self.scores[:n]
        # 点数の順位(高い方から 1, 2, ...)の重み
        ranks = np.empty(n)
        ranks[np.argsort(-scores, kind="stable")] = np.arange(1, n + 1)
        w = 1.0 / ranks ** (1.0 / self.temperature)
        w /= w.sum()
        if self.staleness_coef > 0:
            staleness = (self.sample_count - self.last_sampled[:n]).astype(np.float64) ** (1.0 / self.staleness_temperature)
            total = staleness.sum()
            staleness = staleness / total if total > 0 else np.full(n, 1.0 / n)
            w = (1 - self.staleness_coef) * w + self.staleness_coef * staleness
        return w

    def _weights(self) -> np.ndarray:
        """weights() を weight_refresh 回に 1 回だけ計算し直して返す(保持の先頭から、計算したときの数の面の分)。

        weight_refresh = 1 なら毎回計算し直し、公式と同じになる。
        """
        if self._cache is None or self._cache_age >= self.weight_refresh:
            self._cache = self.weights()
            self._evict = self._cache.copy()  # 追い出す面を選ぶ用(入れ替えた面に印を付ける)
            self._cache_age = 0
        self._cache_age += 1
        return self._cache

    def sample(self, n: int) -> list[int]:
        """次に出す面を n 個選ぶ。"""
        out = []
        for _ in range(n):
            p = self.proportion_filled
            if p >= self.rho and self.rng.random() < min(p, self.replay_prob):
                w = self._weights()
                i = int(self.rng.choice(len(w), p=w))
                self.last_sampled[i] = self.sample_count
                level, replay = int(self.levels[i]), True
                self.replayed += 1
            else:
                level, replay = int(self.new_level(self.rng)), False
            out.append(level)
            self.issued_replay[level] = replay
            self.sample_count += 1
        return out

    def update(self, level: int, score: float) -> None:
        """面 level のエピソードが終わったときの点数で、保持を更新する。"""
        i = self.index.get(level)
        if i is not None:
            self.scores[i] = score
            return
        if self.filled < self.size:
            i = self.filled
            self.filled += 1
        else:
            # 満杯: 再生で選ばれる確率が最も低い面と比べ、点数が以上なら入れ替える
            self._weights()
            i = int(np.argmin(self._evict))
            if self.scores[i] > score:
                return
            del self.index[int(self.levels[i])]
            self._evict[i] = np.inf  # 計算し直すまでの間に、入れ替えたばかりの面を続けて追い出さない
        self.levels[i] = level
        self.scores[i] = score
        self.last_sampled[i] = self.sample_count
        self.index[level] = i
