"""exp00010 の段 2a: 学習中のモデルの実写での伸びを報酬に、場面の作り方(SceneParams)を PPO の方策で選ぶ。

Learning to Simulate(Ruiz ら 2019)と同じ考え方で、1 回の学習の中で方策も学ぶ(学習を何本も回さない)。
- 1 ラウンド = 分割した学習の --teacher-round 回の更新。ラウンドの初めに方策が場面の分布の中心(行動)を 1 つ選び、
  そのラウンドの学習のフレームはその分布だけから作る
- 報酬 = そのラウンドの間の、報酬用の実写(Laboro の train のうち、実写の val・test と重ならない画像)での
  クラスを区別しない mask AP の伸び(AP の点、つまり 100 倍)。足し合わせると学習の最後の AP になる
- 観測 = 学習の進み具合(0〜1)、報酬用の実写での AP・AP50・AP(小・中・大)、直前の報酬

行動は 19 次元の実数 z。各項目は「版 3 の既定値に当たる値 + z」をシグモイド(天気はソフトマックス)で範囲に写す。
方策の平均は最初ほぼ 0 なので、学び始めは版 3 のランダムな場面の周りを探す。
カメラの距離・高さ・画角は、中心を方策が決め、場面ごとに版 3 と同じ幅の一様乱数(seed で決まる)を足す。
"""
from __future__ import annotations

import math
import random

import numpy as np
import torch

from lib_common.algorithms.ppo import PPOHyperParams, compute_gae, ppo_update
from lib_common.models.mlp_actor_critic import ActorCritic

# 確率などの項目: (名前, 下限, 上限, 版 3 の既定値)
SCALARS = [
    ("one_row_prob", 0.0, 1.0, 0.5), ("empty_prob", 0.0, 0.3, 0.05), ("closeup_prob", 0.0, 0.6, 0.15),
    ("far_prob", 0.0, 0.5, 0.1), ("cherry_prob", 0.0, 1.0, 0.3), ("harvested_prob", 0.0, 1.0, 0.5),
    ("curled_prob", 0.0, 0.5, 0.08), ("yellow_max", 0.0, 1.0, 0.6), ("deleaf_max", 0.2, 1.5, 1.1),
    ("ripeness_shift", -0.4, 0.4, 0.0), ("sun_scale", 0.4, 2.0, 1.0),
]
# カメラ: (名前, 中心の下限, 中心の上限, 場面ごとの幅, 値の下限, 値の上限)。中心が真ん中のとき、版 3 の一様乱数と同じ
CAMERA = [("cam_dist", 0.45, 1.1, 0.65, 0.3, 1.4), ("cam_height", 0.6, 1.8, 1.2, 0.4, 2.0), ("fov", 50.0, 70.0, 20.0, 40.0, 80.0)]
N_WEATHER = 5  # sunny, cloudy, rainy, dawn_dusk, night_lamp(版 3 は等確率)
ACT_DIM = len(SCALARS) + len(CAMERA) + N_WEATHER
OBS_KEYS = ["AP", "AP50", "APs", "APm", "APl"]
OBS_DIM = 1 + len(OBS_KEYS) + 1


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def to_params(z: np.ndarray) -> dict:
    """行動 z(形 (ACT_DIM,))→ 場面の分布の中心(SceneParams の項目名 → 値。カメラは中心)。z = 0 が版 3 の既定。"""
    out, i = {}, 0
    for name, lo, hi, d in SCALARS:
        out[name] = lo + (hi - lo) * _sigmoid(_logit((d - lo) / (hi - lo)) + float(z[i]))
        i += 1
    for name, lo, hi, *_ in CAMERA:
        out[name] = lo + (hi - lo) * _sigmoid(float(z[i]))  # 既定は中心の範囲の真ん中
        i += 1
    w = np.exp(z[i:i + N_WEATHER] - z[i:i + N_WEATHER].max())
    out["weather"] = [float(v) for v in w / w.sum()]
    return out


def ap_obs(progress: float, ap: dict, prev_reward: float) -> np.ndarray:
    """観測: 進み具合、報酬用の実写での AP の 5 つ(0〜1 のまま)、直前の報酬(AP の点)。"""
    return np.array([progress, *[max(0.0, ap[k]) for k in OBS_KEYS], prev_reward], dtype=np.float32)


class SceneTeacher:
    """ラウンドごとに場面の分布を選び、報酬を受けて PPO で方策を更新する。

    Args:
        rollout: 方策を 1 回更新するまでに集めるラウンドの数。
        lr: 方策・価値の学習率(CleanRL の既定)。
        seed: 方策の乱数の種。
    """

    def __init__(self, rollout: int = 10, lr: float = 3e-4, seed: int = 0, obs_dim: int = OBS_DIM,
                 hp: PPOHyperParams | None = None):
        torch.manual_seed(seed)
        self.model = ActorCritic(obs_dim, ACT_DIM)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        # 1 本の学習 = 1 つの長いエピソード。ラウンドの数が少ないので、ミニバッチは 2 つ
        # (優位度をミニバッチの中で標準化するので、1 つのミニバッチに 2 個以上入るようにする)
        self.hp = hp or PPOHyperParams(num_minibatches=max(1, min(2, rollout // 4)))
        self.rollout = rollout
        self.round, self.params = -1, to_params(np.zeros(ACT_DIM))
        self.seed_round: dict[int, int] = {}  # 場面の seed → その設定を求めたラウンド
        self.buf: list[tuple] = []  # (観測, 行動, 対数確率, 価値, 報酬)
        self.last = None  # 今のラウンドの (観測, 行動, 対数確率, 価値)

    def act(self, obs: np.ndarray) -> dict:
        """新しいラウンドを始める: 方策から行動を引き、場面の分布の中心を返す。"""
        x = torch.from_numpy(obs)[None]
        self.model.obs_rms.update(x)  # 観測の正規化の平均・分散を、集めた観測で更新する(CleanRL の NormalizeObservation と同じ)
        with torch.no_grad():
            a, logp, _, v = self.model.get_action_and_value(x)
        self.last = (obs, a[0].numpy(), float(logp), float(v))
        self.params = to_params(self.last[1])
        self.round += 1
        return self.params

    def give_reward(self, reward: float, next_obs: np.ndarray, done: bool = False) -> dict | None:
        """今のラウンドの報酬を受ける。rollout 個たまったら方策を更新し、その記録を返す(学習の最後は、もう使わないので更新しない)。"""
        self.buf.append((*self.last, reward))
        if len(self.buf) < self.rollout or done:
            return None
        obs, act, logp, val, rew = (torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*self.buf))
        with torch.no_grad():
            next_value = self.model.get_value(torch.from_numpy(next_obs)[None])
        # 形 (ラウンドの数, 環境の数 1)。エピソードの最初はこの塊の中にない(学習の最初のラウンドは前の塊がない)
        adv, ret = compute_gae(rew[:, None], val[:, None], torch.zeros(len(rew), 1), next_value,
                               torch.zeros(1), self.hp.gamma, self.hp.gae_lambda)
        stats = ppo_update(self.model, self.opt, self.hp, obs, act, logp, adv.flatten(), ret.flatten(), val)
        self.buf = []
        return stats

    def scene_fn(self, seed: int) -> dict:
        """seed の場面の設定: 今の中心 + カメラは場面ごとの一様乱数(seed で決まる)。"""
        self.seed_round[seed] = self.round
        rng, p = random.Random(seed), dict(self.params)
        for name, _, _, width, lo, hi in CAMERA:
            p[name] = min(hi, max(lo, p[name] + (rng.random() - 0.5) * width))
        return p


class PolicyMixScenes:
    """段 2b の学習の場面: 場面ごとに、保存した方策のどれかを seed で選び、その方策の分布から設定を引く。

    Args:
        paths: 方策(scene_policy.py が保存した policy_*.pt)のパスの並び。
    """

    def __init__(self, paths: list):
        self.models = []
        for path in paths:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            m = ActorCritic(ck["obs_dim"], ACT_DIM)
            m.load_state_dict(ck["model"])
            self.models.append(m.eval())
        self.counts = [0] * len(self.models)

    @torch.no_grad()
    def scene_fn(self, seed: int) -> dict:
        rng = random.Random(seed)
        k = rng.randrange(len(self.models))
        self.counts[k] += 1
        m = self.models[k]
        x = m.obs_rms(torch.zeros(1, m.obs_rms.mean.shape[0]))  # 観測は 1 つの定数(bandit)
        mean, std = m.actor_mean(x)[0], torch.exp(m.actor_logstd[0])
        z = mean + std * torch.randn(ACT_DIM, generator=torch.Generator().manual_seed(seed))
        p = to_params(z.numpy())
        for name, _, _, width, lo, hi in CAMERA:
            p[name] = min(hi, max(lo, p[name] + (rng.random() - 0.5) * width))
        return p
