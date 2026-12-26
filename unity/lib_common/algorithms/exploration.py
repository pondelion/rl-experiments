"""探索のための内発的報酬(報酬が少ない課題で、まだ行っていない所へ行くと出す報酬)。

- RND(Random Network Distillation, Burda et al. 2019): 重みを固定した乱数のネットワーク(target)の出力を、
  学習するネットワーク(predictor)に真似させる。よく見た観測ほど真似が上手くなり、誤差が小さくなる。
  誤差を報酬にすると、学習の全体を通して珍しい観測ほど報酬が大きい(大域的な珍しさ)。
  CleanRL の ppo_rnd_envpool と同じ作り(観測の正規化、報酬を割引の和の標準偏差で割る、predictor の学習は
  データの 25% だけ使う)。
- E3B(Exploration via Elliptical Episodic Bonuses, Henaff et al. 2022): 観測を埋め込み φ にし、
  同じエピソードの中で今までに見た埋め込みの共分散 C = λI + Σ φφᵀ に対して、今の埋め込みの φᵀ C⁻¹ φ を報酬にする。
  今までの埋め込みが張らない向きの埋め込みほど大きい(エピソードの中での珍しさ。数え上げを連続の埋め込みに広げたもの)。
  φ は、続く 2 つの観測からその間の行動を当てる(逆モデル)ように学習し、行動に関係する特徴だけを持たせる。
  公式の実装(facebookresearch/e3b の minihack/torchbeast)と同じ: λ = 0.1、C⁻¹ を Sherman–Morrison の式で更新、
  エピソードの最初の観測の報酬は 0。
- E3B × RND(Henaff et al. 2023, 大域と エピソードの珍しさの組み合わせ): 2 つの報酬の積。公式の e3b_noveld.py と同じく、
  RND の側は次の観測での誤差のノルム(2 乗しない)。
"""

from __future__ import annotations

import torch
from torch import nn

from ..models.layers import RunningMeanStd, layer_init


def mlp(in_dim: int, hidden: int, out_dim: int, layers: int = 2, activation=nn.ReLU) -> nn.Sequential:
    """全結合 layers 層(最後の層の後は活性化なし)。"""
    dims = [in_dim] + [hidden] * (layers - 1)
    modules: list[nn.Module] = []
    for a, b in zip(dims[:-1], dims[1:]):
        modules += [layer_init(nn.Linear(a, b)), activation()]
    modules.append(layer_init(nn.Linear(dims[-1], out_dim)))
    return nn.Sequential(*modules)


class RunningMoments:
    """スカラーの値の平均・分散を、まとまりが来るたびに更新しながら持つ(報酬の大きさをそろえる用)。"""

    def __init__(self, device: torch.device) -> None:
        self.mean = torch.zeros((), device=device)
        self.var = torch.ones((), device=device)
        self.count = torch.tensor(1e-4, device=device)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        batch_mean, batch_var, batch_count = x.mean(), x.var(unbiased=False), x.numel()
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        self.var = (self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total) / total
        self.count = total

    @property
    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var)


class RND(nn.Module):
    """RND の target・predictor と、観測の正規化(CleanRL の ppo_rnd_envpool と同じ)。

    観測は、学習の始めに集めた観測と、その後の観測で平均・分散を更新し、平均 0・分散 1 にそろえて ±5 に収めてから入れる。

    Args:
        obs_dim: 観測の次元数。
        hidden: 隠れ層の幅。
        out_dim: target・predictor の出力の次元数。
    """

    def __init__(self, obs_dim: int, hidden: int = 256, out_dim: int = 256) -> None:
        super().__init__()
        self.obs_rms = RunningMeanStd((obs_dim,), clip=5.0)
        # target は 2 層、predictor はそれより深い 3 層(CleanRL・論文と同じく、predictor を少し大きくする)
        self.target = mlp(obs_dim, hidden, out_dim, layers=2, activation=nn.LeakyReLU)
        self.predictor = mlp(obs_dim, hidden, out_dim, layers=3, activation=nn.LeakyReLU)
        for p in self.target.parameters():
            p.requires_grad_(False)

    def errors(self, obs: torch.Tensor) -> torch.Tensor:
        """生の観測 (B, obs_dim) → target と predictor の出力の差 (B, out_dim)。"""
        x = self.obs_rms(obs)
        return self.predictor(x) - self.target(x)

    @torch.no_grad()
    def squared_error(self, obs: torch.Tensor) -> torch.Tensor:
        """CleanRL の内発的報酬: 差の 2 乗の和の半分 (B,)。"""
        return self.errors(obs).pow(2).sum(-1) / 2

    @torch.no_grad()
    def error_norm(self, obs: torch.Tensor) -> torch.Tensor:
        """E3B × RND の大域の報酬: 差のノルム(2 乗しない) (B,)。"""
        return self.errors(obs).norm(dim=-1)

    def loss(self, obs: torch.Tensor, update_proportion: float = 0.25) -> torch.Tensor:
        """predictor の損失。データのうち update_proportion の割合だけを使う(CleanRL と同じ。学習が速すぎないように)。"""
        per_sample = self.errors(obs).pow(2).mean(-1)
        mask = (torch.rand(len(per_sample), device=obs.device) < update_proportion).float()
        return (per_sample * mask).sum() / mask.sum().clamp(min=1.0)


class RewardForwardFilter:
    """内発的報酬の割引の和を環境ごとに持つ(CleanRL の RND: この和の標準偏差で内発的報酬を割る)。"""

    def __init__(self, gamma: float) -> None:
        self.gamma = gamma
        self.rewems: torch.Tensor | None = None

    def update(self, rewards: torch.Tensor) -> torch.Tensor:
        self.rewems = rewards if self.rewems is None else self.rewems * self.gamma + rewards
        return self.rewems


class E3B(nn.Module):
    """E3B の埋め込み φ と逆モデル、エピソードの中の共分散の逆行列(環境ごと)。

    Args:
        obs_dim: 観測の次元数。
        branches: 行動の枝ごとの選択肢の数(逆モデルは枝ごとに当てる)。
        hidden: 隠れ層の幅。
        emb_dim: 埋め込みの次元数。
        ridge: 共分散の初期値 λI の λ(公式の既定 0.1)。
    """

    def __init__(self, obs_dim: int, branches: list[int], hidden: int = 256, emb_dim: int = 256,
                 ridge: float = 0.1) -> None:
        super().__init__()
        self.branches = list(branches)
        self.emb_dim = emb_dim
        self.ridge = ridge
        # 公式: 埋め込みは最後も ReLU、逆モデルは 2 つの埋め込みをつないで全結合 2 層
        self.embed = nn.Sequential(mlp(obs_dim, hidden, emb_dim, layers=2), nn.ReLU())
        self.inverse = mlp(2 * emb_dim, hidden, sum(branches), layers=2)
        self.cov_inverse: torch.Tensor | None = None  # 環境ごとの C⁻¹ (N, emb_dim, emb_dim)

    def reset_covariance(self, num_envs: int, device: torch.device) -> None:
        self.cov_inverse = torch.eye(self.emb_dim, device=device).repeat(num_envs, 1, 1) / self.ridge

    @torch.no_grad()
    def bonus(self, obs: torch.Tensor, episode_start: torch.Tensor) -> torch.Tensor:
        """今の観測 (N, obs_dim) の報酬 φᵀ C⁻¹ φ (N,) を求め、C に φφᵀ を足す。

        episode_start (N,) が 1 の環境は、先に C を λI に戻し、報酬を 0 にする(公式と同じ)。
        """
        start = episode_start.bool()
        if start.any():
            self.cov_inverse[start] = torch.eye(self.emb_dim, device=obs.device) / self.ridge
        h = self.embed(obs)  # (N, emb_dim)
        u = torch.bmm(self.cov_inverse, h.unsqueeze(-1)).squeeze(-1)  # C⁻¹ φ (N, emb_dim)
        b = (h * u).sum(-1)  # φᵀ C⁻¹ φ (N,)
        # Sherman–Morrison: (C + φφᵀ)⁻¹ = C⁻¹ - (C⁻¹φ)(C⁻¹φ)ᵀ / (1 + φᵀC⁻¹φ)
        self.cov_inverse -= torch.einsum("ni,nj->nij", u, u) / (1.0 + b).view(-1, 1, 1)
        return torch.where(start, torch.zeros_like(b), b)

    def loss(self, obs: torch.Tensor, next_obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """逆モデルの損失: 観測と次の観測の埋め込みから、その間の行動 (B, 枝の数) を当てる(枝ごとの交差エントロピーの和)。"""
        logits = self.inverse(torch.cat([self.embed(obs), self.embed(next_obs)], dim=-1))
        losses = [nn.functional.cross_entropy(l, a) for l, a in
                  zip(torch.split(logits, self.branches, dim=-1), actions.unbind(-1))]
        return torch.stack(losses).sum()
