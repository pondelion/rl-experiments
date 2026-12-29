"""PPO の学習の中心の部分(GAE と、方策・価値の更新)。

手順と既定値は、PPO の標準的な実装(CleanRL の ppo_continuous_action・ppo_atari)と同じ:
GAE、方策の比のクリップ、価値の損失のクリップ、優位度のミニバッチごとの正規化、勾配のノルムのクリップ。
データの集め方(環境の数・長さ)と評価は、実験ごとの学習スクリプトで決める。

モデルは get_action_and_value(観測, 行動) → (行動, 対数確率, エントロピー, 価値) を持てばよい
(models の ActorCritic・MultiDiscreteActorCritic)。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn


@dataclass
class PPOHyperParams:
    """PPO の更新の設定。既定値は CleanRL の ppo_continuous_action と同じ。"""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 10
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True


@torch.no_grad()
def compute_gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
                next_value: torch.Tensor, next_done: torch.Tensor,
                gamma: float, gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE で優位度と、価値の学習の目標を求める。

    Args:
        rewards, values, dones: 形 (ステップ数, 環境の数)。dones[t] は「ステップ t の観測がエピソードの最初か」
            (1 つ前のステップでエピソードが終わったか)。
        next_value, next_done: 集めた最後のステップの次の観測の価値と、その観測がエピソードの最初か。形 (環境の数,)。
        gamma: 割引率。
        gae_lambda: GAE の λ。

    Returns:
        優位度と、価値の目標(優位度 + 価値)。どちらも形 (ステップ数, 環境の数)。
    """
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(next_value)
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_nonterminal, next_values = 1.0 - next_done, next_value
        else:
            next_nonterminal, next_values = 1.0 - dones[t + 1], values[t + 1]
        delta = rewards[t] + gamma * next_values * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


def ppo_update(model: nn.Module, optimizer: torch.optim.Optimizer, hp: PPOHyperParams,
               obs: torch.Tensor, actions: torch.Tensor, logprobs: torch.Tensor,
               advantages: torch.Tensor, returns: torch.Tensor, values: torch.Tensor,
               obs_transform: Callable[[torch.Tensor], torch.Tensor] = lambda x: x) -> dict:
    """集めたデータを update_epochs 回、ミニバッチに分けて使い、方策と価値を更新する。

    Args:
        model: get_action_and_value を持つモデル。
        optimizer: モデルの最適化器。
        hp: PPO の更新の設定。
        obs, actions, logprobs, advantages, returns, values: 集めたデータを 1 列に並べたもの。先頭の次元がデータの数。
        obs_transform: ミニバッチの観測をモデルに入れる前の変換(例: uint8 の画像を 0〜1 の float にする)。

    Returns:
        最後のミニバッチの損失などの記録。
    """
    batch_size = obs.shape[0]
    clipfracs = []
    for _ in range(hp.update_epochs):
        perm = torch.randperm(batch_size, device=obs.device)
        # num_minibatches 個のほぼ等しい塊に分ける(割り切れるときは batch_size // num_minibatches ずつの従来の区切りと同じ。
        # 割り切れないとき、従来の区切りは余りの小さな塊を作り、1 個だけの塊では優位度の標準化の標準偏差が NaN になった)
        for mb in perm.tensor_split(hp.num_minibatches):
            _, new_logp, entropy, new_value = model.get_action_and_value(obs_transform(obs[mb]), actions[mb])
            stats = _minibatch_step(model, optimizer, hp, new_logp, entropy, new_value,
                                    logprobs[mb], advantages[mb], returns[mb], values[mb])
            clipfracs.append(stats.pop("clipfrac"))
    return {**stats, "clipfrac": round(float(np.mean(clipfracs)), 4)}


def ppo_update_recurrent(model: nn.Module, optimizer: torch.optim.Optimizer, hp: PPOHyperParams,
                         obs: torch.Tensor, actions: torch.Tensor, logprobs: torch.Tensor,
                         advantages: torch.Tensor, returns: torch.Tensor, values: torch.Tensor,
                         dones: torch.Tensor, initial_state: tuple[torch.Tensor, torch.Tensor],
                         obs_transform: Callable[[torch.Tensor], torch.Tensor] = lambda x: x) -> dict:
    """LSTM を持つモデルの更新(CleanRL の ppo_atari_lstm と同じ)。

    LSTM は時間の順に状態をつなぐので、データを 1 つずつばらばらに混ぜず、環境の単位でミニバッチに分ける
    (1 つのミニバッチ = num_envs / num_minibatches 個の環境の、収集した全ステップ)。各環境の状態は、
    収集を始めたときの状態から、集めたときと同じ順に計算し直す。

    Args:
        model: get_action_and_value(観測, 状態, done, 行動) → (行動, 対数確率, エントロピー, 価値, 状態) を持つモデル。
        optimizer, hp: ppo_update と同じ。
        obs, actions, logprobs, advantages, returns, values, dones: 形 (ステップ数, 環境の数, ...) のまま渡す。
            dones[t] は「ステップ t の観測がエピソードの始めか」。
        initial_state: 収集を始めたときの LSTM の状態 (h, c)、それぞれ (1, 環境の数, hidden)。
        obs_transform: ppo_update と同じ。

    Returns:
        最後のミニバッチの損失などの記録。
    """
    num_steps, num_envs = obs.shape[:2]
    envs_per_batch = num_envs // hp.num_minibatches
    flat = lambda x, envs: x[:, envs].flatten(0, 1)  # (T, N, ...) から環境を選んで (T * 選んだ数, ...) にする
    clipfracs = []
    for _ in range(hp.update_epochs):
        perm = torch.randperm(num_envs, device=obs.device)
        for start in range(0, num_envs, envs_per_batch):
            envs = perm[start:start + envs_per_batch]
            state = (initial_state[0][:, envs], initial_state[1][:, envs])
            _, new_logp, entropy, new_value, _ = model.get_action_and_value(
                obs_transform(flat(obs, envs)), state, flat(dones, envs), flat(actions, envs))
            stats = _minibatch_step(model, optimizer, hp, new_logp, entropy, new_value, flat(logprobs, envs),
                                    flat(advantages, envs), flat(returns, envs), flat(values, envs))
            clipfracs.append(stats.pop("clipfrac"))
    return {**stats, "clipfrac": round(float(np.mean(clipfracs)), 4)}


def _value_loss(new_value: torch.Tensor, old_values: torch.Tensor, returns: torch.Tensor,
                clip_coef: float, clip: bool) -> torch.Tensor:
    """価値の損失。clip なら、収集のときの価値から clip_coef より離れた分を使わない側と比べて大きい方をとる。"""
    if clip:
        v_clipped = old_values + torch.clamp(new_value - old_values, -clip_coef, clip_coef)
        return 0.5 * torch.max((new_value - returns) ** 2, (v_clipped - returns) ** 2).mean()
    return 0.5 * ((new_value - returns) ** 2).mean()


def _minibatch_step(model: nn.Module, optimizer: torch.optim.Optimizer, hp: PPOHyperParams,
                    new_logp: torch.Tensor, entropy: torch.Tensor, new_value: torch.Tensor,
                    old_logp: torch.Tensor, advantages: torch.Tensor, returns: torch.Tensor,
                    old_values: torch.Tensor) -> dict:
    """1 つのミニバッチで PPO の損失(方策の比のクリップ・価値の損失・エントロピー)を求め、1 回更新する。"""
    log_ratio = new_logp - old_logp
    ratio = log_ratio.exp()
    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).mean()
        clipfrac = ((ratio - 1.0).abs() > hp.clip_coef).float().mean().item()

    if hp.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    pg_loss = torch.max(-advantages * ratio,
                        -advantages * torch.clamp(ratio, 1 - hp.clip_coef, 1 + hp.clip_coef)).mean()

    if new_value.dim() == 2:
        # 価値が外発・内発の 2 つ(RND): CleanRL の ppo_rnd_envpool と同じく、外発は設定どおり(クリップあり)、
        # 内発はクリップなしで、2 つの損失を足す
        v_loss = (_value_loss(new_value[:, 0], old_values[:, 0], returns[:, 0], hp.clip_coef, hp.clip_vloss)
                  + _value_loss(new_value[:, 1], old_values[:, 1], returns[:, 1], hp.clip_coef, False))
    else:
        v_loss = _value_loss(new_value, old_values, returns, hp.clip_coef, hp.clip_vloss)

    loss = pg_loss - hp.ent_coef * entropy.mean() + hp.vf_coef * v_loss
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), hp.max_grad_norm)
    optimizer.step()
    return {"pg_loss": round(pg_loss.item(), 5), "v_loss": round(v_loss.item(), 5),
            "entropy": round(entropy.mean().item(), 4), "approx_kl": round(approx_kl.item(), 5),
            "clipfrac": clipfrac}
