"""exp00001: 球が箱まで転がって行く課題を、PyTorch で書いた PPO で学習する。

PPO の手順と既定値は、標準的な実装(CleanRL の ppo_continuous_action)に合わせる:
GAE(λ=0.95)、方策の比のクリップ(0.2)、価値の損失のクリップ、優位度の正規化、
学習率の線形減衰、勾配のノルムのクリップ(0.5)、行動のクリップ、報酬の正規化と ±10 のクリップ。
違いは次の 2 点:
- 観測の正規化をネットワークの中で行う(ONNX に一緒に入れて、Unity でも同じ正規化で推論するため)
- エピソードが上限のステップ数で打ち切られたとき、打ち切られた時点の価値を報酬に足す
  (打ち切りを「失敗の終了」と区別する標準的な扱い)

評価: 学習中に一定の間隔で、平均の行動(ばらつきなし)で val・test の環境(学習とは別の乱数の種)を回し、
目標に届いた割合(成功率)とエピソードの長さを測る。val の成功率が最も高い時点の重みを best として残し、
学習の最後に best の重みで test を大きめのエピソード数で測る。

使い方:
    .venv/bin/python -u unity/exp00001_hello_world/train_ppo.py --run-name ppo_default
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib_common.ppo import ActorCritic, export_onnx  # noqa: E402
from lib_common.unity_env import make_vec_env  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent
DEFAULT_BUILD = EXP_DIR.parent / "builds/exp00001/linux/HelloWorld.x86_64"

# 環境ごとの乱数の種の始まり。学習・val・test で重ならないように離す
TRAIN_SEED, VAL_SEED, TEST_SEED = 0, 10_000, 20_000


@dataclass
class Config:
    """学習の設定。既定値は CleanRL の ppo_continuous_action と同じ(環境の数・1 回の収集の長さを除く)。"""

    run_name: str = "ppo_default"
    build: str = str(DEFAULT_BUILD)
    total_steps: int = 500_000  # 全環境の行動の回数の合計
    num_envs: int = 8
    num_steps: int = 256  # 1 回の更新の前に、各環境で集める行動の回数(8 × 256 = 2048 で CleanRL の 1 回分と同じ)
    lr: float = 3e-4
    anneal_lr: bool = True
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
    hidden: int = 64
    eval_interval: int = 10  # 何回の更新ごとに評価するか
    eval_envs: int = 4
    eval_episodes: int = 32  # 学習中の val・test のエピソード数
    final_test_episodes: int = 200  # 最後に best の重みで測る test のエピソード数
    seed: int = 1
    torch_threads: int = 4


def log(path: Path, record: dict) -> None:
    """1 行 1 記録の JSON(壁時計の時刻つき)で追記し、画面にも出す。"""
    record = {"time": datetime.now().isoformat(timespec="seconds"), **record}
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)


@torch.no_grad()
def evaluate(model: ActorCritic, envs: gym.vector.VectorEnv, episodes: int, seed: int) -> dict:
    """平均の行動(ばらつきなし)で episodes 回のエピソードを回し、成功率と長さを返す。

    成功 = エピソードの報酬の合計が 1 以上(目標に届いた)。
    """
    obs, _ = envs.reset(seed=seed)
    returns, lengths = [], []
    ep_ret = np.zeros(envs.num_envs)
    ep_len = np.zeros(envs.num_envs, dtype=int)
    while len(returns) < episodes:
        mean = model.actor_mean(model.obs_rms(torch.as_tensor(obs, dtype=torch.float32)))
        action = torch.clamp(mean, -1, 1).numpy()
        obs, reward, terminated, truncated, _ = envs.step(action)
        ep_ret += reward
        ep_len += 1
        for i in np.flatnonzero(terminated | truncated):
            returns.append(ep_ret[i])
            lengths.append(ep_len[i])
            ep_ret[i], ep_len[i] = 0, 0
    returns, lengths = np.array(returns[:episodes]), np.array(lengths[:episodes])
    return {"success_rate": float((returns >= 1).mean()), "return": float(returns.mean()),
            "length": float(lengths.mean()), "episodes": episodes}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name, value in asdict(Config()).items():
        kind = (lambda s: s.lower() in ("1", "true")) if isinstance(value, bool) else type(value)
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=value)
    cfg = Config(**vars(parser.parse_args()))

    run_dir = EXP_DIR / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    device = torch.device("cpu")  # 小さな MLP なので CPU の方が速い

    t0 = time.time()
    # 学習の環境: 行動を ±1 に切り、報酬を正規化して ±10 に切る(エピソードの記録は正規化の前の報酬で取る)
    envs = make_vec_env(cfg.build, cfg.num_envs, seed=TRAIN_SEED, base_worker_id=0)
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    envs = gym.wrappers.vector.ClipAction(envs)
    envs = gym.wrappers.vector.NormalizeReward(envs, gamma=cfg.gamma)
    envs = gym.wrappers.vector.ClipReward(envs, -10, 10)
    val_envs = make_vec_env(cfg.build, cfg.eval_envs, seed=VAL_SEED, base_worker_id=cfg.num_envs)
    test_envs = make_vec_env(cfg.build, cfg.eval_envs, seed=TEST_SEED,
                             base_worker_id=cfg.num_envs + cfg.eval_envs)
    log(log_path, {"event": "envs_ready", "seconds": round(time.time() - t0, 1)})

    obs_dim = envs.single_observation_space.shape[0]
    act_dim = envs.single_action_space.shape[0]
    model = ActorCritic(obs_dim, act_dim, cfg.hidden).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    batch_size = cfg.num_envs * cfg.num_steps
    minibatch_size = batch_size // cfg.num_minibatches
    num_updates = cfg.total_steps // batch_size

    # 1 回の収集分の記録。形 (num_steps, num_envs, ...)
    obs_buf = torch.zeros(cfg.num_steps, cfg.num_envs, obs_dim)
    act_buf = torch.zeros(cfg.num_steps, cfg.num_envs, act_dim)
    logp_buf = torch.zeros(cfg.num_steps, cfg.num_envs)
    rew_buf = torch.zeros(cfg.num_steps, cfg.num_envs)
    done_buf = torch.zeros(cfg.num_steps, cfg.num_envs)
    val_buf = torch.zeros(cfg.num_steps, cfg.num_envs)

    next_obs, _ = envs.reset(seed=TRAIN_SEED)
    next_obs = torch.as_tensor(next_obs, dtype=torch.float32)
    next_done = torch.zeros(cfg.num_envs)
    global_step = 0
    best_val: tuple[float, float] | None = None
    recent_returns: list[float] = []
    t_start = time.time()

    for update in range(1, num_updates + 1):
        if cfg.anneal_lr:
            optimizer.param_groups[0]["lr"] = cfg.lr * (1.0 - (update - 1.0) / num_updates)

        # ---- 収集: 今の方策で各環境を num_steps 回動かす ----
        t_collect = time.time()
        for step in range(cfg.num_steps):
            global_step += cfg.num_envs
            obs_buf[step] = next_obs
            done_buf[step] = next_done
            model.obs_rms.update(next_obs)  # 観測の正規化の統計を更新(CleanRL の NormalizeObservation と同じく毎回)
            with torch.no_grad():
                action, logp, _, value = model.get_action_and_value(next_obs)
            act_buf[step], logp_buf[step], val_buf[step] = action, logp, value

            obs_np, reward, terminated, truncated, info = envs.step(action.numpy())
            reward = torch.as_tensor(reward, dtype=torch.float32)
            # 打ち切られた環境は、打ち切られた時点の観測の価値を報酬に足す(その先も続いたとみなす)
            if truncated.any():
                final_obs = np.stack([info["final_obs"][i] for i in np.flatnonzero(truncated)])
                with torch.no_grad():
                    final_value = model.get_value(torch.as_tensor(final_obs, dtype=torch.float32))
                reward[torch.as_tensor(truncated)] += cfg.gamma * final_value
            rew_buf[step] = reward
            next_obs = torch.as_tensor(obs_np, dtype=torch.float32)
            next_done = torch.as_tensor(terminated | truncated, dtype=torch.float32)

            if "episode" in info:
                for i in np.flatnonzero(info["_episode"]):
                    recent_returns.append(float(info["episode"]["r"][i]))

        # ---- GAE で優位度と目標の価値を求める ----
        with torch.no_grad():
            next_value = model.get_value(next_obs)
            advantages = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(cfg.num_envs)
            for t in reversed(range(cfg.num_steps)):
                if t == cfg.num_steps - 1:
                    next_nonterminal, next_values = 1.0 - next_done, next_value
                else:
                    next_nonterminal, next_values = 1.0 - done_buf[t + 1], val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * next_values * next_nonterminal - val_buf[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf
        seconds_collect = time.time() - t_collect

        # ---- 更新: 集めたデータを update_epochs 回、ミニバッチに分けて使う ----
        b_obs = obs_buf.reshape(batch_size, obs_dim)
        b_act = act_buf.reshape(batch_size, act_dim)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = advantages.reshape(batch_size)
        b_ret = returns.reshape(batch_size)
        b_val = val_buf.reshape(batch_size)
        clipfracs = []
        for _ in range(cfg.update_epochs):
            perm = torch.randperm(batch_size)
            for start in range(0, batch_size, minibatch_size):
                mb = perm[start:start + minibatch_size]
                _, new_logp, entropy, new_value = model.get_action_and_value(b_obs[mb], b_act[mb])
                log_ratio = new_logp - b_logp[mb]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())

                mb_adv = b_adv[mb]
                if cfg.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(-mb_adv * ratio,
                                    -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()

                if cfg.clip_vloss:
                    v_clipped = b_val[mb] + torch.clamp(new_value - b_val[mb], -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.max((new_value - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((new_value - b_ret[mb]) ** 2).mean()

                loss = pg_loss - cfg.ent_coef * entropy.mean() + cfg.vf_coef * v_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

        record = {
            "event": "train", "update": update, "global_step": global_step,
            "train_return": round(float(np.mean(recent_returns)), 4) if recent_returns else None,
            "train_episodes": len(recent_returns),
            "pg_loss": round(pg_loss.item(), 5), "v_loss": round(v_loss.item(), 5),
            "entropy": round(entropy.mean().item(), 4), "approx_kl": round(approx_kl.item(), 5),
            "clipfrac": round(float(np.mean(clipfracs)), 4),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds_collect": round(seconds_collect, 2),
            "steps_per_sec": round(global_step / (time.time() - t_start)),
        }
        recent_returns = []
        log(log_path, record)

        # ---- 評価: val で best を選び、test も同じ間隔で記録する ----
        if update % cfg.eval_interval == 0 or update == num_updates:
            val = evaluate(model, val_envs, cfg.eval_episodes, VAL_SEED)
            test = evaluate(model, test_envs, cfg.eval_episodes, TEST_SEED)
            # 成功率が高い方、同じならエピソードが短い(早く目標に着く)方を best にする
            score = (val["success_rate"], -val["length"])
            is_best = best_val is None or score > best_val
            if is_best:
                best_val = score
                torch.save(model.state_dict(), run_dir / "best.pt")
            log(log_path, {"event": "eval", "update": update, "global_step": global_step,
                           "val": val, "test": test, "is_best": is_best})

    torch.save(model.state_dict(), run_dir / "last.pt")

    # ---- 最後に best の重みで test を測り、ONNX に書き出す ----
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    final = evaluate(model, test_envs, cfg.final_test_episodes, TEST_SEED)
    export_onnx(model, obs_dim, str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best",
                   "best_val": {"success_rate": best_val[0], "length": -best_val[1]},
                   "test": final, "minutes": round((time.time() - t0) / 60, 1)})

    envs.close()
    val_envs.close()
    test_envs.close()


if __name__ == "__main__":
    main()
