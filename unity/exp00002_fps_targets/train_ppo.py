"""exp00002: 一人称視点の画像だけを見て的を探して撃つ課題を、timm の軽い画像モデル + PPO で学習する。

PPO の手順と既定値は、画像を入力にする標準的な実装(CleanRL の ppo_atari、行動の枝が複数なので
ppo_multidiscrete の扱い)に合わせる: GAE(λ=0.95)、方策の比のクリップ(0.1)、価値の損失のクリップ、
優位度の正規化、学習率の線形減衰、勾配のノルムのクリップ(0.5)、エントロピーの係数 0.01、
1 回の更新で 1024 ステップ分のデータを 4 回・4 分割のミニバッチで使う。
CleanRL の ppo_atari との違い:
- 環境の数と 1 回の収集の長さ: 8 環境 × 128 ステップの代わりに 16 環境 × 64 ステップ(データの数 1024 は同じ)。
  方策の推論は 1 回あたりの固定の時間が大きいので、1 回でまとめて進める環境を増やして速くする
- 画像の部分: Nature CNN の代わりに timm の軽い画像モデル(ImageNet で事前学習した重みから始める)。
  BatchNorm の統計は固定する(lib_common/models/vision_actor_critic.py)
- 画像: 84 x 84 の RGB を 1 枚(白黒にしない、フレームを重ねない。重ねる・記憶を持たせるのは後の比較)
- 報酬: クリップしない(当てると +1、外すと -0.05 で、もともと小さい)
- エピソードが時間で打ち切られたとき、打ち切られた時点の価値を報酬に足す(exp00001 と同じ)

評価: 学習中に一定の間隔で、最も確率が高い行動で val・test の環境(学習とは別の乱数の種)を回し、
1 エピソード(50 秒)で当てた数の平均を測る。val の平均が最も高い時点の重みを best として残し、
学習の最後に best の重みで test を大きめのエピソード数で測って、ONNX に書き出す。

使い方:
    .venv/bin/python -u unity/exp00002_fps_targets/train_ppo.py --run-name mnv4s_ppo --build <exe のパス>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib_common.algorithms.ppo import PPOHyperParams, compute_gae, ppo_update  # noqa: E402
from lib_common.envs.unity_gym import make_vec_env  # noqa: E402
from lib_common.export.mlagents_onnx import export_discrete  # noqa: E402
from lib_common.models.vision_actor_critic import MultiDiscreteActorCritic, TimmEncoder  # noqa: E402
from lib_common.run_log import log  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent

# 環境ごとの乱数の種の始まり。学習・val・test で重ならないように離す
TRAIN_SEED, VAL_SEED, TEST_SEED = 0, 10_000, 20_000


@dataclass
class Config:
    """学習の設定。既定値は CleanRL の ppo_atari と同じ(画像の部分・総ステップ数を除く)。"""

    run_name: str = "mnv4s_ppo"
    build: str = ""  # Windows 向けのビルドの exe(WSL から見たパス)
    backbone: str = "mobilenetv4_conv_small.e2400_r224_in1k"
    pretrained: bool = True
    image_size: int = 84
    total_steps: int = 2_000_000  # 全環境の行動の回数の合計(1 回の行動 = 0.1 秒)
    num_envs: int = 16
    num_steps: int = 64
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    clip_coef: float = 0.1
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    eval_interval: int = 50  # 何回の更新ごとに評価するか(1 回の更新 = 1024 ステップ)
    eval_envs: int = 8
    eval_episodes: int = 16  # 学習中の val・test のエピソード数(1 エピソード = 500 ステップ)
    final_test_episodes: int = 100  # 最後に best の重みで測る test のエピソード数
    seed: int = 1
    finalize_only: bool = False  # 学習を途中で止めたとき: 学習せず、run の best.pt で最後の test と書き出しだけ行う


def to_float(obs: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 の画像 (B, 3, H, W) を 0〜1 の float にする(Unity の推論のときの入力と同じ範囲)。"""
    return torch.as_tensor(obs, device=device).float() / 255.0


@torch.no_grad()
def evaluate(model: MultiDiscreteActorCritic, envs: gym.vector.VectorEnv, episodes: int, seed: int,
             device: torch.device) -> dict:
    """最も確率が高い行動で episodes 回のエピソードを回し、当てた数などの平均を返す。

    当てた数 = エピソードの中の +1 の報酬の回数。撃った数 = 報酬が 0 でない行動の回数
    (当たると +1、外すと -0.05。1 回の行動で撃つのは多くても 1 回)。命中率 = 当てた数の合計 / 撃った数の合計。
    """
    model.eval()
    obs, _ = envs.reset(seed=seed)
    hits, shots, returns = [], [], []
    ep_hits = np.zeros(envs.num_envs)
    ep_shots = np.zeros(envs.num_envs)
    ep_ret = np.zeros(envs.num_envs)
    while len(hits) < episodes:
        action = model.greedy_action(to_float(obs, device)).cpu().numpy()
        obs, reward, terminated, truncated, _ = envs.step(action)
        ep_hits += reward > 0.5
        ep_shots += reward != 0
        ep_ret += reward
        for i in np.flatnonzero(terminated | truncated):
            hits.append(ep_hits[i])
            shots.append(ep_shots[i])
            returns.append(ep_ret[i])
            ep_hits[i] = ep_shots[i] = ep_ret[i] = 0
    model.train()
    hits, shots, returns = (np.array(v[:episodes]) for v in (hits, shots, returns))
    return {"hits": round(float(hits.mean()), 3), "hits_std": round(float(hits.std()), 3),
            "shots": round(float(shots.mean()), 2),
            "accuracy": round(float(hits.sum() / max(shots.sum(), 1)), 4),
            "return": round(float(returns.mean()), 3),
            "episodes": episodes}


def finalize(cfg: Config, run_dir: Path, log_path: Path, device: torch.device) -> None:
    """学習を途中で止めた run の best.pt で、学習の最後と同じ test の測定と ONNX の書き出しを行う。"""
    t0 = time.time()
    train_cfg = json.loads((run_dir / "config.json").read_text())  # 学習のときの設定(画像モデルの名前など)
    test_envs = make_vec_env(cfg.build, train_cfg["eval_envs"], seed=TEST_SEED, base_worker_id=0,
                             graphics=True, uint8_visual=True)
    branches = [int(n) for n in test_envs.single_action_space.nvec]
    encoder = TimmEncoder(train_cfg["backbone"], train_cfg["image_size"], pretrained=False)
    model = MultiDiscreteActorCritic(encoder, branches).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    evals = [r for r in records if r["event"] == "eval"]
    best_val = max(r["val"]["hits"] for r in evals)
    final = evaluate(model, test_envs, train_cfg["final_test_episodes"], TEST_SEED, device)
    export_discrete(model, train_cfg["image_size"], str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best", "best_val_hits": best_val,
                   "stopped_at_step": records[-1].get("global_step"),
                   "test": final, "minutes": round((time.time() - t0) / 60, 1)})
    test_envs.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    for name, value in asdict(Config()).items():
        kind = (lambda s: s.lower() in ("1", "true")) if isinstance(value, bool) else type(value)
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=value)
    cfg = Config(**vars(parser.parse_args()))

    run_dir = EXP_DIR / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda")
    if cfg.finalize_only:
        finalize(cfg, run_dir, log_path, device)
        return
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))

    t0 = time.time()
    # 学習・val・test の環境(どれも Windows の Unity を窓なしで起動し、GPU で画像を描く)
    env_kwargs = dict(graphics=True, uint8_visual=True)
    envs = make_vec_env(cfg.build, cfg.num_envs, seed=TRAIN_SEED, base_worker_id=0, **env_kwargs)
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    val_envs = make_vec_env(cfg.build, cfg.eval_envs, seed=VAL_SEED, base_worker_id=cfg.num_envs, **env_kwargs)
    test_envs = make_vec_env(cfg.build, cfg.eval_envs, seed=TEST_SEED,
                             base_worker_id=cfg.num_envs + cfg.eval_envs, **env_kwargs)
    log(log_path, {"event": "envs_ready", "seconds": round(time.time() - t0, 1)})

    branches = [int(n) for n in envs.single_action_space.nvec]
    obs_shape = envs.single_observation_space.shape  # (3, 84, 84)
    encoder = TimmEncoder(cfg.backbone, cfg.image_size, pretrained=cfg.pretrained)
    model = MultiDiscreteActorCritic(encoder, branches).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    log(log_path, {"event": "model", "params": sum(p.numel() for p in model.parameters()),
                   "branches": branches, "obs_shape": list(obs_shape)})

    hp = PPOHyperParams(**{k: getattr(cfg, k) for k in PPOHyperParams.__dataclass_fields__})
    batch_size = cfg.num_envs * cfg.num_steps
    num_updates = cfg.total_steps // batch_size

    # 1 回の収集分の記録。形 (num_steps, num_envs, ...)。画像は uint8 のまま GPU に置く
    obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs) + obs_shape, dtype=torch.uint8, device=device)
    act_buf = torch.zeros((cfg.num_steps, cfg.num_envs, len(branches)), dtype=torch.long, device=device)
    logp_buf = torch.zeros(cfg.num_steps, cfg.num_envs, device=device)
    rew_buf = torch.zeros(cfg.num_steps, cfg.num_envs, device=device)
    done_buf = torch.zeros(cfg.num_steps, cfg.num_envs, device=device)
    val_buf = torch.zeros(cfg.num_steps, cfg.num_envs, device=device)

    next_obs, _ = envs.reset(seed=TRAIN_SEED)
    next_obs = torch.as_tensor(next_obs, device=device)
    next_done = torch.zeros(cfg.num_envs, device=device)
    global_step = 0
    best_val: float | None = None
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
            with torch.no_grad():
                action, logp, _, value = model.get_action_and_value(to_float(next_obs, device))
            act_buf[step], logp_buf[step], val_buf[step] = action, logp, value

            obs_np, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            reward = torch.as_tensor(reward, dtype=torch.float32, device=device)
            # 打ち切られた環境は、打ち切られた時点の観測の価値を報酬に足す(その先も続いたとみなす)
            if truncated.any():
                final_obs = np.stack([info["final_obs"][i] for i in np.flatnonzero(truncated)])
                with torch.no_grad():
                    final_value = model.get_value(to_float(final_obs, device))
                reward[torch.as_tensor(truncated, device=device)] += cfg.gamma * final_value
            rew_buf[step] = reward
            next_obs = torch.as_tensor(obs_np, device=device)
            next_done = torch.as_tensor(terminated | truncated, dtype=torch.float32, device=device)

            if "episode" in info:
                for i in np.flatnonzero(info["_episode"]):
                    recent_returns.append(float(info["episode"]["r"][i]))
        seconds_collect = time.time() - t_collect

        # ---- GAE で優位度と目標の価値を求める ----
        t_update = time.time()
        with torch.no_grad():
            next_value = model.get_value(to_float(next_obs, device))
        advantages, returns = compute_gae(rew_buf, val_buf, done_buf, next_value, next_done,
                                          cfg.gamma, cfg.gae_lambda)

        # ---- 更新: 集めたデータを update_epochs 回、ミニバッチに分けて使う ----
        # 画像は uint8 のまま並べ、ミニバッチごとに 0〜1 の float にする
        stats = ppo_update(model, optimizer, hp,
                           obs_buf.reshape((batch_size,) + obs_shape),  # (num_steps, num_envs, 3, H, W) → (batch, 3, H, W)
                           act_buf.reshape(batch_size, len(branches)), logp_buf.reshape(batch_size),
                           advantages.reshape(batch_size), returns.reshape(batch_size), val_buf.reshape(batch_size),
                           obs_transform=lambda x: to_float(x, device))
        seconds_update = time.time() - t_update

        record = {
            "event": "train", "update": update, "global_step": global_step,
            "train_return": round(float(np.mean(recent_returns)), 4) if recent_returns else None,
            "train_episodes": len(recent_returns),
            **stats,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds_collect": round(seconds_collect, 2), "seconds_update": round(seconds_update, 2),
            "steps_per_sec": round(global_step / (time.time() - t_start)),
        }
        recent_returns = []
        log(log_path, record)

        # ---- 評価: val で best を選び、test も同じ間隔で記録する ----
        if update % cfg.eval_interval == 0 or update == num_updates:
            t_eval = time.time()
            torch.cuda.empty_cache()
            val = evaluate(model, val_envs, cfg.eval_episodes, VAL_SEED, device)
            test = evaluate(model, test_envs, cfg.eval_episodes, TEST_SEED, device)
            torch.cuda.empty_cache()
            is_best = best_val is None or val["hits"] > best_val
            if is_best:
                best_val = val["hits"]
                torch.save(model.state_dict(), run_dir / "best.pt")
            log(log_path, {"event": "eval", "update": update, "global_step": global_step,
                           "val": val, "test": test, "is_best": is_best,
                           "seconds_eval": round(time.time() - t_eval, 1)})

    torch.save(model.state_dict(), run_dir / "last.pt")

    # ---- 最後に best の重みで test を測り、ONNX に書き出す ----
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    final = evaluate(model, test_envs, cfg.final_test_episodes, TEST_SEED, device)
    export_discrete(model, cfg.image_size, str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best", "best_val_hits": best_val,
                   "test": final, "minutes": round((time.time() - t0) / 60, 1)})

    envs.close()
    val_envs.close()
    test_envs.close()


if __name__ == "__main__":
    main()
