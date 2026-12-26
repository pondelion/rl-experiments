"""exp00003: exp00002 の課題(一人称視点の画像だけで的を撃つ)で、方策に記憶を持たせる効果を比べる。

元: exp00002 の train_ppo.py(timm の軽い画像モデル + PPO、CleanRL の ppo_atari に合わせたもの)。
元との違い:
- --memory で記憶の持たせ方を選ぶ(1 つの run で変えるのはこれだけ):
  - none: 記憶なし(元と同じ、画像 1 枚)
  - stack4: 直近 4 枚の画像を重ねて入れる。重ねるのは Unity の側(ML-Agents の StackingSensor、
    起動の引数 -frameStack 4)で、ブラウザのデモでも同じものが動く。画像モデルの最初の畳み込みを 12 チャンネルにする
  - lstm: 画像の特徴を LSTM(隠れ状態 128)に通す。CleanRL の ppo_atari_lstm と同じく、LSTM の状態は環境ごとに持ち、
    エピソードの始めで 0 に戻す。更新のミニバッチは環境の単位で分ける(lib_common/algorithms/ppo.py)
- --stack-init latest: stack4 の最初の畳み込みを、一番新しい画像だけに事前学習の重みを入れ、古い画像は 0 にして始める
  (既定の repeat は timm の既定で、事前学習の重みを 4 枚に同じだけ分ける)
- 学習の長さ: 60 万回の行動(元の予定は 200 万回。元は 15 万回で当てた数が 60 前後になり、26 万回から横ばいだった)
- --worker-offset: 2 つの run を同時に動かすとき、Unity との通信のポートをずらす
- 途中で止める: run のフォルダに STOP というファイルを置くと、次の評価の後で学習を終え、best の重みで test を測る
- BatchNorm の統計は、モデルを作った直後から固定される(lib_common の修正。元は最初の評価までの 50 回の更新で
  固定されておらず、バッチの統計を使い、統計も書き換えていた)。none もこの修正の後で学習し直す

使い方:
    .venv/bin/python -u unity/exp00003_fps_memory/train_ppo.py --run-name lstm_s1 --memory lstm --build <exe のパス>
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
from lib_common.algorithms.ppo import PPOHyperParams, compute_gae, ppo_update, ppo_update_recurrent  # noqa: E402
from lib_common.envs.unity_gym import make_vec_env  # noqa: E402
from lib_common.export.mlagents_onnx import export_discrete  # noqa: E402
from lib_common.models.vision_actor_critic import (  # noqa: E402
    MultiDiscreteActorCritic, RecurrentMultiDiscreteActorCritic, TimmEncoder)
from lib_common.run_log import log  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent

# 環境ごとの乱数の種の始まり。学習・val・test で重ならないように離す
TRAIN_SEED, VAL_SEED, TEST_SEED = 0, 10_000, 20_000


@dataclass
class Config:
    """学習の設定。既定値は CleanRL の ppo_atari と同じ(画像の部分・総ステップ数を除く)。"""

    run_name: str = "none_s1"
    build: str = ""  # Windows 向けのビルドの exe(WSL から見たパス)
    memory: str = "none"  # 記憶の持たせ方: none / stack4 / lstm
    lstm_hidden: int = 128  # lstm のときの隠れ状態の次元(CleanRL の ppo_atari_lstm と同じ)
    stack_init: str = "repeat"  # stack4 の最初の畳み込みの初期値: repeat(timm の既定)/ latest(新しい画像だけ)
    worker_offset: int = 0  # Unity との通信のポートの番号の始まり(同時に動かす run ごとにずらす)
    backbone: str = "mobilenetv4_conv_small.e2400_r224_in1k"
    pretrained: bool = True
    image_size: int = 84
    total_steps: int = 600_000  # 全環境の行動の回数の合計(1 回の行動 = 0.1 秒)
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


def frame_stack(memory: str) -> int:
    """重ねる画像の枚数。"""
    return 4 if memory == "stack4" else 1


def make_envs(cfg: Config | dict, num_envs: int, seed: int, base_worker_id: int) -> gym.vector.VectorEnv:
    """Windows の Unity を窓なしで起動し、GPU で画像を描く環境を num_envs 個作る。stack4 なら Unity の側で画像を重ねる。"""
    get = cfg.get if isinstance(cfg, dict) else lambda k: getattr(cfg, k)
    return make_vec_env(get("build"), num_envs, seed=seed, base_worker_id=get("worker_offset") + base_worker_id,
                        graphics=True, uint8_visual=True,
                        extra_args=("-frameStack", str(frame_stack(get("memory")))))


def make_model(memory: str, backbone: str, image_size: int, pretrained: bool, branches: list[int],
               lstm_hidden: int, stack_init: str = "repeat") -> MultiDiscreteActorCritic:
    """記憶の持たせ方に合わせて、方策・価値のネットワークを作る。"""
    encoder = TimmEncoder(backbone, image_size, pretrained=pretrained, in_frames=frame_stack(memory),
                          stack_init=stack_init)
    if memory == "lstm":
        return RecurrentMultiDiscreteActorCritic(encoder, branches, hidden=lstm_hidden)
    return MultiDiscreteActorCritic(encoder, branches)


@torch.no_grad()
def evaluate(model: MultiDiscreteActorCritic, envs: gym.vector.VectorEnv, episodes: int, seed: int,
             device: torch.device) -> dict:
    """最も確率が高い行動で episodes 回のエピソードを回し、当てた数などの平均を返す。

    当てた数 = エピソードの中の +1 の報酬の回数。撃った数 = 報酬が 0 でない行動の回数
    (当たると +1、外すと -0.05。1 回の行動で撃つのは多くても 1 回)。命中率 = 当てた数の合計 / 撃った数の合計。
    LSTM を持つ方策は、環境ごとに状態を持ち、エピソードの始めで 0 に戻す(Unity の Agent と同じ)。
    """
    model.eval()
    recurrent = isinstance(model, RecurrentMultiDiscreteActorCritic)
    obs, _ = envs.reset(seed=seed)
    if recurrent:
        state = model.initial_state(envs.num_envs, device)
        done = torch.zeros(envs.num_envs, device=device)
    hits, shots, returns = [], [], []
    ep_hits = np.zeros(envs.num_envs)
    ep_shots = np.zeros(envs.num_envs)
    ep_ret = np.zeros(envs.num_envs)
    while len(hits) < episodes:
        if recurrent:
            action, state = model.greedy_action(to_float(obs, device), state, done)
        else:
            action = model.greedy_action(to_float(obs, device))
        obs, reward, terminated, truncated, _ = envs.step(action.cpu().numpy())
        if recurrent:
            done = torch.as_tensor(terminated | truncated, dtype=torch.float32, device=device)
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
    train_cfg = json.loads((run_dir / "config.json").read_text())  # 学習のときの設定(記憶の持たせ方・画像モデルなど)
    env_cfg = {**train_cfg, "build": cfg.build, "worker_offset": cfg.worker_offset}
    test_envs = make_envs(env_cfg, train_cfg["eval_envs"], seed=TEST_SEED, base_worker_id=0)
    branches = [int(n) for n in test_envs.single_action_space.nvec]
    model = make_model(train_cfg["memory"], train_cfg["backbone"], train_cfg["image_size"], False, branches,
                       train_cfg["lstm_hidden"]).to(device)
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
    # 学習・val・test の環境
    envs = make_envs(cfg, cfg.num_envs, seed=TRAIN_SEED, base_worker_id=0)
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    val_envs = make_envs(cfg, cfg.eval_envs, seed=VAL_SEED, base_worker_id=cfg.num_envs)
    test_envs = make_envs(cfg, cfg.eval_envs, seed=TEST_SEED, base_worker_id=cfg.num_envs + cfg.eval_envs)
    log(log_path, {"event": "envs_ready", "seconds": round(time.time() - t0, 1)})

    branches = [int(n) for n in envs.single_action_space.nvec]
    obs_shape = envs.single_observation_space.shape  # (3 * 重ねる枚数, 84, 84)
    model = make_model(cfg.memory, cfg.backbone, cfg.image_size, cfg.pretrained, branches,
                       cfg.lstm_hidden, cfg.stack_init).to(device)
    recurrent = cfg.memory == "lstm"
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
    if recurrent:
        lstm_state = model.initial_state(cfg.num_envs, device)  # 環境ごとの LSTM の状態 (h, c)
    global_step = 0
    best_val: float | None = None
    recent_returns: list[float] = []
    t_start = time.time()

    for update in range(1, num_updates + 1):
        if cfg.anneal_lr:
            optimizer.param_groups[0]["lr"] = cfg.lr * (1.0 - (update - 1.0) / num_updates)

        # ---- 収集: 今の方策で各環境を num_steps 回動かす ----
        t_collect = time.time()
        if recurrent:
            # 更新のときに、この収集の始めの状態から計算し直す
            initial_state = (lstm_state[0].clone(), lstm_state[1].clone())
        for step in range(cfg.num_steps):
            global_step += cfg.num_envs
            obs_buf[step] = next_obs
            done_buf[step] = next_done
            with torch.no_grad():
                if recurrent:
                    action, logp, _, value, lstm_state = model.get_action_and_value(
                        to_float(next_obs, device), lstm_state, next_done)
                else:
                    action, logp, _, value = model.get_action_and_value(to_float(next_obs, device))
            act_buf[step], logp_buf[step], val_buf[step] = action, logp, value

            obs_np, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            reward = torch.as_tensor(reward, dtype=torch.float32, device=device)
            # 打ち切られた環境は、打ち切られた時点の観測の価値を報酬に足す(その先も続いたとみなす)
            if truncated.any():
                idx = np.flatnonzero(truncated)
                final_obs = np.stack([info["final_obs"][i] for i in idx])
                with torch.no_grad():
                    if recurrent:
                        # 打ち切られた時点の観測は、今の観測の続き(状態は今のステップの後のもの)
                        sub = torch.as_tensor(idx, device=device)
                        final_value = model.get_value(to_float(final_obs, device),
                                                      (lstm_state[0][:, sub], lstm_state[1][:, sub]),
                                                      torch.zeros(len(idx), device=device))
                    else:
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
            if recurrent:
                next_value = model.get_value(to_float(next_obs, device), lstm_state, next_done)
            else:
                next_value = model.get_value(to_float(next_obs, device))
        advantages, returns = compute_gae(rew_buf, val_buf, done_buf, next_value, next_done,
                                          cfg.gamma, cfg.gae_lambda)

        # ---- 更新: 集めたデータを update_epochs 回、ミニバッチに分けて使う ----
        # 画像は uint8 のまま並べ、ミニバッチごとに 0〜1 の float にする
        if recurrent:
            # 時間の並びを保ったまま、環境の単位でミニバッチに分ける
            stats = ppo_update_recurrent(model, optimizer, hp, obs_buf, act_buf, logp_buf, advantages, returns,
                                         val_buf, done_buf, initial_state,
                                         obs_transform=lambda x: to_float(x, device))
        else:
            stats = ppo_update(model, optimizer, hp,
                               obs_buf.reshape((batch_size,) + obs_shape),  # (num_steps, num_envs, C, H, W) → (batch, C, H, W)
                               act_buf.reshape(batch_size, len(branches)), logp_buf.reshape(batch_size),
                               advantages.reshape(batch_size), returns.reshape(batch_size),
                               val_buf.reshape(batch_size), obs_transform=lambda x: to_float(x, device))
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
            # 途中で止める: run のフォルダに STOP というファイルを置くと、この評価の後で学習を終え、
            # いつもの最後の処理(best の重みで test・書き出し・環境を閉じる)に進む
            if (run_dir / "STOP").exists():
                log(log_path, {"event": "early_stop", "global_step": global_step})
                break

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
