"""exp00006: 毎回形の変わる周回コースを車で速く 1 周する方策を PPO(連続値の行動)で学習する。

元: exp00005 の train_ppo.py(多数の環境を 1 つの Unity に並べる並列環境、評価・記録・途中で止める仕組み)。
元との違い:
- 環境: 1 つの Unity にコースと車の組を tracks 個並べる(race_env.RaceVecEnv)。コースは Python が番号で決めて送る
  (学習 0〜999,999 からランダム、始める位置もランダム)。判断は 0.1 秒ごと(物理 0.02 秒 × 5)
- 行動: 連続値 2 つ(ハンドル、アクセル・ブレーキ)。正規分布から引き、Unity が ±1 に切る
- 方策: --obs ray は観測 18 個(光線 13 本の距離、前向き・横向きの速さ、ヨー角速度、直前の行動 2 つ)を
  lib_common の ActorCritic(CleanRL の ppo_continuous_action と同じ MLP 64 × 2、観測の正規化をネットワークの中に持つ)に入れる
- PPO の設定: CleanRL の ppo_continuous_action に合わせる(学習率 3e-4 を線形に下げる、エポック 10、
  エントロピー 0、GAE の λ 0.95、割引率 0.99)。1 回の更新のデータは 環境数 × 64 手で、ミニバッチは 8 つに分ける
- 評価: 評価のたびに Unity を起動し直し、val(1,000,000〜)・test(2,000,000〜)の各 100 コースを、スタートの位置から
  方策の平均の行動で 1 回ずつ走らせる。完走率(ぶつからずに 60 秒以内に 1 周)と、完走したときの周回の時間を測る。
  best は val の完走率(同じなら周回の時間が短い方)で選ぶ
- --shift-aug N(camera のとき): 学習の更新のときだけ、画像を最大 N 画素ランダムにずらす(RAD・DrQ の random shift)
- --init-from: 重みから始める(途中で止まった run の続き。学習率は続きの分の予定で渡す)

使い方:
    .venv/bin/python -u unity/exp00006_car_racing/train_ppo.py --run-name ray_s1 --obs ray --seed 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from mlagents_envs.exception import UnityEnvironmentException, UnityTimeOutException

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
sys.path.insert(0, str(EXP_DIR))
from lib_common.algorithms.ppo import PPOHyperParams, compute_gae, ppo_update  # noqa: E402
from lib_common.export.mlagents_onnx import export_continuous, export_image_vector_continuous  # noqa: E402
from lib_common.models.mlp_actor_critic import ActorCritic  # noqa: E402
from lib_common.models.vision_actor_critic import ImageVectorContinuousActorCritic, TimmEncoder  # noqa: E402
from lib_common.run_log import log  # noqa: E402
from race_env import HELD_OUT, TEST_START, TRAIN_SEEDS, VAL_START, RaceVecEnv  # noqa: E402


@dataclass
class Config:
    run_name: str = "debug"
    obs: str = "ray"  # ray / camera
    seed: int = 1
    total_steps: int = 30_000_000  # 判断の回数の合計(全環境)
    num_procs: int = 8
    tracks: int = 32  # Unity 1 つあたりのコースの数(環境の数 = num_procs × tracks)
    num_steps: int = 64
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 8
    update_epochs: int = 10
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    clip_coef: float = 0.2
    max_grad_norm: float = 0.5
    hidden: int = 64
    eval_interval: int = 2_000_000
    eval_procs: int = 2
    eval_tracks: int = 50
    worker_offset: int = 300
    shift_aug: int = 0  # camera: 学習の更新のときだけ、画像を上下左右に最大この画素数だけランダムにずらす(RAD・DrQ の random shift)。0 ならずらさない
    init_from: str = ""  # 重み(.pt)から始める(途中で止まった run の続き用。Adam の状態と学習率の予定は引き継がない)


IMAGE_HW = 84
CAMERA_ENCODER = "mobilenetv4_conv_small.e2400_r224_in1k"  # exp00002 と同じ


def random_shift(obs: torch.Tensor, pad: int) -> torch.Tensor:
    """平らな観測 (B, 3*H*W + V) の画像の部分を、端の画素を伸ばして pad 画素ずつ広げ、ランダムな位置で元の大きさに切り抜く。

    RAD(Laskin et al. 2020)・DrQ(Kostrikov et al. 2020)の random shift と同じ。サンプルごとに別のずらし方にする。
    """
    size = 3 * IMAGE_HW * IMAGE_HW
    n = obs.shape[0]
    image = torch.nn.functional.pad(obs[:, :size].view(n, 3, IMAGE_HW, IMAGE_HW), (pad,) * 4, mode="replicate")
    # (B, 3, H + 2 pad, W + 2 pad) → (B, 3, H, W): サンプルごとの縦・横のずれ dy, dx(0〜2 pad)から切り抜く
    dy, dx = (torch.randint(0, 2 * pad + 1, (n, 1), device=obs.device) for _ in range(2))
    rows = dy + torch.arange(IMAGE_HW, device=obs.device)  # (B, H)
    cols = dx + torch.arange(IMAGE_HW, device=obs.device)  # (B, W)
    batch = torch.arange(n, device=obs.device)[:, None, None, None]
    chan = torch.arange(3, device=obs.device)[None, :, None, None]
    image = image[batch, chan, rows[:, None, :, None], cols[:, None, None, :]]
    return torch.cat([image.reshape(n, size), obs[:, size:]], dim=1)


def make_model(cfg: Config | dict, obs_dim: int):
    c = cfg if isinstance(cfg, dict) else asdict(cfg)
    if c["obs"] == "ray":
        return ActorCritic(obs_dim, 2, c["hidden"])
    encoder = TimmEncoder(CAMERA_ENCODER, IMAGE_HW, pretrained=True)
    return ImageVectorContinuousActorCritic(encoder, IMAGE_HW, obs_dim - IMAGE_HW * IMAGE_HW * 3, 2)


def mean_action(model, obs: torch.Tensor) -> torch.Tensor:
    """方策の分布の平均(評価に使う。Unity の Deterministic Inference と同じ)。"""
    if isinstance(model, ActorCritic):
        return model.actor_mean(model.obs_rms(obs))
    return model.mean_action(obs)


def update_normalizer(model, obs: torch.Tensor) -> None:
    """観測の正規化の統計を更新する(CleanRL の NormalizeObservation と同じく毎回)。画像は正規化しない。"""
    if isinstance(model, ActorCritic):
        model.obs_rms.update(obs)
    else:
        model.vec_rms.update(obs[:, model.image_size:])


@torch.no_grad()
def evaluate(model, cfg: Config, start: int, worker_base: int, device) -> dict:
    """コースの番号 start〜start+99 を、スタートの位置から方策の平均の行動で 1 回ずつ走らせる。"""
    torch.cuda.empty_cache()
    todo = list(range(start, start + HELD_OUT))
    queue = deque(todo)
    filler = (0, "random")  # 余った車に出すコース(数えない)
    sample = lambda n: [(queue.popleft(), "start") if queue else filler for _ in range(n)]
    env = RaceVecEnv(cfg.eval_procs, cfg.eval_tracks, worker_base, cfg.seed, sample, cfg.obs)
    pending = set(todo)
    results: dict[int, tuple[bool, float]] = {}
    try:
        while pending:
            obs = torch.as_tensor(env.obs, device=device)
            _, episodes = env.step(mean_action(model, obs).clamp(-1, 1).cpu().numpy())
            for e in episodes:
                if e.seed in pending:
                    pending.discard(e.seed)
                    results[e.seed] = (e.lapped, e.seconds)
    finally:
        env.close()
    lapped = np.array([results[s][0] for s in todo])
    seconds = np.array([results[s][1] for s in todo])
    torch.cuda.empty_cache()
    return {"lap_rate": round(float(lapped.mean()), 4), "tracks": len(todo),
            "lap_seconds": round(float(seconds[lapped].mean()), 2) if lapped.any() else None}


def score(result: dict) -> tuple[float, float]:
    """best の選び方: 完走率が高い方、同じなら周回の時間が短い方。"""
    return result["lap_rate"], -(result["lap_seconds"] or 1e9)


def evaluate_with_retry(model, cfg: Config, start: int, worker_base: int, device, tries: int = 3) -> dict:
    """evaluate を、評価用の Unity が途中で落ちたときだけやり直す(同じコースを同じ行動で走らせるので結果の条件は同じ)。"""
    for k in range(tries):
        try:
            return evaluate(model, cfg, start, worker_base, device)
        except (UnityEnvironmentException, UnityTimeOutException) as e:
            if k == tries - 1:
                raise
            print(f"評価用の Unity が落ちたのでやり直す({k + 1} 回目): {e!r}", flush=True)


def run_evals(model, cfg, device) -> dict:
    model.eval()
    base = cfg.worker_offset + cfg.num_procs
    out = {"val": evaluate_with_retry(model, cfg, VAL_START, base, device),
           "test": evaluate_with_retry(model, cfg, TEST_START, base, device)}
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    for name, value in asdict(Config()).items():
        kind = (lambda s: s.lower() in ("1", "true", "yes")) if isinstance(value, bool) else type(value)
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=value)
    cfg = Config(**vars(parser.parse_args()))
    run_dir = EXP_DIR / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log_path = run_dir / "log.jsonl"

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()

    sample = lambda n: [(int(s), "random") for s in rng.integers(0, TRAIN_SEEDS, n)]
    t0 = time.time()
    env = RaceVecEnv(cfg.num_procs, cfg.tracks, cfg.worker_offset, cfg.seed, sample, cfg.obs)
    N, T, D = env.num_envs, cfg.num_steps, env.obs_size
    log(log_path, {"event": "envs_ready", "envs": N, "obs_size": D, "seconds": round(time.time() - t0, 1)})

    model = make_model(cfg, D).to(device)
    if cfg.init_from:
        model.load_state_dict(torch.load(cfg.init_from, map_location=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    hp = PPOHyperParams(gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, num_minibatches=cfg.num_minibatches,
                        update_epochs=cfg.update_epochs, clip_coef=cfg.clip_coef, ent_coef=cfg.ent_coef,
                        vf_coef=cfg.vf_coef, max_grad_norm=cfg.max_grad_norm)
    log(log_path, {"event": "model", "params": sum(p.numel() for p in model.parameters())})

    obs_buf = torch.zeros((T, N, D), device=device)
    act_buf = torch.zeros((T, N, 2), device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)

    next_done = torch.zeros(N, device=device)
    num_updates = cfg.total_steps // (N * T)
    global_step = 0
    next_eval = cfg.eval_interval
    best = None
    recent = deque(maxlen=1000)  # 直近の学習のエピソード(1 周したか, ぶつかったか, 秒, 報酬の和)
    start = time.time()

    for update in range(1, num_updates + 1):
        if cfg.anneal_lr:
            optimizer.param_groups[0]["lr"] = cfg.learning_rate * (1 - (update - 1) / num_updates)
        t_collect = time.time()
        finished = []
        for t in range(T):
            obs = torch.as_tensor(env.obs, device=device)
            update_normalizer(model, obs)
            obs_buf[t] = obs
            done_buf[t] = next_done
            with torch.no_grad():
                action, logp, _, value = model.get_action_and_value(obs)
            act_buf[t], logp_buf[t], val_buf[t] = action, logp, value
            result, episodes = env.step(action.cpu().numpy())
            done = result.terminated | result.truncated
            reward = result.reward.copy()
            # 打ち切り(60 秒)は、終わった時点の観測の価値で後を補う
            if result.truncated.any():
                idx = np.flatnonzero(result.truncated)
                with torch.no_grad():
                    final_v = model.get_value(torch.as_tensor(result.final_obs[idx], device=device))
                reward[idx] += cfg.gamma * final_v.cpu().numpy()
            rew_buf[t] = torch.as_tensor(reward, device=device)
            next_done = torch.as_tensor(done, dtype=torch.float32, device=device)
            finished += episodes
        global_step += N * T
        collect_seconds = time.time() - t_collect

        with torch.no_grad():
            next_value = model.get_value(torch.as_tensor(env.obs, device=device))
        advantages, returns = compute_gae(rew_buf, val_buf, done_buf, next_value, next_done, cfg.gamma, cfg.gae_lambda)

        t_update = time.time()
        stats = ppo_update(model, optimizer, hp, obs_buf.flatten(0, 1), act_buf.flatten(0, 1),
                           logp_buf.flatten(0, 1), advantages.flatten(), returns.flatten(), val_buf.flatten(0, 1),
                           obs_transform=(lambda x: random_shift(x, cfg.shift_aug)) if cfg.shift_aug > 0 else (lambda x: x))
        update_seconds = time.time() - t_update

        for e in finished:
            recent.append((e.lapped, e.crashed, e.seconds, e.ret))
        rec = np.array(recent, dtype=np.float64) if recent else None
        log(log_path, {"event": "train", "update": update, "global_step": global_step,
                       "train_lap_rate": round(float(rec[:, 0].mean()), 4) if rec is not None else None,
                       "train_crash_rate": round(float(rec[:, 1].mean()), 4) if rec is not None else None,
                       "train_return": round(float(rec[:, 3].mean()), 3) if rec is not None else None,
                       "train_episodes": len(finished), "sps": int(global_step / (time.time() - start)),
                       "collect_s": round(collect_seconds, 2), "update_s": round(update_seconds, 2),
                       "action_std": [round(float(s), 3) for s in torch.exp(model.actor_logstd).flatten()], **stats})

        if global_step >= next_eval or update == num_updates:
            next_eval += cfg.eval_interval
            result = run_evals(model, cfg, device)
            if best is None or score(result["val"]) > best:
                best = score(result["val"])
                torch.save(model.state_dict(), run_dir / "best.pt")
            torch.save(model.state_dict(), run_dir / "last.pt")
            log(log_path, {"event": "eval", "update": update, "global_step": global_step, **result,
                           "best_val_lap_rate": best[0]})
            if (run_dir / "STOP").exists():
                log(log_path, {"event": "early_stop", "global_step": global_step})
                break
    env.close()

    # best の重みで最後の評価
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    final = run_evals(model, cfg, device)
    if isinstance(model, ActorCritic):
        export_continuous(model.cpu(), D, str(run_dir / "policy_best.onnx"))
    else:
        export_image_vector_continuous(model.cpu(), str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best", **final, "minutes": round((time.time() - start) / 60, 1)})


if __name__ == "__main__":
    main()
