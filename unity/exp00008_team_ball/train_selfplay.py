"""exp00008: 2 対 2 のボール運びを自己対戦の PPO で学習する。

元: exp00006 の train_ppo.py(多数の場を 1 つの Unity に並べる並列環境、PPO の更新、評価・記録・途中で止める仕組み)。
元との違い:
- 環境: 1 つの Unity に場を arenas 個並べ(場ごとに 4 体)、試合の中身(配置の乱数の種、4 体を誰が動かすか)を
  Python が決めて送る(team_ball_env.TeamBallVecEnv)。判断は 0.1 秒ごと(物理 0.02 秒 × 5)
- 行動: 離散の 4 つの枝(前後 3、左右 3、向き 3、蹴る 14 = 蹴らない + 正面から −30°〜+30° の 5° 刻み)。方策は lib_common の MultiDiscreteActorCritic に
  MlpEncoder(観測の正規化 + 全結合 2 層)をつないだもの。味方の 2 体は同じ方策で、それぞれ自分の観測で動く
- 相手の選び方(--opponents):
    latest: 両チームとも今の方策(4 体すべての経験で学習)
    past:   試合の latest_ratio は今の方策どうし、残りは片方のチーム(青・橙はランダム)を過去の自分の写しにする。
            写しは学習の経験 snapshot_interval 回ごとに取り、最新の snapshot_window 個から一様に選ぶ(ML-Agents の自己対戦と同じ考え方)。
            写しが動かす体の経験は学習に使わない
- PPO の設定: CleanRL の ppo(離散の行動)に合わせる(学習率 2.5e-4 を線形に下げる、エポック 4、クリップ 0.2、
  エントロピー 0.01、GAE の λ 0.95、割引率 0.99)。1 回の更新のデータは 体の数 × 128 手で、ミニバッチは 16 個に分ける
  (体の数が多くデータが大きいので、CleanRL の 4 個より細かくする)
- 報酬: ゴールの ±1 に加え、ボールが相手のゴールの向きへ動いた距離 ÷ 場の長さ 24 m × progress_reward(相手のチームには同じ値の負)。
  位置の差なので試合全体の和は始めと終わりの位置だけで決まる。ゴールだけの報酬では 800 万回でゴールが起きなくなったため
  (評価は勝ち負けだけで数え、この報酬は使わない)
- 観測(--obs): rays は光線のセンサー 2 つ + 速さ(元と同じ数値の観測を MlpEncoder へ)。camera(条件 5、参考)は光線の代わりに
  前向きのカメラの 64 × 64 の RGB を 3 枚重ねたもの + 速さで、CameraEncoder(IMPALA の 3 段の CNN + 速さ)に入れる。
  カメラの画像は自分のチームから見た色にしてある(Unity の BallTeamView: 味方と自分のゴールは青、相手と相手のゴールは橙)
- 学習の長さ(total_steps)は、学習に使った経験の数(方策が動かした体の判断の回数)で数える
- 評価: 学習に使わない手で書いた相手と、決まった配置 100 個 × 青・橙の両方で 1 回ずつ戦う(行動は最も確率が高いもの)。
  val: 追う + 守る、追う 2 体。test: 追う + 前で待つ、ランダム。勝ち 1・引き分け 0.5・負け 0 の平均(得点)で、best は val の得点で選ぶ

使い方:
    .venv/bin/python -u unity/exp00008_team_ball/train_selfplay.py --run-name self_latest_s1 --opponents latest --seed 1
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from mlagents_envs.exception import UnityEnvironmentException, UnityTimeOutException

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
sys.path.insert(0, str(EXP_DIR))
from lib_common.algorithms.ppo import PPOHyperParams, compute_gae, ppo_update  # noqa: E402
from lib_common.export.mlagents_onnx import export_discrete_multi_input  # noqa: E402
from lib_common.models.language_encoder import ImpalaStage  # noqa: E402
from lib_common.models.layers import RunningMeanStd, layer_init  # noqa: E402
from lib_common.models.mlp_actor_critic import MlpEncoder  # noqa: E402
from lib_common.models.vision_actor_critic import MultiDiscreteActorCritic  # noqa: E402
from lib_common.run_log import log  # noqa: E402
from torch import nn  # noqa: E402
from team_ball_env import BRANCHES, BUILD, CAMERA_BUILD, Controller, Match, TeamBallVecEnv  # noqa: E402

TRAIN_SEEDS = 1_000_000          # 学習の配置の番号 0〜999,999
VAL_START, TEST_START = 1_000_000, 2_000_000
P, R = Controller.POLICY, Controller.RANDOM
EVAL_OPPONENTS = {
    "val": {"chaser_keeper": (Controller.CHASER, Controller.KEEPER), "chaser_chaser": (Controller.CHASER, Controller.CHASER)},
    "test": {"chaser_support": (Controller.CHASER, Controller.SUPPORT), "random": (R, R)},
}
LEARNER = "learner"


@dataclass
class Config:
    run_name: str = "debug"
    opponents: str = "latest"  # latest / past
    obs: str = "rays"  # rays / camera
    seed: int = 1
    total_steps: int = 100_000_000  # 学習に使った経験の数
    num_procs: int = 8
    arenas: int = 16  # Unity 1 つあたりの場の数(体の数 = num_procs × arenas × 4)
    num_steps: int = 128
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 16
    update_epochs: int = 4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    clip_coef: float = 0.2
    max_grad_norm: float = 0.5
    hidden: int = 256
    progress_reward: float = 0.5        # ボールの前進の報酬の係数(場の端から端まで運んで 0.5。ゴールは 1)
    snapshot_interval: int = 1_000_000  # past: 写しを取る間隔(学習の経験の数)
    snapshot_window: int = 10           # past: 相手に選ぶ写しの数(最新から)
    latest_ratio: float = 0.5           # past: 今の方策どうしで戦う試合の割合
    eval_interval: int = 5_000_000
    eval_layouts: int = 100
    eval_procs: int = 2
    eval_arenas: int = 50
    worker_offset: int = 4000


class CameraEncoder(nn.Module):
    """カメラの画像 + 速さ の 1 行の観測 → 特徴ベクトル (B, out_dim)。

    画像は IMPALA の CNN(3 段。各段で縦横 1/2)→ 全結合、速さは平均・分散で正規化してから、両方をつないで全結合 1 層に通す。

    Args:
        image_shape: 画像の形 (C, H, W)(ML-Agents の並び。3 枚重ねなら C = 9)。
        vector_dim: 速さの部分の次元(3 × 3 枚重ね = 9)。
        channels: CNN の段ごとのチャンネル数。
        out_dim: 出力の特徴の次元。
    """

    def __init__(self, image_shape: tuple[int, int, int], vector_dim: int,
                 channels: tuple[int, ...] = (16, 32, 32), out_dim: int = 256) -> None:
        super().__init__()
        self.image_shape = tuple(image_shape)
        self.image_size = int(np.prod(image_shape))
        self.obs_rms = RunningMeanStd((vector_dim,))  # 速さの部分だけを正規化する(画像は 0〜1 のまま)
        ins = (image_shape[0],) + tuple(channels[:-1])
        self.stages = nn.Sequential(*(ImpalaStage(i, c) for i, c in zip(ins, channels)))
        side_h, side_w = (image_shape[1] >> len(channels)), (image_shape[2] >> len(channels))
        self.image_fc = layer_init(nn.Linear(channels[-1] * side_h * side_w, out_dim))
        self.fc = nn.Sequential(layer_init(nn.Linear(out_dim + vector_dim, out_dim)), nn.ReLU())
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """1 行の観測 (B, C·H·W + vector_dim) → 特徴 (B, out_dim)。"""
        image = x[:, :self.image_size].reshape(-1, *self.image_shape)  # (B, C·H·W) → (B, C, H, W)
        h = torch.relu(self.stages(image)).flatten(1)  # (B, C, H, W) → (B, 32, H/8, W/8) → (B, 32·H/8·W/8)
        h = torch.relu(self.image_fc(h))  # → (B, out_dim)
        return self.fc(torch.cat([h, self.obs_rms(x[:, self.image_size:])], dim=1))  # (B, out_dim + vector_dim) → (B, out_dim)


def make_model(obs_size: int, hidden: int) -> MultiDiscreteActorCritic:
    return MultiDiscreteActorCritic(MlpEncoder(obs_size, hidden, hidden), list(BRANCHES))


def make_camera_model(obs_shapes: list[tuple], hidden: int) -> MultiDiscreteActorCritic:
    # センサーは名前の順(FrontCamera → VectorSensor)。画像は ML-Agents の (C, H, W) で届く
    assert len(obs_shapes) == 2 and len(obs_shapes[0]) == 3 and len(obs_shapes[1]) == 1, obs_shapes
    return MultiDiscreteActorCritic(CameraEncoder(obs_shapes[0], obs_shapes[1][0], out_dim=hidden), list(BRANCHES))


def env_kwargs(cfg: Config) -> dict:
    """観測の種類に合う Unity の実行ファイル(カメラなら画面ありで動かす)。"""
    if cfg.obs == "camera":
        return {"build": str(CAMERA_BUILD), "no_graphics": False}
    return {"build": str(BUILD)}


def act(models: dict, players: list, obs: torch.Tensor):
    """スロットごとに、それを動かす方策で行動を選ぶ。方策の動かさないスロット(手で書いた相手など)の行動は 0。

    Returns:
        行動 (N, 4)、対数確率 (N,)、価値 (N,)。
    """
    n = obs.shape[0]
    action = torch.zeros((n, len(BRANCHES)), dtype=torch.long, device=obs.device)
    logp = torch.zeros(n, device=obs.device)
    value = torch.zeros(n, device=obs.device)
    groups = defaultdict(list)
    for slot, key in enumerate(players):
        if key is not None:
            groups[key].append(slot)
    for key, slots in groups.items():
        idx = torch.as_tensor(slots, device=obs.device)
        a, lp, _, v = models[key].get_action_and_value(obs[idx])
        action[idx], logp[idx], value[idx] = a, lp, v
    return action, logp, value


@torch.no_grad()
def evaluate(model, cfg: Config, split: str, worker_base: int, device) -> dict:
    """手で書いた相手と、決まった配置 eval_layouts 個 × 青・橙の両方で 1 回ずつ戦う(最も確率が高い行動)。"""
    torch.cuda.empty_cache()
    start = VAL_START if split == "val" else TEST_START
    todo = []
    for name, bots in EVAL_OPPONENTS[split].items():
        for k in range(cfg.eval_layouts):
            todo.append(Match(start + k, (P, P, *bots), ("model", None), (name, 0)))   # 方策が青
            todo.append(Match(start + k, (*bots, P, P), (None, "model"), (name, 1)))   # 方策が橙
    queue = deque(todo)
    filler = Match(0, (R, R, R, R))  # 余った場に出す試合(数えない)
    next_match = lambda arena: copy.copy(queue.popleft()) if queue else copy.copy(filler)
    env = TeamBallVecEnv(cfg.eval_procs, cfg.eval_arenas, worker_base, cfg.seed, next_match, **env_kwargs(cfg))
    results = defaultdict(list)
    remaining = len(todo)
    try:
        while remaining > 0:
            players = env.players()
            obs = torch.as_tensor(env.obs, device=device)
            action = torch.zeros((env.num_envs, len(BRANCHES)), dtype=torch.long, device=device)
            idx = torch.as_tensor([s for s, p in enumerate(players) if p == "model"], device=device, dtype=torch.long)
            if len(idx):
                action[idx] = model.greedy_action(obs[idx])
            _, finished = env.step(action.cpu().numpy())
            for r in finished:
                if r.match.tag is None:
                    continue
                name, side = r.match.tag
                results[name].append(r.blue if side == 0 else -r.blue)  # 方策から見た結果(1 勝ち・0 引き分け・−1 負け)
                remaining -= 1
    finally:
        env.close()
    torch.cuda.empty_cache()
    out = {}
    for name, rs in results.items():
        rs = np.array(rs)
        out[name] = {"score": round(float(np.mean((rs + 1) / 2)), 4), "win": round(float(np.mean(rs == 1)), 4),
                     "draw": round(float(np.mean(rs == 0)), 4), "loss": round(float(np.mean(rs == -1)), 4), "matches": len(rs)}
    out["score"] = round(float(np.mean([v["score"] for v in out.values()])), 4)
    return out


def evaluate_with_retry(model, cfg: Config, split: str, worker_base: int, device, tries: int = 3) -> dict:
    """evaluate を、評価用の Unity が途中で落ちたときだけやり直す(同じ試合を同じ行動で動かすので結果の条件は同じ)。"""
    for k in range(tries):
        try:
            return evaluate(model, cfg, split, worker_base, device)
        except (UnityEnvironmentException, UnityTimeOutException) as e:
            if k == tries - 1:
                raise
            print(f"評価用の Unity が落ちたのでやり直す({k + 1} 回目): {e!r}", flush=True)


def run_evals(model, cfg: Config, device) -> dict:
    model.eval()
    base = cfg.worker_offset + cfg.num_procs
    out = {split: evaluate_with_retry(model, cfg, split, base, device) for split in ("val", "test")}
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    for name, value in asdict(Config()).items():
        kind = (lambda s: s.lower() in ("1", "true", "yes")) if isinstance(value, bool) else type(value)
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=value)
    cfg = Config(**vars(parser.parse_args()))
    assert cfg.opponents in ("latest", "past"), cfg.opponents
    assert cfg.obs in ("rays", "camera"), cfg.obs
    run_dir = EXP_DIR / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log_path = run_dir / "log.jsonl"

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()

    snapshots: list[str] = []  # 過去の自分の写しの名前(古い順)
    models: dict = {}

    def next_match(arena: int) -> Match:
        seed = int(rng.integers(0, TRAIN_SEEDS))
        if cfg.opponents == "past" and snapshots and rng.random() >= cfg.latest_ratio:
            snap = snapshots[-cfg.snapshot_window:][rng.integers(0, min(len(snapshots), cfg.snapshot_window))]
            players = (LEARNER, snap) if rng.random() < 0.5 else (snap, LEARNER)
            return Match(seed, (P, P, P, P), players)
        return Match(seed, (P, P, P, P), (LEARNER, LEARNER))

    t0 = time.time()
    env = TeamBallVecEnv(cfg.num_procs, cfg.arenas, cfg.worker_offset, cfg.seed, next_match,
                         progress_reward=cfg.progress_reward, **env_kwargs(cfg))
    N, T, D, B = env.num_envs, cfg.num_steps, env.obs_size, len(BRANCHES)
    obs_sizes = [int(np.prod(s)) for s in env.env.obs_shapes]
    log(log_path, {"event": "envs_ready", "envs": N, "obs_size": D, "obs_sizes": obs_sizes,
                   "obs_shapes": [list(s) for s in env.env.obs_shapes], "seconds": round(time.time() - t0, 1)})
    if cfg.obs == "camera":
        export_shapes = [tuple(s) if len(s) > 1 else int(s[0]) for s in env.env.obs_shapes]  # 書き出しの obs_0 は (B, C, H, W)
        model = make_camera_model(env.env.obs_shapes, cfg.hidden).to(device)
    else:
        export_shapes = obs_sizes
        model = make_model(D, cfg.hidden).to(device)
    rms_dim = model.encoder.obs_rms.mean.shape[0]  # 正規化する観測の部分(1 行の観測の末尾 rms_dim 個)
    models[LEARNER] = model
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    hp = PPOHyperParams(gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, num_minibatches=cfg.num_minibatches,
                        update_epochs=cfg.update_epochs, clip_coef=cfg.clip_coef, ent_coef=cfg.ent_coef,
                        vf_coef=cfg.vf_coef, max_grad_norm=cfg.max_grad_norm)
    log(log_path, {"event": "model", "params": sum(p.numel() for p in model.parameters())})

    obs_buf = torch.zeros((T, N, D), device=device)
    act_buf = torch.zeros((T, N, B), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)
    learn_buf = torch.zeros((T, N), dtype=torch.bool, device=device)  # 学習に使う経験(今の方策が動かした体)

    next_done = torch.zeros(N, device=device)
    global_step = 0
    next_eval = cfg.eval_interval
    next_snapshot = cfg.snapshot_interval
    best = None
    recent = deque(maxlen=2000)  # 直近の試合 (今の方策の結果 1/0/−1 か None(今の方策どうし), 写しとの試合か, 判断の回数)
    start = time.time()
    update = 0

    while global_step < cfg.total_steps:
        update += 1
        if cfg.anneal_lr:
            optimizer.param_groups[0]["lr"] = cfg.learning_rate * max(0.0, 1 - global_step / cfg.total_steps)
        t_collect = time.time()
        n_finished = 0
        for t in range(T):
            players = env.players()
            obs = torch.as_tensor(env.obs, device=device)
            learn = torch.as_tensor([p == LEARNER for p in players], device=device)
            if learn.any():
                model.encoder.obs_rms.update(obs[learn][:, D - rms_dim:])
            obs_buf[t], done_buf[t], learn_buf[t] = obs, next_done, learn
            with torch.no_grad():
                action, logp, value = act(models, players, obs)
            act_buf[t], logp_buf[t], val_buf[t] = action, logp, value
            result, finished = env.step(action.cpu().numpy())
            done = result.terminated | result.truncated
            reward = result.reward.copy()
            # 打ち切り(45 秒の時間切れ)は、終わった時点の観測の価値で後を補う(exp00006 と同じ)
            trunc = np.flatnonzero(result.truncated & learn.cpu().numpy())
            if len(trunc):
                with torch.no_grad():
                    final_v = model.get_value(torch.as_tensor(result.final_obs[trunc], device=device))
                reward[trunc] += cfg.gamma * final_v.cpu().numpy()
            rew_buf[t] = torch.as_tensor(reward, device=device)
            next_done = torch.as_tensor(done, dtype=torch.float32, device=device)
            for r in finished:
                p = r.match.players
                vs_snapshot = p[0] != p[1]
                outcome = (r.blue if p[0] == LEARNER else -r.blue) if vs_snapshot else None
                recent.append((outcome, vs_snapshot, r.blue != 0, r.decisions))
            n_finished += len(finished)
        n_learn = int(learn_buf.sum())
        global_step += n_learn
        collect_seconds = time.time() - t_collect

        with torch.no_grad():
            _, _, next_value = act(models, env.players(), torch.as_tensor(env.obs, device=device))
        advantages, returns = compute_gae(rew_buf, val_buf, done_buf, next_value, next_done, cfg.gamma, cfg.gae_lambda)

        t_update = time.time()
        m = learn_buf.flatten()
        stats = ppo_update(model, optimizer, hp, obs_buf.flatten(0, 1)[m], act_buf.flatten(0, 1)[m], logp_buf.flatten()[m],
                           advantages.flatten()[m], returns.flatten()[m], val_buf.flatten()[m])
        update_seconds = time.time() - t_update

        if cfg.opponents == "past" and global_step >= next_snapshot:
            next_snapshot += cfg.snapshot_interval
            name = f"snapshot_{global_step}"
            models[name] = copy.deepcopy(model).eval()
            snapshots.append(name)

        rec = list(recent)
        vs = [r[0] for r in rec if r[1]]
        log(log_path, {"event": "train", "update": update, "global_step": global_step,
                       "train_goal_rate": round(float(np.mean([r[2] for r in rec])), 4) if rec else None,
                       "train_decisions": round(float(np.mean([r[3] for r in rec])), 1) if rec else None,
                       "train_score_vs_snapshot": round(float(np.mean([(v + 1) / 2 for v in vs])), 4) if vs else None,
                       "train_matches": n_finished, "learn_samples": n_learn, "snapshots": len(snapshots),
                       "sps": int(global_step / (time.time() - start)),
                       "collect_s": round(collect_seconds, 2), "update_s": round(update_seconds, 2), **stats})

        if global_step >= next_eval or global_step >= cfg.total_steps:
            next_eval += cfg.eval_interval
            result = run_evals(model, cfg, device)
            if best is None or result["val"]["score"] > best:
                best = result["val"]["score"]
                torch.save(model.state_dict(), run_dir / "best.pt")
            torch.save(model.state_dict(), run_dir / "last.pt")
            log(log_path, {"event": "eval", "update": update, "global_step": global_step, **result, "best_val_score": best})
            if (run_dir / "STOP").exists():
                log(log_path, {"event": "early_stop", "global_step": global_step})
                break
    env.close()

    # best の重みで最後の評価
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    final = run_evals(model, cfg, device)
    export_discrete_multi_input(copy.deepcopy(model).cpu(), export_shapes, str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best", **final, "minutes": round((time.time() - start) / 60, 1)})


if __name__ == "__main__":
    main()
