"""exp00004: 迷路の中で鍵を拾い、扉を開けて出口に着く課題で、探索の内発的報酬の効果を比べる。

元: exp00003 の train_ppo.py(PPO + LSTM、CleanRL の ppo_atari_lstm に合わせたもの)。
元との違い:
- 観測は画像ではなく、光線 16 本などの 84 個の数値(位置・地図は渡さない)(Unity は描画なしの Linux のビルド)。
  画像モデルの代わりに全結合 2 層(lib_common の MlpEncoder)→ LSTM(隠れ状態 128)。記憶ありは全条件で同じ
- 報酬は出口に着いたときの +1 だけ。--bonus で内発的報酬を選ぶ(1 つの run で変えるのはこれだけ):
  - none: なし
  - rnd: RND(CleanRL の ppo_rnd_envpool と同じ。価値の頭を外発・内発の 2 つにし、内発の側はエピソードの区切りで
    切らない。優位度 = 2 × 外発 + 1 × 内発。内発の割引率 0.99)
  - e3b: E3B(公式と同じ。内発的報酬を移動の標準偏差で割り、係数 1 で外発の報酬に足して ±1 に収める。価値の頭は 1 つ)
  - e3b_rnd: E3B の報酬 × RND の誤差のノルム(公式の e3b_noveld.py の mult と同じ。その後は e3b と同じ)
  - count: エピソードの中で初めて入った部屋ごとに +0.1(Unity が位置で数えて報酬に足す)。公式の E3B のコードにある
    基準(count.py の counts-pos: その位置に初めて来たら報酬)を、マス目の代わりに部屋の単位で数えたもの。
    観測から珍しさを学ぶ方式と比べるための基準
  RND・E3B のネットワークは、PPO と同じミニバッチで、別の Adam(学習率 1e-4。CleanRL の RND・公式の E3B と同じ値)で学習する
- 迷路: 学習は番号 0〜(train_layouts - 1) の迷路から毎回ランダムに選ぶ。val・test は見たことのない迷路
  (番号 1,000,000〜・2,000,000〜)を、環境ごとに決まった番号から順に使う(評価のたびに同じ迷路の並び)。
  学習に使った迷路での成功率も同じ間隔で記録する(見たことのない迷路との差 = 汎化の差)
- 成績: 出口に着いた割合(成功率)、鍵を拾った割合、扉を開けた割合、成功したエピソードのかかった時間、
  入った部屋の割合(Unity から StatsRecorder で受け取る)。best は val の成功率で選び、同じなら鍵を拾った割合、
  さらに同じなら入った部屋の割合で選ぶ
- 評価の行動: 元は最も確率が高い行動。ここでは方策の確率どおりに選ぶ(行った所の地図を持たない方策では、
  最も確率が高い行動だけだと同じ所を回り続けやすい。ブラウザのデモも同じ)
- 学習の始めに、ランダムな行動で観測を集めて RND の観測の正規化の平均・分散を作る(CleanRL と同じ。rnd・e3b_rnd のとき)

使い方:
    .venv/bin/python -u unity/exp00004_maze_key_door/train_ppo.py --run-name none_s1 --bonus none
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
from torch import nn, optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib_common.algorithms.exploration import E3B, RND, RewardForwardFilter, RunningMoments  # noqa: E402
from lib_common.algorithms.ppo import PPOHyperParams, compute_gae, ppo_update_recurrent  # noqa: E402
from lib_common.envs.unity_gym import make_vec_env  # noqa: E402
from lib_common.export.mlagents_onnx import export_discrete  # noqa: E402
from lib_common.models.layers import layer_init  # noqa: E402
from lib_common.models.mlp_actor_critic import MlpEncoder  # noqa: E402
from lib_common.models.vision_actor_critic import RecurrentMultiDiscreteActorCritic  # noqa: E402
from lib_common.run_log import log  # noqa: E402

# 分布の引数の確認(値の範囲の検査)を止める。計算は同じで、1 回の行動の選択が 2.9 → 2.0 ms に速くなる
torch.distributions.Distribution.set_default_validate_args(False)

EXP_DIR = Path(__file__).resolve().parent
# Unity の起動の引数: ジョブのワーカーのスレッドを作らない(多数の Unity を同時に動かすときに CPU の取り合いを減らす。
# 16 環境のランダムな行動で 3718 → 4005 回の行動/秒)
UNITY_ARGS = ("-job-worker-count", "0")
DEFAULT_BUILD = EXP_DIR.parent / "builds/exp00004/linux/Maze.x86_64"
HAS_KEY, DOOR_OPENED = 80, 81  # 観測の中の「鍵を持っている」「扉が開いた」の位置

# 環境ごとの乱数の種の始まり(学習の迷路をランダムに選ぶ乱数)。学習・評価で重ならないように離す
TRAIN_SEED, EVAL_SEED = 0, 10_000
# 評価に使う迷路の番号の始まり。環境 i は 始まり + i × LAYOUT_STRIDE から順に使う
VAL_LAYOUT, TEST_LAYOUT, LAYOUT_STRIDE = 1_000_000, 2_000_000, 10_000


@dataclass
class Config:
    """学習の設定。PPO の既定値は CleanRL の ppo_atari_lstm と同じ(環境の数・長さ・総ステップ数を除く)。"""

    run_name: str = "none_s1"
    build: str = str(DEFAULT_BUILD)
    bonus: str = "none"  # 内発的報酬: none / rnd / e3b / e3b_rnd / count
    maze_size: int = 4  # 迷路の 1 辺の部屋の数
    train_layouts: int = 200  # 学習に使う迷路の数
    max_steps: int = 4000  # 打ち切りまでの物理ステップ(4000 = 80 秒 = 800 回の行動)
    # Unity との通信のポートの番号の始まり(ポート = 5005 + 番号。同時に動かす run ごとにずらす)。
    # 100 から始めるのは、Windows のサービス(CDPSvc)がポート 5040 を使っていて、WSL のミラーモードでは重なるため
    worker_offset: int = 100
    lstm_hidden: int = 128
    total_steps: int = 6_000_000  # 全環境の行動の回数の合計(1 回の行動 = 0.1 秒)
    num_envs: int = 64  # 32 → 64 で 1 秒あたりの行動が約 2700 → 4100 回(Python の 1 ステップの手間が環境の数によらないため)
    num_steps: int = 128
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
    # 内発的報酬(既定値は CleanRL の ppo_rnd_envpool・公式の E3B と同じ)
    bonus_lr: float = 1e-4  # RND の predictor・E3B の埋め込みと逆モデルの学習率
    int_gamma: float = 0.99  # rnd: 内発の割引率
    ext_coef: float = 2.0  # rnd: 優位度の外発の重み
    int_coef: float = 1.0  # rnd: 優位度の内発の重み / e3b・e3b_rnd: 内発的報酬の係数
    rnd_update_proportion: float = 0.25
    obs_norm_init_steps: int = 50  # rnd・e3b_rnd: 観測の正規化を作るためのランダムな行動の収集の回数(× num_steps)
    e3b_ridge: float = 0.1
    # count: エピソードの中で初めて入った部屋ごとの報酬(Unity が本当の位置で出す。方策には位置は見えない)
    room_bonus: float = 0.1
    eval_interval: int = 100  # 何回の更新ごとに評価するか(1 回の更新 = num_envs × num_steps = 8192 回の行動)
    eval_envs: int = 16
    eval_episodes: int = 64  # 学習中の val・test・学習の迷路のエピソード数
    final_test_episodes: int = 512  # 最後に best の重みで測る test のエピソード数
    seed: int = 1
    finalize_only: bool = False  # 学習を途中で止めたとき: 学習せず、run の best.pt で最後の test と書き出しだけ行う


class TwoValueActorCritic(RecurrentMultiDiscreteActorCritic):
    """価値の頭を外発・内発の 2 つにしたもの(RND。CleanRL の ppo_rnd_envpool と同じ)。

    元のクラスは価値を critic(...).squeeze(-1) で返すので、出力を 2 つにすると価値は (B, 2) のまま返る。
    """

    def __init__(self, encoder: nn.Module, branches: list[int], hidden: int = 128) -> None:
        super().__init__(encoder, branches, hidden)
        self.critic = layer_init(nn.Linear(hidden, 2), std=1.0)  # [外発, 内発]


def make_model(cfg: Config | dict, obs_dim: int, branches: list[int]) -> RecurrentMultiDiscreteActorCritic:
    get = cfg.get if isinstance(cfg, dict) else lambda k: getattr(cfg, k)
    cls = TwoValueActorCritic if get("bonus") == "rnd" else RecurrentMultiDiscreteActorCritic
    return cls(MlpEncoder(obs_dim), branches, hidden=get("lstm_hidden"))


def layout_params(cfg: Config | dict, start: int, num_envs: int, epoch: int) -> list[dict]:
    """評価の環境ごとの迷路の指定: 環境 i は start + i × LAYOUT_STRIDE から順に使う。epoch を変えると始めに戻る。"""
    get = cfg.get if isinstance(cfg, dict) else lambda k: getattr(cfg, k)
    return [{"maze_size": get("maze_size"), "max_steps": get("max_steps"), "layout_count": 0,
             "layout_offset": start + i * LAYOUT_STRIDE, "layout_epoch": epoch} for i in range(num_envs)]


@torch.no_grad()
def evaluate(model, envs: gym.vector.VectorEnv, params: list[dict], episodes: int, device: torch.device,
             sample: bool = True) -> dict:
    """指定した迷路の並びを episodes 回回し、成功率などを返す。

    行動は、sample なら方策の確率どおりに選び(既定)、そうでなければ最も確率が高い行動を選ぶ。
    自分の位置が見えない迷路では、最も確率が高い行動だけを選ぶと同じ所を回り続けやすい
    (較正の run で、学習中の確率どおりの行動では成功していても、最も確率が高い行動では 0 だった)。
    環境ごとに params の迷路の並びの最初から使う。どの環境からも同じ数のエピソードを取る(終わるのが早い環境に偏らない)。
    """
    model.eval()
    n = envs.num_envs
    per_env = -(-episodes // n)
    envs.set_attr("env_params", params)
    obs, _ = envs.reset()
    envs.call("pop_stats")  # reset で打ち切られた前のエピソードの記録を捨てる
    state = model.initial_state(n, device)
    done = torch.zeros(n, device=device)
    results: list[list[tuple]] = [[] for _ in range(n)]
    ep_len = np.zeros(n, dtype=int)
    while min(len(r) for r in results) < per_env:
        x = torch.as_tensor(obs, device=device)
        if sample:
            action, _, _, _, state = model.get_action_and_value(x, state, done)
        else:
            action, state = model.greedy_action(x, state, done)
        obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
        done = torch.as_tensor(terminated | truncated, dtype=torch.float32, device=device)
        ep_len += 1
        for i in np.flatnonzero(terminated | truncated):
            final = info["final_obs"][i]
            results[i].append((terminated[i], final[HAS_KEY] > 0.5, final[DOOR_OPENED] > 0.5, ep_len[i]))
            ep_len[i] = 0
    model.train()
    rows = np.array([r for env_results in results for r in env_results[:per_env]], dtype=float)
    success = rows[:, 0]
    # 入った部屋の割合(Unity から StatsRecorder で、環境ごとにエピソードの順に届く。古いビルドでは届かない)
    visited = [v for s in envs.call("pop_stats") for v in s.get("visited_fraction", [])[:per_env]]
    return {"success": round(float(success.mean()), 4), "key": round(float(rows[:, 1].mean()), 4),
            "door": round(float(rows[:, 2].mean()), 4),
            "visited": round(float(np.mean(visited)), 4) if visited else None,
            "success_seconds": round(float(rows[success > 0, 3].mean() * 0.1), 1) if success.any() else None,
            "episodes": len(rows)}


def val_score(val: dict) -> tuple:
    """best を選ぶ順: 成功率、鍵を拾った割合、入った部屋の割合(大きい方が良い)。"""
    return (val["success"], val["key"], val["visited"] or 0.0)


def run_evals(model, val_envs, test_envs, cfg, episodes: int, epoch: int, device) -> dict:
    """val(見たことのない迷路)・test(見たことのない迷路)・学習の迷路で測る。学習の迷路は test の環境で測る。"""
    torch.cuda.empty_cache()
    out = {
        "val": evaluate(model, val_envs, layout_params(cfg, VAL_LAYOUT, val_envs.num_envs, epoch), episodes, device),
        "test": evaluate(model, test_envs, layout_params(cfg, TEST_LAYOUT, test_envs.num_envs, epoch), episodes, device),
    }
    # 学習の迷路: 環境 i は 番号 i × (train_layouts / 環境の数) から順に(学習の迷路の全体から偏りなく)
    get = cfg.get if isinstance(cfg, dict) else lambda k: getattr(cfg, k)
    stride = get("train_layouts") // test_envs.num_envs
    params = [{**p, "layout_offset": i * stride} for i, p in
              enumerate(layout_params(cfg, 0, test_envs.num_envs, epoch + 1_000_000))]
    out["train_layouts"] = evaluate(model, test_envs, params, episodes, device)
    torch.cuda.empty_cache()
    return out


def make_eval_envs(cfg: Config | dict, base: int) -> gym.vector.VectorEnv:
    get = cfg.get if isinstance(cfg, dict) else lambda k: getattr(cfg, k)
    return make_vec_env(get("build"), get("eval_envs"), seed=EVAL_SEED + base,
                        base_worker_id=get("worker_offset") + base, extra_args=UNITY_ARGS)


def finalize(cfg: Config, run_dir: Path, log_path: Path, device: torch.device) -> None:
    """学習を途中で止めた run の best.pt で、学習の最後と同じ test の測定と ONNX の書き出しを行う。"""
    t0 = time.time()
    train_cfg = json.loads((run_dir / "config.json").read_text())
    env_cfg = {**train_cfg, "build": cfg.build, "worker_offset": cfg.worker_offset}
    val_envs = make_eval_envs(env_cfg, 0)
    test_envs = make_eval_envs(env_cfg, train_cfg["eval_envs"])
    branches = [int(n) for n in test_envs.single_action_space.nvec]
    model = make_model(train_cfg, test_envs.single_observation_space.shape[0], branches).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    best_val = max(r["val"]["success"] for r in records if r["event"] == "eval")
    final = run_evals(model, val_envs, test_envs, train_cfg, train_cfg["final_test_episodes"], -1, device)
    export_discrete(model, 0, str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best", "best_val_success": best_val,
                   "stopped_at_step": records[-1].get("global_step"), **final,
                   "minutes": round((time.time() - t0) / 60, 1)})
    val_envs.close()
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
    train_params = {"maze_size": cfg.maze_size, "max_steps": cfg.max_steps,
                    "layout_offset": 0, "layout_count": cfg.train_layouts,
                    "room_bonus": cfg.room_bonus if cfg.bonus == "count" else 0.0}
    raw_envs = make_vec_env(cfg.build, cfg.num_envs, seed=TRAIN_SEED, base_worker_id=cfg.worker_offset,
                            extra_args=UNITY_ARGS, env_params=train_params)
    envs = gym.wrappers.vector.RecordEpisodeStatistics(raw_envs)
    val_envs = make_eval_envs(cfg, cfg.num_envs)
    test_envs = make_eval_envs(cfg, cfg.num_envs + cfg.eval_envs)
    log(log_path, {"event": "envs_ready", "seconds": round(time.time() - t0, 1)})

    branches = [int(n) for n in envs.single_action_space.nvec]
    obs_dim = envs.single_observation_space.shape[0]
    model = make_model(cfg, obs_dim, branches).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    use_rnd = cfg.bonus in ("rnd", "e3b_rnd")
    use_e3b = cfg.bonus in ("e3b", "e3b_rnd")
    rnd = RND(obs_dim).to(device) if use_rnd else None
    e3b = E3B(obs_dim, branches, ridge=cfg.e3b_ridge).to(device) if use_e3b else None
    bonus_params = [p for m in (rnd, e3b) if m is not None for p in m.parameters() if p.requires_grad]
    bonus_optimizer = optim.Adam(bonus_params, lr=cfg.bonus_lr) if bonus_params else None
    log(log_path, {"event": "model", "params": sum(p.numel() for p in model.parameters()),
                   "bonus_params": sum(p.numel() for p in bonus_params), "branches": branches, "obs_dim": obs_dim})

    hp = PPOHyperParams(**{k: getattr(cfg, k) for k in PPOHyperParams.__dataclass_fields__})
    batch_size = cfg.num_envs * cfg.num_steps
    num_updates = cfg.total_steps // batch_size
    T, N = cfg.num_steps, cfg.num_envs

    # 1 回の収集分の記録。形 (T, N, ...)
    obs_buf = torch.zeros((T, N, obs_dim), device=device)
    next_obs_buf = torch.zeros((T, N, obs_dim), device=device)  # 行動の後の観測(打ち切り・終わりでは終わった時点の観測)
    act_buf = torch.zeros((T, N, len(branches)), dtype=torch.long, device=device)
    logp_buf = torch.zeros(T, N, device=device)
    rew_buf = torch.zeros(T, N, device=device)  # 外発の報酬(打ち切りの価値の足し込みを含む)
    int_buf = torch.zeros(T, N, device=device)  # 内発的報酬(正規化の前)
    done_buf = torch.zeros(T, N, device=device)
    val_buf = torch.zeros((T, N, 2) if cfg.bonus == "rnd" else (T, N), device=device)

    next_obs = torch.as_tensor(envs.reset(seed=TRAIN_SEED)[0], device=device)
    next_done = torch.ones(N, device=device)  # 最初の観測はエピソードの始め(E3B の共分散を作り直す)

    # RND: ランダムな行動で観測を集め、観測の正規化の平均・分散を作る(CleanRL と同じ)
    if use_rnd:
        t_init = time.time()
        for _ in range(cfg.obs_norm_init_steps * T):
            o, *_ = envs.step(np.stack([envs.single_action_space.sample() for _ in range(N)]))
            rnd.obs_rms.update(torch.as_tensor(o, device=device))
        next_obs = torch.as_tensor(envs.reset(seed=TRAIN_SEED)[0], device=device)
        log(log_path, {"event": "rnd_obs_norm_init", "steps": cfg.obs_norm_init_steps * T * N,
                       "seconds": round(time.time() - t_init, 1)})
    if use_e3b:
        e3b.reset_covariance(N, device)
    int_moments = RunningMoments(device)  # 内発的報酬(rnd では割引の和)の大きさ
    reward_filter = RewardForwardFilter(cfg.int_gamma)

    lstm_state = model.initial_state(N, device)
    global_step = 0
    best_val: tuple | None = None
    recent_returns: list[float] = []
    recent_success: list[float] = []
    recent_success_len: list[int] = []  # 学習中に成功したエピソードの行動の回数
    recent_key: list[bool] = []  # 学習中に終わったエピソードで、鍵を拾った・扉を開けたか
    recent_door: list[bool] = []
    t_start = time.time()

    for update in range(1, num_updates + 1):
        if cfg.anneal_lr:
            optimizer.param_groups[0]["lr"] = cfg.lr * (1.0 - (update - 1.0) / num_updates)

        # ---- 収集 ----
        t_collect = time.time()
        initial_state = (lstm_state[0].clone(), lstm_state[1].clone())
        for step in range(T):
            global_step += N
            obs_buf[step] = next_obs
            done_buf[step] = next_done
            with torch.no_grad():
                action, logp, _, value, lstm_state = model.get_action_and_value(next_obs, lstm_state, next_done)
                if use_e3b:
                    # 行動の前の観測の珍しさ(公式と同じ。エピソードの最初の観測は 0)
                    int_buf[step] = e3b.bonus(next_obs, next_done)
            act_buf[step], logp_buf[step], val_buf[step] = action, logp, value

            obs_np, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            reward = torch.as_tensor(reward, dtype=torch.float32, device=device)
            new_obs = torch.as_tensor(obs_np, device=device)
            ended = terminated | truncated
            after = new_obs.clone()  # 行動の後の観測(終わった環境は、終わった時点の観測)
            if ended.any():
                idx = np.flatnonzero(ended)
                finals = np.stack([info["final_obs"][i] for i in idx])
                after[torch.as_tensor(idx, device=device)] = torch.as_tensor(finals, dtype=torch.float32, device=device)
                recent_key += list(finals[:, HAS_KEY] > 0.5)
                recent_door += list(finals[:, DOOR_OPENED] > 0.5)
            next_obs_buf[step] = after
            # 打ち切られた環境は、打ち切られた時点の観測の外発の価値を報酬に足す(その先も続いたとみなす)
            if truncated.any():
                sub = torch.as_tensor(np.flatnonzero(truncated), device=device)
                with torch.no_grad():
                    final_value = model.get_value(after[sub], (lstm_state[0][:, sub], lstm_state[1][:, sub]),
                                                  torch.zeros(len(sub), device=device))
                if final_value.dim() == 2:
                    final_value = final_value[:, 0]
                reward[torch.as_tensor(truncated, device=device)] += cfg.gamma * final_value
            rew_buf[step] = reward
            if use_rnd:
                with torch.no_grad():
                    if cfg.bonus == "rnd":
                        int_buf[step] = rnd.squared_error(after)
                    else:
                        int_buf[step] = int_buf[step] * rnd.error_norm(after)  # E3B × RND
            next_obs = new_obs
            next_done = torch.as_tensor(ended, dtype=torch.float32, device=device)

            if "episode" in info:
                for i in np.flatnonzero(info["_episode"]):
                    recent_returns.append(float(info["episode"]["r"][i]))
                    # 成功 = 出口に着いてエピソードが終わった(terminated)。打ち切りは truncated
                    recent_success.append(float(terminated[i]))
                    if terminated[i]:
                        recent_success_len.append(int(info["episode"]["l"][i]))
        seconds_collect = time.time() - t_collect

        # ---- 内発的報酬の正規化と、優位度 ----
        t_update = time.time()
        with torch.no_grad():
            next_value = model.get_value(next_obs, lstm_state, next_done)
        int_stats = {}
        if cfg.bonus == "rnd":
            # CleanRL: 内発的報酬の割引の和(環境ごと、時間の順)の標準偏差で割る。内発の価値はエピソードで切らない
            discounted = torch.stack([reward_filter.update(int_buf[t]) for t in range(T)])
            int_moments.update(discounted)
            int_rewards = int_buf / int_moments.std
            ext_adv, ext_ret = compute_gae(rew_buf, val_buf[..., 0], done_buf, next_value[:, 0], next_done,
                                           cfg.gamma, cfg.gae_lambda)
            int_adv, int_ret = compute_gae(int_rewards, val_buf[..., 1], torch.zeros_like(done_buf),
                                           next_value[:, 1], torch.zeros_like(next_done), cfg.int_gamma, cfg.gae_lambda)
            advantages = cfg.ext_coef * ext_adv + cfg.int_coef * int_adv
            returns = torch.stack([ext_ret, int_ret], dim=-1)
            int_stats = {"int_reward": round(float(int_rewards.mean()), 4)}
        elif use_e3b:
            # 公式: 内発的報酬を移動の標準偏差で割り(平均は引かない)、係数を掛けて外発に足し、±1 に収める
            int_moments.update(int_buf)
            int_rewards = int_buf / int_moments.std
            total = torch.clamp(rew_buf + cfg.int_coef * int_rewards, -1.0, 1.0)
            advantages, returns = compute_gae(total, val_buf, done_buf, next_value, next_done,
                                              cfg.gamma, cfg.gae_lambda)
            int_stats = {"int_reward": round(float(int_rewards.mean()), 4)}
        else:
            advantages, returns = compute_gae(rew_buf, val_buf, done_buf, next_value, next_done,
                                              cfg.gamma, cfg.gae_lambda)

        # ---- 更新: PPO(環境の単位のミニバッチ)と、内発的報酬のネットワーク ----
        stats = ppo_update_recurrent(model, optimizer, hp, obs_buf, act_buf, logp_buf, advantages, returns,
                                     val_buf, done_buf, initial_state)
        # 方策の観測の正規化の平均・分散は、更新の後にまとめて更新する(収集と更新で同じ正規化を使い、
        # 方策の比が正規化の変化でずれないようにする)
        model.encoder.obs_rms.update(obs_buf.flatten(0, 1))
        if bonus_optimizer is not None:
            flat_obs, flat_next, flat_act = obs_buf.flatten(0, 1), next_obs_buf.flatten(0, 1), act_buf.flatten(0, 1)
            if use_rnd:
                rnd.obs_rms.update(flat_next)
            mb = batch_size // cfg.num_minibatches
            for _ in range(cfg.update_epochs):
                perm = torch.randperm(batch_size, device=device)
                for start in range(0, batch_size, mb):
                    idx = perm[start:start + mb]
                    loss = torch.zeros((), device=device)
                    if use_rnd:
                        loss = loss + rnd.loss(flat_next[idx], cfg.rnd_update_proportion)
                    if use_e3b:
                        # 終わった環境の「次の観測」は終わった時点の観測なので、行動の前後の組として使える
                        loss = loss + e3b.loss(flat_obs[idx], flat_next[idx], flat_act[idx])
                    bonus_optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(bonus_params, cfg.max_grad_norm)
                    bonus_optimizer.step()
            int_stats["bonus_loss"] = round(loss.item(), 5)
        seconds_update = time.time() - t_update

        # 学習中に終わったエピソードの、入った部屋の割合(Unity の StatsRecorder から)
        train_visited = [v for s in raw_envs.call("pop_stats") for v in s.get("visited_fraction", [])]
        record = {
            "event": "train", "update": update, "global_step": global_step,
            "train_return": round(float(np.mean(recent_returns)), 4) if recent_returns else None,
            "train_success": round(float(np.mean(recent_success)), 4) if recent_success else None,
            "train_success_len": round(float(np.mean(recent_success_len)), 1) if recent_success_len else None,
            "train_key": round(float(np.mean(recent_key)), 4) if recent_key else None,
            "train_door": round(float(np.mean(recent_door)), 4) if recent_door else None,
            "train_visited": round(float(np.mean(train_visited)), 4) if train_visited else None,
            "train_episodes": len(recent_returns),
            **stats, **int_stats,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds_collect": round(seconds_collect, 2), "seconds_update": round(seconds_update, 2),
            "steps_per_sec": round(global_step / (time.time() - t_start)),
        }
        recent_returns, recent_success, recent_key, recent_door, recent_success_len = [], [], [], [], []
        log(log_path, record)

        # ---- 評価: val で best を選び、test・学習の迷路も同じ間隔で記録する ----
        if update % cfg.eval_interval == 0 or update == num_updates:
            t_eval = time.time()
            result = run_evals(model, val_envs, test_envs, cfg, cfg.eval_episodes, update, device)
            # best: val の成功率が高い方。同じなら鍵を拾った割合、さらに同じなら入った部屋の割合が高い方
            # (成功率が 0 のままの間も、探索が進んだ時点の重みを選べるように)
            score = val_score(result["val"])
            is_best = best_val is None or score > best_val
            if is_best:
                best_val = score
                torch.save(model.state_dict(), run_dir / "best.pt")
            log(log_path, {"event": "eval", "update": update, "global_step": global_step, **result,
                           "is_best": is_best, "seconds_eval": round(time.time() - t_eval, 1)})
            if (run_dir / "STOP").exists():
                log(log_path, {"event": "early_stop", "global_step": global_step})
                break

    torch.save(model.state_dict(), run_dir / "last.pt")

    # ---- 最後に best の重みで test(と val・学習の迷路)を測り、ONNX に書き出す ----
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    final = run_evals(model, val_envs, test_envs, cfg, cfg.final_test_episodes, -1, device)
    export_discrete(model, 0, str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best", "best_val_success": best_val[0], **final,
                   "minutes": round((time.time() - t0) / 60, 1)})

    envs.close()
    val_envs.close()
    test_envs.close()


if __name__ == "__main__":
    main()
