"""exp00005: 倉庫番(10 x 10・箱 4 個の Boxoban)を PPO で学習し、面の出し方(カリキュラム)の効果を比べる。

元: exp00004 の train_ppo.py(PPO、評価・記録・途中で止める仕組み)。
元との違い:
- 環境: 1 つの Unity に盤面を boards 個並べ、Unity を num_procs 個動かす(sokoban_env.SokobanVecEnv)。
  面は Python が決めて送る。観測はマスの中身の番号 100 個(盤面全体)、行動は 5 つ(何もしない・上下左右)。
  報酬は gym-sokoban・Boxoban の標準(1 手 -0.1、箱を目標に乗せる +1・外す -1、全部乗せる +10、120 手で打ち切り)
- 方策: 記憶なし。マスの番号を「壁・目標・箱・人」の 4 枚の面にして、残差のある畳み込み(IMPALA の形、64 チャンネル、
  3 ブロック)→ 全結合 256 → 行動・価値(lib_common の GridEncoder + MultiDiscreteActorCritic)
- PPO の設定: CleanRL の ppo_procgen と同じ(学習率 5e-4 を線形に下げる、エポック 3、ミニバッチ 8、エントロピー 0.01、
  GAE の λ 0.95)。割引率だけ 0.99(1 エピソードが最大 120 手と短いため)
- --curriculum で面の出し方を選ぶ(1 つの run で変えるのはこれだけ):
  - none: 最初から Boxoban の学習の面(90 万面)から一様に出す
  - stages: 自作の箱 1 個 → 2 個 → 3 個 → Boxoban の順。今の段階の学習の面の直近 2,000 エピソードの成功率が
    0.8 以上になったら次の段階へ(Boxoban の段階は最後まで続ける)
  - plr: Prioritized Level Replay(lib_common の level_replay.py。dcd の設定)。新しい面は Boxoban の学習の面から一様に出す
- 評価: 評価のたびに Unity を起動し直し、面を 1 つずつ 1 回ずつ解かせる(方策の確率どおりの行動)。
  val は Boxoban の valid の最初の 1,000 面、test は Boxoban の test の 1,000 面(論文と同じ test)。
  あわせて自作の箱 1〜3 個の test(各 1,000 面)も記録する。best は val の成功率で選ぶ。
  最後に best の重みで val・test・Boxoban の medium(valid の最初の 1,000 面)・hard(最初の 1,000 面)を測る
- --init-from で、学習済みの重み(例: none の best.pt)から続きを学習できる(Adam と学習率の下げ方は最初から)

使い方:
    .venv/bin/python -u unity/exp00005_sokoban/train_ppo.py --run-name none_s1 --curriculum none --seed 1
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

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
sys.path.insert(0, str(EXP_DIR))
from lib_common.algorithms.level_replay import PrioritizedLevelReplay  # noqa: E402
from lib_common.algorithms.ppo import PPOHyperParams, compute_gae, ppo_update  # noqa: E402
from lib_common.export.mlagents_onnx import export_discrete  # noqa: E402
from lib_common.models.grid_encoder import GridEncoder  # noqa: E402
from lib_common.models.vision_actor_critic import MultiDiscreteActorCritic  # noqa: E402
from lib_common.run_log import log  # noqa: E402
from sokoban_env import LevelBank, SokobanVecEnv  # noqa: E402

BUILD = EXP_DIR.parent / "builds" / "exp00005" / "linux" / "Sokoban.x86_64"

# マスの番号(SokobanAgent.cs の Wall〜PlayerOnTarget)→ (壁, 目標, 箱, 人)
CODE_FEATURES = np.array([
    [1, 0, 0, 0],  # 0 壁
    [0, 0, 0, 0],  # 1 床
    [0, 1, 0, 0],  # 2 目標
    [0, 0, 1, 0],  # 3 箱
    [0, 1, 1, 0],  # 4 目標の上の箱
    [0, 0, 0, 1],  # 5 人
    [0, 1, 0, 1],  # 6 目標の上の人
], np.float32)

STAGES = ["boxes1_train", "boxes2_train", "boxes3_train", "boxoban_train"]


@dataclass
class Config:
    run_name: str = "debug"
    curriculum: str = "none"  # none / stages / plr
    seed: int = 1
    total_steps: int = 200_000_000
    num_procs: int = 8
    boards: int = 128  # Unity 1 つあたりの盤面の数(環境の数 = num_procs × boards)
    num_steps: int = 64  # 1 回の収集の長さ
    learning_rate: float = 5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 8
    update_epochs: int = 3
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    clip_coef: float = 0.2
    max_grad_norm: float = 0.5
    channels: int = 64
    blocks: int = 3
    hidden: int = 256
    # カリキュラム(stages)
    stage_window: int = 2000
    stage_threshold: float = 0.8
    # PLR(dcd の設定)
    plr_buffer: int = 4000
    plr_replay_prob: float = 0.5
    plr_rho: float = 0.5
    plr_temperature: float = 0.1
    plr_staleness: float = 0.3
    plr_weight_refresh: int = 1  # 選ぶ確率を何回ごとに計算し直すか(1 = 毎回。保持を数万面以上にするときは 256)
    # 評価
    eval_interval: int = 10_000_000
    eval_levels: int = 1000
    eval_procs: int = 2
    eval_boards: int = 128
    worker_offset: int = 100  # 通信のポートの番号の始まり(同時に回す run ごとにずらす)
    init_from: str = ""  # 続きから学習するときの重み(best.pt など)。空なら乱数で初期化する


def make_model(cfg: Config | dict) -> MultiDiscreteActorCritic:
    c = cfg if isinstance(cfg, dict) else asdict(cfg)
    encoder = GridEncoder(10, 10, CODE_FEATURES, c["channels"], c["blocks"], c["hidden"])
    return MultiDiscreteActorCritic(encoder, [5])


class StageCurriculum:
    """手で決めた段階を、成功率がしきい値を超えたら進める。"""

    def __init__(self, bank: LevelBank, window: int, threshold: float, rng: np.random.Generator):
        self.bank, self.window, self.threshold, self.rng = bank, window, threshold, rng
        self.stage = 0
        self.recent: deque[bool] = deque(maxlen=window)

    def sample(self, n: int) -> list[int]:
        name = STAGES[self.stage]
        count = len(self.bank.levels(name))
        return [LevelBank.tag(name, int(i)) for i in self.rng.integers(0, count, n)]

    def record(self, tag: int, solved: bool) -> bool:
        """終わったエピソードを数える。段階が進んだら True。"""
        if LevelBank.set_name(tag) != STAGES[self.stage]:
            return False  # 前の段階の面(待ち行列に残っていたもの)は数えない
        self.recent.append(solved)
        if (self.stage < len(STAGES) - 1 and len(self.recent) == self.window
                and np.mean(self.recent) >= self.threshold):
            self.stage += 1
            self.recent.clear()
            return True
        return False


@torch.no_grad()
def evaluate(model, cfg: Config, bank: LevelBank, set_name: str, worker_base: int, device) -> dict:
    """面の集まり set_name の最初の eval_levels 面を、1 面 1 回ずつ解かせる(方策の確率どおりの行動)。"""
    torch.cuda.empty_cache()
    count = min(cfg.eval_levels, len(bank.levels(set_name)))
    todo = [LevelBank.tag(set_name, i) for i in range(count)]
    filler = LevelBank.tag("boxoban_train", 0)  # 余った盤面に出す面(数えない)
    queue = deque(todo)
    sample = lambda n: [queue.popleft() if queue else filler for _ in range(n)]
    env = SokobanVecEnv(str(BUILD), cfg.eval_procs, cfg.eval_boards, worker_base, cfg.seed, bank, sample)
    pending = set(todo)
    results: dict[int, tuple[bool, int]] = {}
    try:
        while pending:
            obs = torch.as_tensor(env.obs, device=device)
            action, _, _, _ = model.get_action_and_value(obs)
            _, episodes, _ = env.step(action[:, 0].cpu().numpy())
            for e in episodes:
                if e.tag in pending:
                    pending.discard(e.tag)
                    results[e.tag] = (e.solved, e.length)
    finally:
        env.close()
    solved = np.array([results[t][0] for t in todo])
    lengths = np.array([results[t][1] for t in todo])
    torch.cuda.empty_cache()
    return {"success": round(float(solved.mean()), 4), "levels": count,
            "solved_moves": round(float(lengths[solved].mean()), 1) if solved.any() else None}


def run_evals(model, cfg, bank, sets: list[str], device) -> dict:
    model.eval()
    base = cfg.worker_offset + cfg.num_procs
    out = {name: evaluate(model, cfg, bank, name, base, device) for name in sets}
    model.train()
    return out


EVAL_SETS = ["boxoban_valid", "boxoban_test", "boxes1_test", "boxes2_test", "boxes3_test"]
FINAL_SETS = ["boxoban_valid", "boxoban_test", "boxoban_medium_valid", "boxoban_hard"]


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
    bank = LevelBank()
    num_train = len(bank.levels("boxoban_train"))

    # 面の出し方
    curriculum = plr = None
    if cfg.curriculum == "none":
        sample = lambda n: [LevelBank.tag("boxoban_train", int(i)) for i in rng.integers(0, num_train, n)]
    elif cfg.curriculum == "stages":
        curriculum = StageCurriculum(bank, cfg.stage_window, cfg.stage_threshold, rng)
        sample = curriculum.sample
    elif cfg.curriculum == "plr":
        plr = PrioritizedLevelReplay(lambda r: LevelBank.tag("boxoban_train", int(r.integers(0, num_train))),
                                     cfg.plr_buffer, cfg.plr_replay_prob, cfg.plr_rho, cfg.plr_temperature,
                                     cfg.plr_staleness, seed=cfg.seed, weight_refresh=cfg.plr_weight_refresh)
        sample = plr.sample
    else:
        raise ValueError(cfg.curriculum)

    t0 = time.time()
    env = SokobanVecEnv(str(BUILD), cfg.num_procs, cfg.boards, cfg.worker_offset, cfg.seed, bank, sample)
    N, T = env.num_envs, cfg.num_steps
    log(log_path, {"event": "envs_ready", "envs": N, "seconds": round(time.time() - t0, 1)})

    model = make_model(cfg).to(device)
    if cfg.init_from:
        # 重みだけを読み込む。Adam の状態と学習率の下げ方は新しく始める
        model.load_state_dict(torch.load(cfg.init_from, map_location=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    hp = PPOHyperParams(gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, num_minibatches=cfg.num_minibatches,
                        update_epochs=cfg.update_epochs, clip_coef=cfg.clip_coef, ent_coef=cfg.ent_coef,
                        vf_coef=cfg.vf_coef, max_grad_norm=cfg.max_grad_norm)
    log(log_path, {"event": "model", "params": sum(p.numel() for p in model.parameters())})

    obs_buf = torch.zeros((T, N, 100), dtype=torch.uint8, device=device)
    act_buf = torch.zeros((T, N, 1), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)  # ステップ t の観測がエピソードの最初か
    val_buf = torch.zeros((T, N), device=device)
    end_buf = np.zeros((T, N), bool)      # ステップ t でエピソードが終わったか(PLR の点数用)
    tag_buf = np.zeros((T, N), np.int64)  # ステップ t のエピソードの面
    # PLR: 収集をまたいで続くエピソードの、正の価値の誤差の和と手数
    plr_sum = np.zeros(N)
    plr_cnt = np.zeros(N)

    next_done = torch.zeros(N, device=device)
    num_updates = cfg.total_steps // (N * T)
    global_step = 0
    next_eval = cfg.eval_interval
    best_val = -1.0
    recent = deque(maxlen=2000)  # 学習の面の直近のエピソード(解けたか、手数)
    recent_replay, recent_new = deque(maxlen=2000), deque(maxlen=2000)  # PLR: 再生した面 / 新しい面の解けたか
    start = time.time()

    for update in range(1, num_updates + 1):
        if cfg.anneal_lr:
            optimizer.param_groups[0]["lr"] = cfg.learning_rate * (1 - (update - 1) / num_updates)
        t_collect = time.time()
        finished = []
        for t in range(T):
            obs = torch.as_tensor(env.obs, device=device)
            obs_buf[t] = obs.to(torch.uint8)
            done_buf[t] = next_done
            with torch.no_grad():
                action, logp, _, value = model.get_action_and_value(obs)
            act_buf[t], logp_buf[t], val_buf[t] = action, logp, value
            result, episodes, tags = env.step(action[:, 0].cpu().numpy())
            done = result.terminated | result.truncated
            reward = result.reward.copy()
            # 打ち切り(120 手)は、終わった時点の観測の価値で後を補う
            if result.truncated.any():
                idx = np.flatnonzero(result.truncated)
                with torch.no_grad():
                    final_v = model.get_value(torch.as_tensor(result.final_obs[idx], device=device))
                reward[idx] += cfg.gamma * final_v.cpu().numpy()
            rew_buf[t] = torch.as_tensor(reward, device=device)
            next_done = torch.as_tensor(done, dtype=torch.float32, device=device)
            end_buf[t], tag_buf[t] = done, tags
            finished += episodes
        global_step += N * T
        collect_seconds = time.time() - t_collect

        with torch.no_grad():
            next_value = model.get_value(torch.as_tensor(env.obs, device=device))
        advantages, returns = compute_gae(rew_buf, val_buf, done_buf, next_value, next_done, cfg.gamma, cfg.gae_lambda)

        # PLR: エピソードごとの点数 = 正の優位度の平均(収集をまたぐエピソードは手数で重みをつけて合わせる)
        if plr is not None:
            pos_adv = advantages.clamp(min=0).cpu().numpy()
            for t in range(T):
                plr_sum += pos_adv[t]
                plr_cnt += 1
                for slot in np.flatnonzero(end_buf[t]):
                    plr.update(int(tag_buf[t, slot]), plr_sum[slot] / plr_cnt[slot])
                plr_sum[end_buf[t]] = 0
                plr_cnt[end_buf[t]] = 0

        for e in finished:
            recent.append((e.solved, e.length))
            if plr is not None:
                replay = plr.issued_replay.pop(e.tag, None)
                if replay is not None:
                    (recent_replay if replay else recent_new).append(e.solved)
            if curriculum is not None and curriculum.record(e.tag, e.solved):
                log(log_path, {"event": "stage", "global_step": global_step, "stage": curriculum.stage,
                               "levels": STAGES[curriculum.stage]})

        t_update = time.time()
        stats = ppo_update(model, optimizer, hp, obs_buf.flatten(0, 1), act_buf.flatten(0, 1),
                           logp_buf.flatten(0, 1), advantages.flatten(), returns.flatten(), val_buf.flatten(0, 1),
                           obs_transform=lambda x: x.float())
        update_seconds = time.time() - t_update

        solved = [s for s, _ in recent]
        record = {"event": "train", "update": update, "global_step": global_step,
                  "train_success": round(float(np.mean(solved)), 4) if solved else None,
                  "train_episodes": len(finished),
                  "sps": int(global_step / (time.time() - start)),
                  "collect_s": round(collect_seconds, 2), "update_s": round(update_seconds, 2), **stats}
        if curriculum is not None:
            record["stage"] = curriculum.stage
        if plr is not None:
            record["plr_filled"] = round(plr.proportion_filled, 3)
            record["plr_replayed"] = plr.replayed
            record["train_success_replay"] = round(float(np.mean(recent_replay)), 4) if recent_replay else None
            record["train_success_new"] = round(float(np.mean(recent_new)), 4) if recent_new else None
        log(log_path, record)

        if global_step >= next_eval or update == num_updates:
            next_eval += cfg.eval_interval
            result = run_evals(model, cfg, bank, EVAL_SETS, device)
            val = result["boxoban_valid"]["success"]
            if val > best_val:
                best_val = val
                torch.save(model.state_dict(), run_dir / "best.pt")
            torch.save(model.state_dict(), run_dir / "last.pt")
            log(log_path, {"event": "eval", "update": update, "global_step": global_step, **result,
                           "best_val_success": best_val})
            if (run_dir / "STOP").exists():
                log(log_path, {"event": "early_stop", "global_step": global_step})
                break
    env.close()

    # best の重みで最後の評価
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    final = run_evals(model, cfg, bank, FINAL_SETS, device)
    export_discrete(model, 0, str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best", "best_val_success": best_val, **final,
                   "minutes": round((time.time() - start) / 60, 1)})


if __name__ == "__main__":
    main()
