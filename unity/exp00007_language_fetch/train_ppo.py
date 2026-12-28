"""exp00007: 言葉の指示で物を台に運ぶ方策を、LSTM を持つ PPO で学習する。

方策: 画像(64 × 64)を IMPALA の CNN に通し、指示のベクトルで FiLM をかけ、[画像の特徴, 持っているか, 指示] を
LSTM(256)に通して行動 6 つの分布と価値を出す(lib_common/models/language_encoder.py)。
指示のベクトルは --language で選ぶ:
- tokens: 単語の番号から、単語の埋め込みと GRU(どちらも学習する)で作る
- embedding: all-MiniLM-L6-v2 の文の埋め込み(384 次元、固定)を全結合で縮める
--random-look false なら、学習の見た目(床・壁の色、明かり)を既定のものだけにする。
--text-aug true なら、学習の指示の文を多くの文の型(1,282 個)と類義語から作る(test の言い換えの単語は使わない)。
--curriculum true なら、学習の配置を易しいものから始める(Curriculum)。val・test の配置はどの条件でも同じ(本来の配置)。
--curriculum-growth を 0 より大きくすると、距離の上限を手で決めた段階でなく、その割合ずつ細かく広げる。
--wrong-penalty・--time-penalty・--grab-penalty・--grab-fail-penalty で、違う置き方・時間・目標でない物をつかんだとき・つかめなかった「つかむ」の罰を報酬に足す(既定は 0 = 罰なし)。

PPO は LSTM のある形(CleanRL の ppo_atari_lstm と同じ。lib_common/algorithms/ppo.py の ppo_update_recurrent)。
評価は、決まった配置の val・test 4 種(各 200 エピソード)を、最も確率が高い行動で 1 回ずつ。best は val の成功率で選ぶ。

使い方:
    .venv/bin/python -u unity/exp00007_language_fetch/train_ppo.py --run-name base_s1 --language tokens --seed 1
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from einops import rearrange
import torch
from mlagents_envs.exception import UnityEnvironmentException, UnityTimeOutException

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
sys.path.insert(0, str(EXP_DIR))
from fetch_env import BUILD, IMAGE_DIM, IMAGE_SIZE, MAX_DECISIONS, FetchVecEnv  # noqa: E402
from instructions import (AUG_TRAIN_WORDS, EVAL_EPISODES, MAX_TOKENS, SPLITS, TRAIN_SEEDS, TRAIN_WORDS,  # noqa: E402
                          COLORS, SHAPES, make_episode, token_map, tokenize)
from lib_common.algorithms.ppo import PPOHyperParams, compute_gae, ppo_update_recurrent  # noqa: E402
from lib_common.export.mlagents_onnx import export_recurrent_image_vector_discrete  # noqa: E402
from lib_common.models.language_encoder import LanguageImageEncoder  # noqa: E402
from lib_common.models.vision_actor_critic import RecurrentMultiDiscreteActorCritic  # noqa: E402
from lib_common.run_log import log  # noqa: E402

NUM_ACTIONS = 6  # 何もしない・前・後ろ・左に回る・右に回る・つかむ/置く


@dataclass
class Config:
    run_name: str = "debug"
    language: str = "tokens"  # tokens / embedding
    random_look: bool = True
    text_aug: bool = False  # 学習の指示の文を、多くの文の型・類義語から作る(instructions.AUG_TEMPLATES)
    curriculum: bool = False  # 学習の配置を、物・台・台車が近いものから始めて広げていく
    curriculum_reaches: str = "30,60,120,240,480"  # 段階ごとの距離の上限(cm。重ならない最小の距離に足す)。最後の段階の次は上限なし
    curriculum_threshold: float = 0.5  # 今の段階の直近 curriculum_window 個の成功率がこれ以上なら次へ
    # 0 以上なら、次へ進む成功率を、最初の段階の curriculum_threshold から最後の段階のこの値まで段階ごとに等しく下げる
    curriculum_threshold_end: float = -1.0
    curriculum_window: int = 500
    curriculum_max_steps: int = 2_000_000  # 1 つの段階にかける判断の回数の上限(超えたら成功率によらず次へ)。0 なら上限なし
    # 0 より大きいと、curriculum_reaches の代わりに、curriculum_start cm から curriculum_growth の割合ずつ広げた細かい段階
    # (30, 33, 36, … cm)を使う。curriculum_end cm 以上になったら上限なし
    curriculum_growth: float = 0.0
    curriculum_start: int = 30
    curriculum_end: int = 1000
    # true なら、距離の上限の代わりに、物・台・台車をすべて部屋の中のランダムな中心から 2 m + 上限 以内に寄せる
    # (近さで当たる割合が偶然と同じになる)。上限 238 cm 以上で部屋全体を覆い、本来の配置と同じになる。linux_v4 のビルドが要る
    curriculum_cluster: bool = False
    # 報酬に足す罰(Unity の報酬はそのまま、Python 側で足す)。wrong_penalty: 違う物・違う台・床に置いて終わったとき。
    # time_penalty: 判断 1 回ごとに time_penalty / 150(150 回の打ち切りまでで合計 time_penalty)
    wrong_penalty: float = 0.0
    time_penalty: float = 0.0
    # grab_penalty: 目標でない物をつかんだ時点の罰。観測の「持っているか」が 0 → 1 になった判断で、目標を初めてつかんだ
    # ときの報酬(+0.1)が付いていなければ目標でない物(置くと終わるので、目標を 2 回つかむことはない)
    grab_penalty: float = 0.0
    # grab_fail_penalty: 何も持っていないときに「つかむ」を選んだのに、何もつかめなかった判断ごとの罰
    grab_fail_penalty: float = 0.0
    # still_penalty: 10 回前の判断のときの位置から 0.5 m 未満しか動いていない判断ごとの罰(Unity の側でつける。linux_v5 が要る)。
    # その場で回り続ける・その場で「つかむ」を押し続けるのを減らす
    still_penalty: float = 0.0
    # 0 より大きいと、指示のベクトルから目標の物の色・形と台の色を当てる補助の損失を足す(更新ごとに、学習の指示の文
    # lang_aux_batch 個で、言葉の部分と当てる層だけを別の Adam で lang_aux_steps 歩)。指示のベクトルが物の語を区別するようにする
    lang_aux_coef: float = 0.0
    lang_aux_batch: int = 256
    lang_aux_steps: int = 10
    # 0 より大きいと、方策の特徴(画像 + 指示)から「今向かうべきもの(持っていなければ目標の物、持っていれば目標の台)が
    # 画像の左・中央・右のどこにあるか、視界の外か」を当てる補助の損失を足す(正解は Unity から学習のときだけ届く。linux_v6)。
    # 集めた判断ごとに、方策の特徴を作る部分と当てる層だけを別の Adam で 1 周。指示の語と画像の中の物を結び付けるため
    vision_aux_coef: float = 0.0
    # true なら、上の補助の損失に「目標と色だけ同じ物」「形だけ同じ物」が画像のどこにあるかを当てる 2 つを足す(linux_v7)。
    # 色の語・形の語を別々に画像と結び付け、学習で目標にしなかった「色 × 形」にも通じるようにするため
    vision_aux_mates: bool = False
    seed: int = 1
    total_steps: int = 20_000_000  # 判断の回数の合計(全台車)
    num_procs: int = 8
    rooms: int = 16  # Unity 1 つあたりの部屋の数(台車の数 = num_procs × rooms)
    num_steps: int = 128
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 8
    update_epochs: int = 4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    clip_coef: float = 0.2
    max_grad_norm: float = 0.5
    eval_interval: int = 2_000_000
    eval_procs: int = 8
    # Unity 1 つの部屋が多いと、1 回の判断の通信(画像 64 × 64 を部屋の数だけ、終わった台車は 2 枚)が gRPC の上限 4 MB を
    # 超えて Unity が切れる(50 部屋で 4.49 MB になった)。学習と同じ 16 にする
    eval_rooms: int = 16
    worker_offset: int = 400


class Curriculum:
    """学習の配置の距離の上限を、学習中の成功率で広げていく(exp00005 の stages と同じ形の、手で決めた段階)。

    段階 k では、目標の物を目標の台の近く、台車を目標の物の近くに置く(重ならない最小の距離 + reaches[k] cm 以内)。
    今の段階の配置のエピソードの直近 window 個の成功率が threshold 以上、またはその段階で max_steps 回の判断を
    使ったら次の段階へ。最後の段階の次は上限なし(本来の配置。val・test と同じ)。
    """

    def __init__(self, cfg: Config, enabled: bool) -> None:
        if not enabled:
            self.reaches = []
        elif cfg.curriculum_growth > 0:
            # 細かい段階: start × (1 + growth)^k を end 未満まで(重なった値は 1 つに)
            reaches = [cfg.curriculum_start * (1 + cfg.curriculum_growth) ** k for k in range(1000)]
            self.reaches = sorted({round(r) for r in reaches if r < cfg.curriculum_end})
        else:
            self.reaches = [int(r) for r in cfg.curriculum_reaches.split(",")]
        self.cfg = cfg
        self.stage = 0
        self.stage_start = 0
        self.results: deque = deque(maxlen=cfg.curriculum_window)

    @property
    def reach(self) -> int:
        return self.reaches[self.stage] if self.stage < len(self.reaches) else 0

    @property
    def threshold(self) -> float:
        """今の段階で次へ進む成功率。"""
        start, end = self.cfg.curriculum_threshold, self.cfg.curriculum_threshold_end
        if end < 0 or len(self.reaches) < 2:
            return start
        return start + (end - start) * self.stage / (len(self.reaches) - 1)

    def update(self, episodes, global_step: int) -> dict | None:
        """終わったエピソードを数え、次の段階に進んだら記録(dict)を返す。"""
        if self.reach == 0:
            return None
        self.results.extend(e.success for e in episodes if abs(e.spec.reach) == self.reach)
        rate = float(np.mean(self.results)) if self.results else 0.0
        full = len(self.results) == self.results.maxlen
        too_long = 0 < self.cfg.curriculum_max_steps <= global_step - self.stage_start
        if (full and rate >= self.threshold) or too_long:
            record = {"event": "curriculum", "global_step": global_step, "from_reach": self.reach,
                      "success_rate": round(rate, 4), "threshold": round(self.threshold, 4), "episodes": len(self.results),
                      "reason": "threshold" if full and rate >= self.threshold else "max_steps"}
            self.stage += 1
            self.stage_start = global_step
            self.results.clear()
            record["to_reach"] = self.reach
            return record
        return None


def make_model(cfg: Config | dict) -> RecurrentMultiDiscreteActorCritic:
    c = cfg if isinstance(cfg, dict) else asdict(cfg)
    if c["language"] == "tokens":
        known = AUG_TRAIN_WORDS if c.get("text_aug") else TRAIN_WORDS  # 学習の文に出てくる単語(ほかは「知らない単語」)
        encoder = LanguageImageEncoder(IMAGE_SIZE, "tokens", MAX_TOKENS, token_map=token_map(known))
    else:
        from sentence_embedding import EMBED_DIM
        encoder = LanguageImageEncoder(IMAGE_SIZE, "embedding", EMBED_DIM)
    return RecurrentMultiDiscreteActorCritic(encoder, [NUM_ACTIONS], hidden=256)


class ObsConverter:
    """Unity の観測(指示 = 単語の番号)を、方策の入力の形にする(embedding なら単語の番号を文の埋め込みに置き換える)。"""

    def __init__(self, language: str, device: torch.device) -> None:
        self.device = device
        self.embedder = None
        if language == "embedding":
            from sentence_embedding import SentenceEmbedder
            self.embedder = SentenceEmbedder(device)

    def __call__(self, obs: np.ndarray) -> torch.Tensor:
        if self.embedder is not None:
            obs = self.embedder.replace_tokens(obs)
        return torch.as_tensor(obs, dtype=torch.float32, device=self.device)


def build_path(cfg: Config) -> str:
    """補助の損失の正解は linux_v6、動かないことへの罰は linux_v5、寄せる配置は linux_v4 から(新しい版は前の版に足したもの)。
    ほかは今までと同じビルド。"""
    version = ("linux_v7" if cfg.vision_aux_mates else "linux_v6" if cfg.vision_aux_coef > 0 else "linux_v5" if cfg.still_penalty > 0
               else "linux_v4" if cfg.curriculum_cluster else None)
    return str(BUILD.parents[1] / version / BUILD.name) if version else str(BUILD)


@torch.no_grad()
def evaluate(model, convert: ObsConverter, cfg: Config, device) -> dict:
    """val と test 4 種(各 EVAL_EPISODES 個の決まった配置)を、最も確率が高い行動で 1 回ずつ。"""
    torch.cuda.empty_cache()
    specs = [make_episode(split, start + k) for split, start in SPLITS.items() for k in range(EVAL_EPISODES)]
    split_of = {s.seed: split for s in specs for split, start in SPLITS.items() if start <= s.seed < start + EVAL_EPISODES}
    queue = deque(specs)
    filler = itertools.count(900_000)  # 余った台車に出す学習の配置(数えない)
    sample = lambda n: [queue.popleft() if queue else make_episode("train", next(filler)) for _ in range(n)]
    env = FetchVecEnv(cfg.eval_procs, cfg.eval_rooms, cfg.worker_offset + cfg.num_procs, cfg.seed, sample,
                      build=build_path(cfg))
    pending = set(split_of)
    results = {}
    try:
        state = model.initial_state(env.num_envs, device)
        done = torch.ones(env.num_envs, device=device)
        while pending:
            action, state = model.greedy_action(convert(env.obs), state, done)
            result, episodes = env.step(action.cpu().numpy())
            done = torch.as_tensor(result.terminated | result.truncated, dtype=torch.float32, device=device)
            for e in episodes:
                if e.spec.seed in pending:
                    pending.discard(e.spec.seed)
                    results[e.spec.seed] = e
    finally:
        env.close()
    torch.cuda.empty_cache()
    out = {}
    for split in SPLITS:
        eps = [e for seed, e in results.items() if split_of[seed] == split]
        ok = [e for e in eps if e.success]
        out[split] = {"success_rate": round(len(ok) / len(eps), 4), "episodes": len(eps),
                      "wrong_rate": round(sum(e.terminated and not e.success for e in eps) / len(eps), 4),
                      "decisions": round(float(np.mean([e.decisions for e in ok])), 1) if ok else None}
    return out


def evaluate_with_retry(model, convert, cfg: Config, device, tries: int = 3) -> dict:
    """evaluate を、評価用の Unity が途中で落ちたときだけやり直す(同じ配置を同じ行動で動かすので結果の条件は同じ)。"""
    for k in range(tries):
        try:
            model.eval()
            return evaluate(model, convert, cfg, device)
        except (UnityEnvironmentException, UnityTimeOutException) as e:
            if k == tries - 1:
                raise
            print(f"評価用の Unity が落ちたのでやり直す({k + 1} 回目): {e!r}", flush=True)
        finally:
            model.train()


def score(result: dict) -> tuple[float, float]:
    """best の選び方: val の成功率が高い方、同じなら成功までの判断の回数が少ない方。"""
    return result["val"]["success_rate"], -(result["val"]["decisions"] or 1e9)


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
    convert = ObsConverter(cfg.language, device)

    curriculum = Curriculum(cfg, cfg.curriculum)
    sign = -1 if cfg.curriculum_cluster else 1  # Unity は負の上限を「寄せる」配置として読む(FetchRoom.Setup)
    sample = lambda n: [replace(make_episode("train", int(s), cfg.random_look, cfg.text_aug), reach=sign * curriculum.reach)
                        for s in rng.integers(0, TRAIN_SEEDS, n)]
    t0 = time.time()
    env = FetchVecEnv(cfg.num_procs, cfg.rooms, cfg.worker_offset, cfg.seed, sample, build=build_path(cfg),
                      still_penalty=cfg.still_penalty, aux_labels=0 if cfg.vision_aux_coef <= 0 else 2 if cfg.vision_aux_mates else 1)
    next_obs = convert(env.obs)
    N, T, D = env.num_envs, cfg.num_steps, next_obs.shape[1]
    log(log_path, {"event": "envs_ready", "envs": N, "obs_size": D, "seconds": round(time.time() - t0, 1)})

    model = make_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    if cfg.lang_aux_coef > 0:
        # 指示のベクトル (B, 128) → [物の色 4, 物の形 3, 台の色 4] のロジット (B, 11)
        lang_aux = torch.nn.Linear(model.encoder.lang_dim, 2 * len(COLORS) + len(SHAPES)).to(device)
        lang_params = [p for n, p in model.encoder.named_parameters() if n.split(".")[0] in ("word_embedding", "gru", "lang_fc")]
        aux_optimizer = torch.optim.Adam(lang_params + list(lang_aux.parameters()), lr=cfg.learning_rate, eps=1e-5)
    if cfg.vision_aux_coef > 0:
        # 方策の特徴 (B, out_dim) → [視界の外, 左, 中央, 右] のロジット (B, 4)
        vision_heads = 3 if cfg.vision_aux_mates else 1  # 当てるもの: 目標(と、色だけ同じ物・形だけ同じ物)
        vision_aux = torch.nn.Linear(model.encoder.out_dim, 4 * vision_heads).to(device)
        vision_optimizer = torch.optim.Adam(list(model.encoder.parameters()) + list(vision_aux.parameters()),
                                            lr=cfg.learning_rate, eps=1e-5)
    hp = PPOHyperParams(gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, num_minibatches=cfg.num_minibatches,
                        update_epochs=cfg.update_epochs, clip_coef=cfg.clip_coef, ent_coef=cfg.ent_coef,
                        vf_coef=cfg.vf_coef, max_grad_norm=cfg.max_grad_norm)
    log(log_path, {"event": "model", "params": sum(p.numel() for p in model.parameters())})

    obs_buf = torch.zeros((T, N, D), device=device)
    act_buf = torch.zeros((T, N, 1), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)
    label_buf = torch.full((T, N, 3), -1, dtype=torch.long, device=device)  # 補助の損失の正解(-1 = 使わない)

    lstm_state = model.initial_state(N, device)
    next_done = torch.ones(N, device=device)
    num_updates = cfg.total_steps // (N * T)
    global_step = 0
    next_eval = cfg.eval_interval
    best = None
    recent = deque(maxlen=1000)  # 直近の学習のエピソード(成功したか, 違う物・台に置いたか, 判断の回数, 報酬の和)
    start = time.time()

    for update in range(1, num_updates + 1):
        if cfg.anneal_lr:
            optimizer.param_groups[0]["lr"] = cfg.learning_rate * (1 - (update - 1) / num_updates)
        t_collect = time.time()
        initial_state = (lstm_state[0].clone(), lstm_state[1].clone())
        finished = []
        grabs = np.zeros(3, np.int64)  # この更新の間に つかんだ回数(目標, 目標でない物)と、つかめなかった「つかむ」の回数
        for t in range(T):
            obs_buf[t] = next_obs
            label_buf[t] = torch.as_tensor(env.labels, device=device)  # next_obs と同じ時点の正解
            done_buf[t] = next_done
            with torch.no_grad():
                action, logp, _, value, lstm_state = model.get_action_and_value(next_obs, lstm_state, next_done)
            act_buf[t], logp_buf[t], val_buf[t] = action, logp, value
            holding_before = env.obs[:, IMAGE_DIM].copy()  # 観測の「持っているか」(画像のすぐ後ろ)
            result, episodes = env.step(action.cpu().numpy())
            reward = torch.as_tensor(result.reward, dtype=torch.float32, device=device)
            # 罰: 判断ごとの時間の罰と、置いて終わったが成功でないとき(成功の報酬は 0.1 以上、失敗は 0)の罰
            wrong = torch.as_tensor(result.terminated & (result.reward <= 0.05), dtype=torch.float32, device=device)
            # 目標でない物をつかんだ判断(終わった判断の観測は次のエピソードのものなので除く)
            ended = result.terminated | result.truncated
            grabbed = (holding_before < 0.5) & (result.obs[:, IMAGE_DIM] > 0.5) & ~ended
            wrong_grab = torch.as_tensor(grabbed & (result.reward < 0.05), dtype=torch.float32, device=device)
            grab_fail = ((action.cpu().numpy().reshape(-1) == 5) & (holding_before < 0.5)
                         & (result.obs[:, IMAGE_DIM] < 0.5) & ~ended)
            reward -= (cfg.time_penalty / MAX_DECISIONS + cfg.wrong_penalty * wrong + cfg.grab_penalty * wrong_grab
                       + cfg.grab_fail_penalty * torch.as_tensor(grab_fail, dtype=torch.float32, device=device))
            # 打ち切り(150 回)は、打ち切られた時点の観測の価値で後を補う(exp00004 と同じ)
            if result.truncated.any():
                idx = np.flatnonzero(result.truncated)
                sub = torch.as_tensor(idx, device=device)
                with torch.no_grad():
                    final_v = model.get_value(convert(result.final_obs[idx]), (lstm_state[0][:, sub], lstm_state[1][:, sub]),
                                              torch.zeros(len(idx), device=device))
                reward[sub] += cfg.gamma * final_v
            rew_buf[t] = reward
            next_obs = convert(result.obs)
            next_done = torch.as_tensor(result.terminated | result.truncated, dtype=torch.float32, device=device)
            finished += episodes
            grabs += [int((grabbed & (result.reward >= 0.05)).sum()), int((grabbed & (result.reward < 0.05)).sum()), int(grab_fail.sum())]
        global_step += N * T
        collect_seconds = time.time() - t_collect

        with torch.no_grad():
            next_value = model.get_value(next_obs, lstm_state, next_done)
        advantages, returns = compute_gae(rew_buf, val_buf, done_buf, next_value, next_done, cfg.gamma, cfg.gae_lambda)

        t_update = time.time()
        stats = ppo_update_recurrent(model, optimizer, hp, obs_buf, act_buf, logp_buf, advantages, returns,
                                     val_buf, done_buf, initial_state)
        for _ in range(cfg.lang_aux_steps if cfg.lang_aux_coef > 0 else 0):
            specs = [make_episode("train", int(s), cfg.random_look, cfg.text_aug)
                     for s in rng.integers(0, TRAIN_SEEDS, cfg.lang_aux_batch)]
            # 観測と同じ形 [持っているか, 単語の番号 × 12] にして変換する(embedding なら単語の番号 → 文の埋め込み 384)
            tokens = np.array([[0.0] + tokenize(s.text) for s in specs], dtype=np.float32)  # (B, 13)
            lang = convert(tokens)[:, 1:]  # (B, 12) または (B, 384)
            logits = lang_aux(model.encoder.encode_language(lang))  # (B, 11)
            labels = [torch.tensor([COLORS.index(s.color) for s in specs], device=device),
                      torch.tensor([SHAPES.index(s.shape) for s in specs], device=device),
                      torch.tensor([COLORS.index(s.pad) for s in specs], device=device)]
            parts = logits.split([len(COLORS), len(SHAPES), len(COLORS)], dim=1)
            aux_loss = sum(torch.nn.functional.cross_entropy(p, y) for p, y in zip(parts, labels))
            aux_optimizer.zero_grad()
            (cfg.lang_aux_coef * aux_loss).backward()
            aux_optimizer.step()
            stats["lang_aux_loss"] = round(aux_loss.item(), 4)
        if cfg.vision_aux_coef > 0:
            flat_obs = rearrange(obs_buf, "t n d -> (t n) d")  # (T, N, D) → (T·N, D)
            flat_labels = rearrange(label_buf, "t n k -> (t n) k")  # (T, N, 3) → (T·N, 3)
            order = torch.randperm(flat_obs.shape[0], device=device)
            losses, correct, counted = [], 0, 0
            for idx in order.split(flat_obs.shape[0] // cfg.num_minibatches):
                y = flat_labels[idx]  # (B, 3)
                # (B, D) → (B, out_dim) → (B, 4 × 当てるもの) → (B, 当てるもの, 4)
                logits = rearrange(vision_aux(model.encoder(flat_obs[idx])), "b (k c) -> b k c", c=4)
                loss = sum(torch.nn.functional.cross_entropy(logits[:, j], y[:, j], ignore_index=-1)
                           for j in range(vision_heads))
                vision_optimizer.zero_grad()
                (cfg.vision_aux_coef * loss).backward()
                torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), cfg.max_grad_norm)
                vision_optimizer.step()
                losses.append(loss.item())
                valid = y[:, 0] >= 0  # 正解率は目標の向きだけで数える
                correct += int((logits[:, 0].argmax(1)[valid] == y[valid, 0]).sum())
                counted += int(valid.sum())
            stats["vision_aux_loss"] = round(float(np.mean(losses)), 4)
            stats["vision_aux_acc"] = round(correct / max(1, counted), 4)
        update_seconds = time.time() - t_update

        stage_change = curriculum.update(finished, global_step)
        if stage_change:
            log(log_path, stage_change)
        for e in finished:
            recent.append((e.success, e.terminated and not e.success, e.decisions, e.ret))
        rec = np.array(recent, dtype=np.float64) if recent else None
        log(log_path, {"event": "train", "update": update, "global_step": global_step,
                       "train_success_rate": round(float(rec[:, 0].mean()), 4) if rec is not None else None,
                       "train_wrong_rate": round(float(rec[:, 1].mean()), 4) if rec is not None else None,
                       "train_decisions": round(float(rec[:, 2].mean()), 1) if rec is not None else None,
                       "train_return": round(float(rec[:, 3].mean()), 3) if rec is not None else None,
                       "train_episodes": len(finished), "train_grabs_target": int(grabs[0]), "train_grabs_other": int(grabs[1]), "train_grab_fails": int(grabs[2]),
                       # 動いていない判断の割合(linux_v5 から。古い版では None)
                       "train_still_frac": round(sum(e.outcome[7] for e in moved) / max(1, sum(e.decisions for e in moved)), 3)
                       if (moved := [e for e in finished if e.outcome and len(e.outcome) >= 8]) else None,
                       "reach": curriculum.reach, "threshold": round(curriculum.threshold, 3), "sps": int(global_step / (time.time() - start)),
                       "collect_s": round(collect_seconds, 2), "update_s": round(update_seconds, 2), **stats})

        if global_step >= next_eval or update == num_updates:
            next_eval += cfg.eval_interval
            result = evaluate_with_retry(model, convert, cfg, device)
            if best is None or score(result) > best:
                best = score(result)
                torch.save(model.state_dict(), run_dir / "best.pt")
            torch.save(model.state_dict(), run_dir / "last.pt")
            log(log_path, {"event": "eval", "update": update, "global_step": global_step, **result,
                           "best_val_success_rate": best[0]})
            if (run_dir / "STOP").exists():
                log(log_path, {"event": "early_stop", "global_step": global_step})
                break
    env.close()

    # best の重みで最後の評価
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    final = evaluate_with_retry(model, convert, cfg, device)
    export_recurrent_image_vector_discrete(model.cpu(), str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best", **final, "minutes": round((time.time() - start) / 60, 1)})


if __name__ == "__main__":
    main()
