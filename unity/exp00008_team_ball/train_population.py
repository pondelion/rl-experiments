"""exp00008: 2 対 2 のボール運びを、集団(population)の PPO で学習する。

元: train_selfplay.py(場面・報酬・PPO の更新・評価の相手と数え方は同じ)。
元との違い:
- 集団: pop_size 体の個体が、それぞれ自分の重み・最適化器・設定(学習率・エントロピーの係数)を持つ。
  1 試合は 2 つのチームを 2 つの方策(同じ個体どうしも可)に割り当て、集団の個体が動かした体の経験は、その個体の学習に使う。
  学習率は線形に下げず一定(個体ごとに設定が違い、途中で入れ替わるため)
- --mode pbt(Jaderberg et al. 2017 の PBT。FTW(2019)の対戦の組み方):
    相手は Elo の近い個体ほど選ばれやすい(重み = 勝つ確率 p × (1 − p)。自分自身も含む)。
    exploit_interval ごとに Elo で順位を付け、下位 exploit_frac の個体を上位 exploit_frac の個体のどれかの写し
    (重み・最適化器・設定・Elo)で置き換え、設定をそれぞれ 0.8 倍か 1.2 倍に変える
- --mode league(世代を区切る集団。要点のみ):
    個体ごとに構造(MLP の 2 層の幅)と設定をランダムに選ぶ。試合の半分は自分どうし、半分は自分以外の今の個体と
    過去の世代の個体(重みを固定した写し)から一様に選んだ相手。generation_steps ごとに、今の個体と前の世代の
    上位(殿堂)で総当たりをし、得点の上位 n_continue 体を殿堂にして次の世代に残し、残りは新しいランダムな個体に替える。
    世代の終わりには全個体の写しを過去の世代の相手に加える
- 長さ: total_steps は全個体の学習の経験の合計
- 評価: eval_interval ごとに全個体を val で評価し、集団の得点は val の得点が最も高い個体のもの。その個体だけ test も測る。
  best は全評価を通じて val の得点が最も高い個体の重み

使い方:
    .venv/bin/python -u unity/exp00008_team_ball/train_population.py --run-name pbt_s1 --mode pbt --seed 1
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from train_selfplay import (BRANCHES, EXP_DIR, P, R, TRAIN_SEEDS, Match, MultiDiscreteActorCritic, MlpEncoder,
                            PPOHyperParams, TeamBallVecEnv, act, compute_gae, evaluate_with_retry,
                            export_discrete_multi_input, log, ppo_update)

ROUND_ROBIN_START = 3_000_000  # 総当たりの配置の番号(学習・val・test と重ならない)


@dataclass
class Config:
    run_name: str = "debug"
    mode: str = "pbt"  # pbt / league
    seed: int = 1
    total_steps: int = 400_000_000  # 全個体の学習の経験の合計
    pop_size: int = 8
    num_procs: int = 8
    arenas: int = 32
    num_steps: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    minibatch_size: int = 8192   # 自己対戦の条件(131072 個 ÷ 16)と同じ大きさ
    update_epochs: int = 4
    vf_coef: float = 0.5
    clip_coef: float = 0.2
    max_grad_norm: float = 0.5
    hidden: int = 256                    # pbt の幅(自己対戦の条件と同じ)
    widths: str = "128,256,512"          # league: 各層の幅の候補
    learning_rate: float = 2.5e-4        # 設定のランダムな範囲の中心(自己対戦の条件の値)
    ent_coef: float = 0.01
    init_spread: float = 0.5             # 初めの設定 = 中心 × 10^一様(−spread, spread)
    progress_reward: float = 0.5
    elo_k: float = 16.0
    exploit_interval: int = 20_000_000   # pbt
    exploit_frac: float = 0.25           # pbt
    generation_steps: int = 40_000_000   # league
    n_continue: int = 2                  # league
    self_ratio: float = 0.5              # league: 自分どうしの試合の割合
    round_robin_layouts: int = 10        # league: 総当たりの 1 組の配置の数(青・橙の両方で × 2 試合)
    eval_interval: int = 40_000_000
    eval_layouts: int = 100
    eval_procs: int = 2
    eval_arenas: int = 50
    worker_offset: int = 4400


@dataclass
class Individual:
    """集団の 1 体。name は試合の割り当てに使う名前(入れ替わっても同じ名前を使い続ける)。"""
    name: str
    model: MultiDiscreteActorCritic
    optimizer: torch.optim.Optimizer
    lr: float
    ent_coef: float
    widths: tuple
    origin: str
    elo: float = 1000.0
    steps: int = 0


def make_model(obs_size: int, widths: tuple) -> MultiDiscreteActorCritic:
    return MultiDiscreteActorCritic(MlpEncoder(obs_size, widths[0], widths[1]), list(BRANCHES))


def main() -> None:
    parser = argparse.ArgumentParser()
    for name, value in asdict(Config()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    cfg = Config(**vars(parser.parse_args()))
    assert cfg.mode in ("pbt", "league"), cfg.mode
    run_dir = EXP_DIR / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log_path = run_dir / "log.jsonl"
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()
    width_choices = [int(w) for w in cfg.widths.split(",")]

    pop: list[Individual] = []
    frozen: dict[str, MultiDiscreteActorCritic] = {}  # 過去の世代の写し(league)と殿堂
    hall: list[str] = []                               # 殿堂(league。frozen の名前)
    models: dict = {}                                  # 試合の割り当ての名前 → 方策(act に渡す)

    def fresh(name: str, origin: str, obs_size: int) -> Individual:
        """ランダムな設定(league は構造も)の新しい個体。"""
        widths = (tuple(int(w) for w in rng.choice(width_choices, 2)) if cfg.mode == "league" else (cfg.hidden, cfg.hidden))
        model = make_model(obs_size, widths).to(device)
        lr = cfg.learning_rate * 10 ** rng.uniform(-cfg.init_spread, cfg.init_spread)
        ent = cfg.ent_coef * 10 ** rng.uniform(-cfg.init_spread, cfg.init_spread)
        return Individual(name, model, torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5), lr, ent, widths, origin)

    def describe(ind: Individual) -> dict:
        return {"name": ind.name, "origin": ind.origin, "lr": round(ind.lr, 7), "ent_coef": round(ind.ent_coef, 5),
                "widths": list(ind.widths), "elo": round(ind.elo, 1), "steps": ind.steps}

    def pick_opponent(i: int) -> str:
        """i 番の個体の相手の名前を選ぶ。"""
        me = pop[i]
        if cfg.mode == "pbt":
            p = np.array([1 / (1 + 10 ** ((o.elo - me.elo) / 400)) for o in pop])  # me が o に勝つ確率
            w = p * (1 - p)
            return pop[rng.choice(len(pop), p=w / w.sum())].name
        if rng.random() < cfg.self_ratio:
            return me.name
        others = [o.name for o in pop if o is not me] + list(frozen)
        return others[rng.integers(len(others))]

    def next_match(arena: int) -> Match:
        seed = int(rng.integers(0, TRAIN_SEEDS))
        i = int(rng.integers(len(pop)))
        players = (pop[i].name, pick_opponent(i))
        if rng.random() < 0.5:
            players = players[::-1]
        return Match(seed, (P, P, P, P), players)

    # 環境を作る前に個体が要るので、観測の大きさは自己対戦の条件の記録の値を使い、環境の値と照合する
    obs_size = 393
    for k in range(cfg.pop_size):
        pop.append(fresh(f"ind{k}", "init", obs_size))
        models[pop[-1].name] = pop[-1].model
    t0 = time.time()
    env = TeamBallVecEnv(cfg.num_procs, cfg.arenas, cfg.worker_offset, cfg.seed, next_match, progress_reward=cfg.progress_reward)
    assert env.obs_size == obs_size, env.obs_size
    N, T, D, B = env.num_envs, cfg.num_steps, env.obs_size, len(BRANCHES)
    obs_sizes = [int(np.prod(s)) for s in env.env.obs_shapes]
    log(log_path, {"event": "envs_ready", "envs": N, "obs_size": D, "obs_sizes": obs_sizes, "seconds": round(time.time() - t0, 1),
                   "population": [describe(ind) for ind in pop]})

    obs_buf = torch.zeros((T, N, D), device=device)
    act_buf = torch.zeros((T, N, B), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)
    own_buf = torch.full((T, N), -1, dtype=torch.long, device=device)  # その経験で学習する個体の番号(−1 は学習しない)

    next_done = torch.zeros(N, device=device)
    global_step, update = 0, 0
    next_eval, next_exploit, next_generation = cfg.eval_interval, cfg.exploit_interval, cfg.generation_steps
    generation = 1
    best = None
    recent = deque(maxlen=2000)
    start = time.time()

    def update_elo(a: str, b: str, blue: int) -> None:
        ia = next((x for x in pop if x.name == a), None)
        ib = next((x for x in pop if x.name == b), None)
        if ia is None or ib is None or ia is ib:
            return
        expected = 1 / (1 + 10 ** ((ib.elo - ia.elo) / 400))
        delta = cfg.elo_k * ((blue + 1) / 2 - expected)
        ia.elo += delta
        ib.elo -= delta

    while global_step < cfg.total_steps:
        update += 1
        t_collect = time.time()
        index = {ind.name: k for k, ind in enumerate(pop)}
        for t in range(T):
            players = env.players()
            obs = torch.as_tensor(env.obs, device=device)
            owner = torch.as_tensor([index.get(p, -1) for p in players], device=device)
            for k, ind in enumerate(pop):
                if (owner == k).any():
                    ind.model.encoder.obs_rms.update(obs[owner == k])
            obs_buf[t], done_buf[t], own_buf[t] = obs, next_done, owner
            with torch.no_grad():
                action, logp, value = act(models, players, obs)
            act_buf[t], logp_buf[t], val_buf[t] = action, logp, value
            result, finished = env.step(action.cpu().numpy())
            reward = result.reward.copy()
            # 打ち切り(時間切れ)は、終わった時点の観測の、その体を動かした個体の価値で後を補う
            trunc = np.flatnonzero(result.truncated & (owner >= 0).cpu().numpy())
            for k in set(int(owner[s]) for s in trunc):
                slots = trunc[(owner[trunc].cpu().numpy() == k)]
                with torch.no_grad():
                    final_v = pop[k].model.get_value(torch.as_tensor(result.final_obs[slots], device=device))
                reward[slots] += cfg.gamma * final_v.cpu().numpy()
            rew_buf[t] = torch.as_tensor(reward, device=device)
            next_done = torch.as_tensor(result.terminated | result.truncated, dtype=torch.float32, device=device)
            for r in finished:
                update_elo(r.match.players[0], r.match.players[1], r.blue)
                recent.append((r.blue != 0, r.decisions))
        collect_seconds = time.time() - t_collect

        with torch.no_grad():
            _, _, next_value = act(models, env.players(), torch.as_tensor(env.obs, device=device))
        advantages, returns = compute_gae(rew_buf, val_buf, done_buf, next_value, next_done, cfg.gamma, cfg.gae_lambda)

        t_update = time.time()
        own = own_buf.flatten()
        n_learn = 0
        stats = {}
        for k, ind in enumerate(pop):
            m = own == k
            n = int(m.sum())
            if n == 0:
                continue
            hp = PPOHyperParams(gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, num_minibatches=max(1, round(n / cfg.minibatch_size)),
                                update_epochs=cfg.update_epochs, clip_coef=cfg.clip_coef, ent_coef=ind.ent_coef,
                                vf_coef=cfg.vf_coef, max_grad_norm=cfg.max_grad_norm)
            s = ppo_update(ind.model, ind.optimizer, hp, obs_buf.flatten(0, 1)[m], act_buf.flatten(0, 1)[m], logp_buf.flatten()[m],
                           advantages.flatten()[m], returns.flatten()[m], val_buf.flatten()[m])
            ind.steps += n
            n_learn += n
            stats[ind.name] = {"samples": n, "entropy": round(s["entropy"], 4), "approx_kl": round(s["approx_kl"], 5)}
        global_step += n_learn
        rec = list(recent)
        log(log_path, {"event": "train", "update": update, "global_step": global_step, "generation": generation,
                       "train_goal_rate": round(float(np.mean([r[0] for r in rec])), 4) if rec else None,
                       "train_decisions": round(float(np.mean([r[1] for r in rec])), 1) if rec else None,
                       "elo": {ind.name: round(ind.elo, 1) for ind in pop}, "per_individual": stats,
                       "sps": int(global_step / (time.time() - start)), "collect_s": round(collect_seconds, 2),
                       "update_s": round(time.time() - t_update, 2)})

        # PBT: 下位を上位の写しに替え、設定を少し変える
        if cfg.mode == "pbt" and global_step >= next_exploit:
            next_exploit += cfg.exploit_interval
            ranked = sorted(range(len(pop)), key=lambda k: pop[k].elo, reverse=True)
            n_ex = max(1, int(round(cfg.exploit_frac * len(pop))))
            changes = []
            for k in ranked[-n_ex:]:
                src = pop[ranked[int(rng.integers(n_ex))]]
                dst = pop[k]
                dst.model.load_state_dict(src.model.state_dict())
                dst.optimizer.load_state_dict(copy.deepcopy(src.optimizer.state_dict()))
                dst.lr = src.lr * float(rng.choice([0.8, 1.2]))
                dst.ent_coef = src.ent_coef * float(rng.choice([0.8, 1.2]))
                for g in dst.optimizer.param_groups:
                    g["lr"] = dst.lr
                dst.elo, dst.origin = src.elo, f"copy_of:{src.name}@{global_step}"
                changes.append({"replaced": dst.name, "from": src.name})
            log(log_path, {"event": "exploit", "global_step": global_step, "changes": changes,
                           "population": [describe(ind) for ind in pop]})

        # league: 世代の終わりの総当たりと入れ替え
        if cfg.mode == "league" and global_step >= next_generation:
            next_generation += cfg.generation_steps
            contenders = {ind.name: ind.model for ind in pop} | {h: frozen[h] for h in hall}
            table = round_robin(contenders, cfg, device)
            ranked = sorted(table, key=lambda name: table[name], reverse=True)
            # 全個体の写しを過去の世代の相手に加える
            snaps = {}
            for ind in pop:
                snap = f"g{generation}_{ind.name}"
                frozen[snap] = copy.deepcopy(ind.model).eval()
                models[snap] = frozen[snap]
                snaps[ind.name] = snap
            hall = [snaps.get(name, name) for name in ranked[:cfg.n_continue]]
            # 次の世代: 殿堂の個体を続ける(今の個体ならそのまま、前の殿堂の写しなら写しから作り直す)、残りは新しい個体
            keep_names = [name for name in ranked[:cfg.n_continue] if name in snaps]
            revived = [name for name in ranked[:cfg.n_continue] if name not in snaps]
            new_pop = [ind for ind in pop if ind.name in keep_names]
            free = [ind.name for ind in pop if ind.name not in keep_names]
            for name in revived:
                src = frozen[name]
                widths = (src.encoder.net[0].out_features, src.encoder.out_dim)
                model = copy.deepcopy(src).train()
                lr = cfg.learning_rate
                ind = Individual(free.pop(0), model, torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5), lr, cfg.ent_coef,
                                 widths, f"revived:{name}")
                new_pop.append(ind)
            for name in free:
                new_pop.append(fresh(name, f"fresh@g{generation + 1}", D))
            pop[:] = new_pop
            for ind in pop:
                models[ind.name] = ind.model
            log(log_path, {"event": "generation", "global_step": global_step, "generation": generation,
                           "round_robin": {k: round(v, 4) for k, v in table.items()}, "hall": hall,
                           "population": [describe(ind) for ind in pop], "frozen": len(frozen)})
            generation += 1

        if global_step >= next_eval or global_step >= cfg.total_steps:
            next_eval += cfg.eval_interval
            vals = {}
            for ind in pop:
                ind.model.eval()
                vals[ind.name] = evaluate_with_retry(ind.model, cfg, "val", cfg.worker_offset + cfg.num_procs, device)
                ind.model.train()
            top = max(vals, key=lambda name: vals[name]["score"])
            top_ind = next(ind for ind in pop if ind.name == top)
            top_ind.model.eval()
            test = evaluate_with_retry(top_ind.model, cfg, "test", cfg.worker_offset + cfg.num_procs, device)
            top_ind.model.train()
            if best is None or vals[top]["score"] > best:
                best = vals[top]["score"]
                torch.save({"widths": top_ind.widths, "state_dict": top_ind.model.state_dict(), "individual": describe(top_ind)},
                           run_dir / "best.pt")
            log(log_path, {"event": "eval", "update": update, "global_step": global_step, "top": top,
                           "val": vals[top], "test": test, "val_scores": {k: v["score"] for k, v in vals.items()},
                           "population": [describe(ind) for ind in pop], "best_val_score": best})
            if (run_dir / "STOP").exists():
                log(log_path, {"event": "early_stop", "global_step": global_step})
                break
    env.close()

    # best の重みで最後の評価
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model = make_model(D, tuple(ckpt["widths"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    final = {split: evaluate_with_retry(model, cfg, split, cfg.worker_offset + cfg.num_procs, device) for split in ("val", "test")}
    export_discrete_multi_input(copy.deepcopy(model).cpu(), obs_sizes, str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best", "individual": ckpt["individual"], **final,
                   "minutes": round((time.time() - start) / 60, 1)})


def round_robin(contenders: dict, cfg: Config, device) -> dict:
    """全ての組で、決まった配置 round_robin_layouts 個 × 青・橙の両方で戦い、各方策の平均の得点(勝ち 1・引き分け 0.5)を返す。"""
    names = list(contenders)
    todo = [Match(ROUND_ROBIN_START + k, (P, P, P, P), pair, pair)
            for a in range(len(names)) for b in range(a + 1, len(names))
            for k in range(cfg.round_robin_layouts) for pair in ((names[a], names[b]), (names[b], names[a]))]
    queue = deque(todo)
    filler = Match(0, (R, R, R, R))
    env = TeamBallVecEnv(cfg.eval_procs, cfg.eval_arenas, cfg.worker_offset + cfg.num_procs, cfg.seed,
                         lambda arena: copy.copy(queue.popleft()) if queue else copy.copy(filler))
    scores = defaultdict(list)
    remaining = len(todo)
    modes = {name: m.training for name, m in contenders.items()}  # 終わったら元のモードに戻す(固定の写しは eval のまま)
    for m in contenders.values():
        m.eval()
    try:
        while remaining > 0:
            players = env.players()
            obs = torch.as_tensor(env.obs, device=device)
            action = torch.zeros((env.num_envs, len(BRANCHES)), dtype=torch.long, device=device)
            groups = defaultdict(list)
            for s, p in enumerate(players):
                if p in contenders:
                    groups[p].append(s)
            with torch.no_grad():
                for p, slots in groups.items():
                    idx = torch.as_tensor(slots, device=device)
                    action[idx] = contenders[p].greedy_action(obs[idx])
            _, finished = env.step(action.cpu().numpy())
            for r in finished:
                if r.match.tag is None:
                    continue
                blue, orange = r.match.tag
                scores[blue].append((r.blue + 1) / 2)
                scores[orange].append((1 - r.blue) / 2)
                remaining -= 1
    finally:
        env.close()
        for name, m in contenders.items():
            m.train(modes[name])
    return {name: float(np.mean(v)) for name, v in scores.items()}


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # 例外のとき、閉じていない Unity の通信の待ちでプロセスが残らないよう、記録を出してから確実に終える
        import os
        import traceback
        traceback.print_exc()
        os._exit(1)
