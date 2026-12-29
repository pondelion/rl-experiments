"""exp00008: 各条件の best の方策と手で書いた相手を総当たりで戦わせ、Elo を求める(光線の観測の条件だけ)。

組ごとに、学習・val・test に使わない配置(3,000,000 から layouts 個)× 青・橙の両方で 1 回ずつ戦う(行動は最も確率が高いもの)。
Elo は全試合の結果(勝ち 1・引き分け 0.5・負け 0)に Bradley–Terry の式 P(A が勝つ) = 1 / (1 + 10^((R_B − R_A) / 400)) を
最尤で当てはめて求め、追う + 守る(chaser_keeper)を 1000 にそろえる。全勝・全敗でも値が決まるよう、弱い正則化を入れる。

使い方:
    .venv/bin/python -u unity/exp00008_team_ball/cross_play.py --runs self_latest_progress_s1,self_past_progress_s1,pbt_s1,league_s1
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
sys.path.insert(0, str(EXP_DIR))
from team_ball_env import BRANCHES, Controller, Match, TeamBallVecEnv  # noqa: E402
from train_population import make_model as make_population_model  # noqa: E402
from train_selfplay import make_model  # noqa: E402

CROSS_START = 3_000_000
P, R = Controller.POLICY, Controller.RANDOM
BOTS = {"chaser_keeper": (Controller.CHASER, Controller.KEEPER), "chaser_chaser": (Controller.CHASER, Controller.CHASER),
        "chaser_support": (Controller.CHASER, Controller.SUPPORT), "random": (R, R)}
ANCHOR = "chaser_keeper"


def load_policy(run: str, obs_size: int, device) -> torch.nn.Module:
    """条件の best.pt を読む(自己対戦は state_dict、PBT・リーグは widths と state_dict の辞書)。"""
    run_dir = EXP_DIR / "runs" / run
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    if "widths" in ckpt:
        model = make_population_model(obs_size, tuple(ckpt["widths"]))
        model.load_state_dict(ckpt["state_dict"])
    else:
        cfg = json.loads((run_dir / "config.json").read_text())
        model = make_model(obs_size, cfg["hidden"])
        model.load_state_dict(ckpt)
    return model.to(device).eval()


@torch.enable_grad()
def fit_elo(names: list[str], games: list[tuple[int, int, float]], l2: float = 1e-3, iters: int = 5000) -> dict:
    """(A, B, A の得点) の一覧から Elo を最尤で求める(勾配法)。"""
    a, b, s = (torch.tensor(x) for x in zip(*games))
    r = torch.zeros(len(names), requires_grad=True)
    opt = torch.optim.Adam([r], lr=0.05)
    for _ in range(iters):
        opt.zero_grad()
        p = torch.sigmoid(r[a] - r[b])  # 自然対数の尺度(Elo には 400 / ln 10 を掛ける)
        loss = -(s * torch.log(p + 1e-9) + (1 - s) * torch.log(1 - p + 1e-9)).mean() + l2 * (r ** 2).mean()
        loss.backward()
        opt.step()
    elo = r.detach().numpy() * 400 / np.log(10)
    elo += 1000 - elo[names.index(ANCHOR)]
    return {n: round(float(e), 1) for n, e in zip(names, elo)}


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True, help="カンマ区切りの run の名前")
    parser.add_argument("--layouts", type=int, default=50)
    parser.add_argument("--num-procs", type=int, default=4)
    parser.add_argument("--arenas", type=int, default=32)
    parser.add_argument("--worker-offset", type=int, default=5000)
    parser.add_argument("--out", default=str(EXP_DIR / "results" / "cross_play.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = args.runs.split(",")
    names = runs + list(BOTS)

    todo = []
    for i, j in itertools.combinations(range(len(names)), 2):
        for k in range(args.layouts):
            for blue, orange in ((i, j), (j, i)):
                ctrl, players = [], []
                for side in (blue, orange):
                    n = names[side]
                    ctrl += list(BOTS[n]) if n in BOTS else [P, P]
                    players.append(None if n in BOTS else n)
                todo.append(Match(CROSS_START + k, tuple(ctrl), tuple(players), (blue, orange)))
    queue = deque(todo)
    env = TeamBallVecEnv(args.num_procs, args.arenas, args.worker_offset, 1,
                         lambda arena: queue.popleft() if queue else Match(0, (R, R, R, R)))
    models = {r: load_policy(r, env.obs_size, device) for r in runs}
    print(f"{len(names)} 者 × 総当たり: {len(todo)} 試合", flush=True)
    games, remaining, start = [], len(todo), time.time()
    try:
        while remaining > 0:
            players = env.players()
            obs = torch.as_tensor(env.obs, device=device)
            action = torch.zeros((env.num_envs, len(BRANCHES)), dtype=torch.long, device=device)
            for key in set(p for p in players if p is not None):
                idx = torch.as_tensor([s for s, p in enumerate(players) if p == key], device=device)
                action[idx] = models[key].greedy_action(obs[idx])
            _, finished = env.step(action.cpu().numpy())
            for r in finished:
                if r.match.tag is None:
                    continue
                blue, orange = r.match.tag
                games.append((blue, orange, (r.blue + 1) / 2))  # 青から見た得点
                remaining -= 1
                if remaining % 500 == 0:
                    print(f"残り {remaining} 試合({time.time() - start:.0f} 秒)", flush=True)
    finally:
        env.close()

    elo = fit_elo(names, games)
    # 組ごとの得点(行の者から見た、勝ち 1・引き分け 0.5・負け 0 の平均)
    score = np.full((len(names), len(names)), np.nan)
    for i, j in itertools.permutations(range(len(names)), 2):
        s = [g[2] for g in games if g[:2] == (i, j)] + [1 - g[2] for g in games if g[:2] == (j, i)]
        score[i, j] = np.mean(s)
    out = {"names": names, "elo": elo, "layouts": args.layouts, "matches": len(games),
           "score": {names[i]: {names[j]: round(float(score[i, j]), 4) for j in range(len(names)) if i != j}
                     for i in range(len(names))},
           "minutes": round((time.time() - start) / 60, 1)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out["elo"], ensure_ascii=False))


if __name__ == "__main__":
    main()
