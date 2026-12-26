"""RND・E3B の内発的報酬が「エピソードの中で初めて入った部屋」で大きくなるかを、学習から切り離して確かめる。

手順:
1. 部屋をよく回る方策(--run の best.pt)で迷路を回し、観測・次の観測・行動と、
   その行動で初めての部屋に入ったか(Unity の room_bonus の報酬が出たか)を集める
2. 前半のエピソードで RND の predictor と E3B の埋め込み・逆モデルを学習する(学習の設定は train_ppo.py と同じ)
3. 後半のエピソードで、各行動の後の内発的報酬を求め、初めての部屋に入った行動とそれ以外とで比べる
   (AUC: 初めての部屋に入った行動の報酬が、それ以外の行動の報酬より大きい確率。0.5 なら区別できていない)

使い方:
    .venv/bin/python unity/exp00004_maze_key_door/analyze_bonus.py --run DIAG_room_size4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
sys.path.insert(0, str(EXP_DIR))
from lib_common.algorithms.exploration import E3B, RND  # noqa: E402
from lib_common.envs.unity_gym import make_vec_env  # noqa: E402
from train_ppo import DEFAULT_BUILD, UNITY_ARGS, make_model  # noqa: E402

torch.distributions.Distribution.set_default_validate_args(False)


def collect(model, envs, num_envs: int, decisions: int, device, policy_obs_dim: int):
    """方策の確率どおりの行動で回し、(観測, 次の観測, 行動, 初めての部屋か, エピソードの番号) を集める。

    方策には観測の先頭 policy_obs_dim 個だけを渡す(位置の観測を足す前に学習した方策も使えるように)。
    """
    obs, _ = envs.reset()
    state = model.initial_state(num_envs, device)
    done = torch.ones(num_envs, device=device)
    episode = np.arange(num_envs)  # 環境ごとの今のエピソードの番号
    next_id = num_envs
    rows = {"obs": [], "next": [], "act": [], "new_room": [], "episode": [], "start": []}
    with torch.no_grad():
        for _ in range(decisions):
            action, _, _, _, state = model.get_action_and_value(
                torch.as_tensor(obs[:, :policy_obs_dim], device=device), state, done)
            a = action.cpu().numpy()
            new_obs, reward, terminated, truncated, info = envs.step(a)
            ended = terminated | truncated
            after = new_obs.copy()
            for i in np.flatnonzero(ended):
                after[i] = info["final_obs"][i]
            # 初めての部屋に入った報酬は 0.1(出口の +1 と同時なら 1.1)
            new_room = np.isclose(reward % 1.0, 0.1, atol=1e-3)
            rows["obs"].append(obs); rows["next"].append(after); rows["act"].append(a)
            rows["new_room"].append(new_room); rows["episode"].append(episode.copy())
            rows["start"].append(done.cpu().numpy() > 0.5)
            for i in np.flatnonzero(ended):
                episode[i] = next_id
                next_id += 1
            obs = new_obs
            done = torch.as_tensor(ended, dtype=torch.float32, device=device)
    # (T, N, ...) → 環境ごとに時間の順に並べる
    return {k: np.stack(v, axis=1) for k, v in rows.items()}  # (N, T, ...)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """pos の値が neg の値より大きい確率(順位から求める)。"""
    values = np.concatenate([pos, neg])
    ranks = values.argsort().argsort() + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="DIAG_room_size4")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--decisions", type=int, default=4000, help="各環境で行動を決める回数(前半を学習、後半を評価)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--policy-obs-dim", type=int, default=84, help="方策が受け取る観測の数(位置を足す前の方策は 84)")
    parser.add_argument("--e3b-emb-dim", type=int, default=256, help="E3B の埋め込みの次元数(公式は 1024)")
    args = parser.parse_args()
    device = torch.device("cuda")
    cfg = json.loads((EXP_DIR / "runs" / args.run / "config.json").read_text())
    envs = make_vec_env(str(DEFAULT_BUILD), args.num_envs, seed=60_000, base_worker_id=600, extra_args=UNITY_ARGS,
                        env_params={"maze_size": cfg["maze_size"], "max_steps": cfg["max_steps"], "room_bonus": 0.1,
                                    "layout_offset": 2_000_000, "layout_count": 1000})
    model = make_model(cfg, args.policy_obs_dim, [3, 3]).to(device)
    model.load_state_dict(torch.load(EXP_DIR / "runs" / args.run / "best.pt"))
    model.eval()
    data = collect(model, envs, args.num_envs, args.decisions, device, args.policy_obs_dim)
    envs.close()
    print(f"集めた行動 {data['obs'].shape[0] * data['obs'].shape[1]}、初めての部屋に入った行動の割合 "
          f"{data['new_room'].mean():.4f}")
    # 同じ行動の記録で、内発的報酬の網に位置を渡す場合(全部の観測)と渡さない場合(先頭 84 個)を比べる
    for label, dim in (("位置なし", 84), ("位置あり", data["obs"].shape[-1])):
        print(f"---- {label}(観測 {dim} 個) ----")
        measure({k: (v[..., :dim] if k in ("obs", "next") else v) for k, v in data.items()}, args, device)


def measure(data: dict, args, device) -> None:
    """前半で RND・E3B を学習し、後半で初めての部屋に入った行動とそれ以外の内発的報酬を比べて表示する。"""
    obs_dim = data["obs"].shape[-1]
    half = args.decisions // 2
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)  # noqa: E731
    train = {k: v[:, :half].reshape((-1,) + v.shape[2:]) for k, v in data.items()}

    # ---- 前半で学習(train_ppo.py と同じ学習率・ミニバッチの大きさ) ----
    torch.manual_seed(0)
    rnd, e3b = RND(obs_dim).to(device), E3B(obs_dim, [3, 3], emb_dim=args.e3b_emb_dim).to(device)
    rnd.obs_rms.update(t(train["next"]))
    opt = torch.optim.Adam([p for m in (rnd, e3b) for p in m.parameters() if p.requires_grad], lr=1e-4)
    n = len(train["obs"])
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, 2048):
            idx = perm[start:start + 2048]
            loss = rnd.loss(t(train["next"])[idx]) + e3b.loss(t(train["obs"])[idx], t(train["next"])[idx],
                                                              torch.as_tensor(train["act"], device=device)[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    print(f"学習の最後の損失 {loss.item():.4f}")

    # ---- 後半で、各行動の後の内発的報酬を求める ----
    N = args.num_envs
    e3b.reset_covariance(N, device)
    rnd_bonus, e3b_bonus = [], []
    with torch.no_grad():
        for step in range(half, args.decisions):
            # E3B: 行動の後の観測の φᵀC⁻¹φ(次の行動の前の観測の報酬 = この行動で見た所の珍しさ)。区切りで C を戻す
            start = t(data["start"][:, step])
            e3b.bonus(t(data["obs"][:, step]), start)  # 行動の前の観測で C を更新
            u = torch.bmm(e3b.cov_inverse, e3b.embed(t(data["next"][:, step])).unsqueeze(-1)).squeeze(-1)
            e3b_bonus.append((e3b.embed(t(data["next"][:, step])) * u).sum(-1).cpu().numpy())
            rnd_bonus.append(rnd.squared_error(t(data["next"][:, step])).cpu().numpy())
    new_room = data["new_room"][:, half:].T  # (T, N)
    for name, bonus in (("RND", np.array(rnd_bonus)), ("E3B", np.array(e3b_bonus)),
                        ("E3B x RND", np.array(e3b_bonus) * np.sqrt(2 * np.array(rnd_bonus)))):
        pos, neg = bonus[new_room], bonus[~new_room]
        print(f"{name}: 初めての部屋に入った行動の平均 {pos.mean():.4g}、それ以外の平均 {neg.mean():.4g}、"
              f"比 {pos.mean() / neg.mean():.2f}、AUC {auc(pos, neg):.3f}(行動の数 {len(pos)} / {len(neg)})")


if __name__ == "__main__":
    main()
