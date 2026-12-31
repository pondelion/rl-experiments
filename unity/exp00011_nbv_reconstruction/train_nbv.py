"""段 1: 正解の深度から作った観測の状態で、次に撮る視点を選ぶ方策を PPO で学ぶ(Unity は使わずキャッシュだけで回す)。

方策: 観測の状態の 3D の格子(表面・空の 2 チャンネル、32³)を 3D の畳み込みで読み、撮った視点・今の視点・残りの枚数と合わせて、
64 個の候補の視点の確率(撮った視点は選べない)と価値を出す。PPO は lib_common の ppo_update(CleanRL と同じ手順)。
評価: val・test の全ての物 × 決まった最初の視点 3 個で、確率の最も高い視点を選び、最後の枚数での覆えた割合の平均を測る。
val の値が最も良いときの重みを best.pt に残す。
    .venv/bin/python -u unity/exp00011_nbv_reconstruction/train_nbv.py --name ppo_cov_b6
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.distributions import Categorical

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib_common.algorithms.ppo import PPOHyperParams, compute_gae, ppo_update  # noqa: E402
from lib_common.run_log import log  # noqa: E402

import nbv_env as E  # noqa: E402

HERE = Path(__file__).parent


def layer_init(layer: nn.Module, std: float = math.sqrt(2)) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


class Policy(nn.Module):
    """観測(NbvEnv.obs の 1 行)→ 候補の視点の確率と価値。"""

    def __init__(self, hidden: int = 512):
        super().__init__()
        g = E.C.GRID
        self.conv = nn.Sequential(
            layer_init(nn.Conv3d(2, 32, 4, 2, 1)), nn.ReLU(),                  # (2, 32³) → (32, 16³)
            layer_init(nn.Conv3d(32, 64, 4, 2, 1)), nn.ReLU(),                 # → (64, 8³)
            layer_init(nn.Conv3d(64, 128, 4, 2, 1)), nn.ReLU(),                # → (128, 4³)
            nn.Flatten(), layer_init(nn.Linear(128 * (g // 8) ** 3, hidden)), nn.ReLU())
        self.mlp = nn.Sequential(layer_init(nn.Linear(hidden + 2 * E.NV + 1, hidden)), nn.ReLU())
        self.pi = layer_init(nn.Linear(hidden, E.NV), 0.01)
        self.v = layer_init(nn.Linear(hidden, 1), 1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g, G3, NV = E.C.GRID, E.G3, E.NV
        vox = rearrange(obs[:, :2 * G3].float(), "b (c x y z) -> b c x y z", c=2, x=g, y=g)   # (B, 2·G³) → (B, 2, G, G, G)
        visited = obs[:, 2 * G3:2 * G3 + NV].float()                                            # (B, NV)
        extra = torch.cat([visited, obs[:, 2 * G3 + NV:].float() / torch.tensor([1.0] * NV + [255.0], device=obs.device)], 1)
        h = self.mlp(torch.cat([self.conv(vox), extra], 1))
        logits = self.pi(h).masked_fill(visited.bool(), -1e9)                                   # 撮った視点は選べない
        return logits, self.v(h).squeeze(1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        logits, value = self(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    @torch.no_grad()
    def greedy(self, env: E.NbvEnv, gen=None) -> torch.Tensor:
        return self(env.obs())[0].argmax(1)


class RayPolicy(Policy):
    """視点ごとに点を付ける方策。観測の状態の 3D の特徴の格子から、各候補の視点の光線(rays × rays 本、各 samples 点)に沿って
    特徴を取り出し(grid_sample)、全ての視点で共有の MLP で読んで、撮った・今の視点の印・今の視点からの距離と合わせて点を付ける。
    光線の位置はカメラの幾何(候補の視点の位置・向き・画角)だけで決まる。価値は特徴の格子の全体から出す。"""

    def __init__(self, cam_to_world: np.ndarray, ch: int = 16, rays: int = 6, samples: int = 10, hidden: int = 256):
        nn.Module.__init__(self)
        self.conv = nn.Sequential(
            layer_init(nn.Conv3d(2, 32, 4, 2, 1)), nn.ReLU(),                  # (2, 32³) → (32, 16³)
            layer_init(nn.Conv3d(32, ch, 3, padding=1)), nn.ReLU())           # → (ch, 16³)
        origin, dirs = E.C.pixel_rays(torch.from_numpy(cam_to_world).float(), rays)
        t = torch.linspace(E.C.DIST - 0.9, E.C.DIST + 0.9, samples)
        pts = origin[:, None, None, None] + t[:, None] * dirs[:, :, :, None]                   # (V, rays, rays, S, 3) ワールド座標
        g = (pts - E.C.LO) / E.C.SPAN * 2 - 1                                                    # 格子の範囲を [-1, 1] に
        # grid_sample の 3D の座標の順は (W, H, D) = 格子の (z, y, x)
        self.register_buffer("grid", rearrange(g.flip(-1), "v h w s c -> 1 v (h w s) c")[:, :, :, None])   # (1, V, P, 1, 3)
        n_pts = rays * rays * samples
        self.view_mlp = nn.Sequential(layer_init(nn.Linear(ch * n_pts + 4, hidden)), nn.ReLU(),
                                      layer_init(nn.Linear(hidden, hidden)), nn.ReLU(), layer_init(nn.Linear(hidden, 1), 0.01))
        self.value = nn.Sequential(layer_init(nn.Linear(ch * 16 ** 3 + 2 * E.NV + 1, hidden)), nn.ReLU(),
                                   layer_init(nn.Linear(hidden, 1), 1.0))
        dirs_v = torch.from_numpy(E.C.view_dirs(E.C.candidate_views())).float()
        self.register_buffer("move", E.C.DIST * torch.arccos((dirs_v @ dirs_v.T).clamp(-1, 1)))  # (V, V) [m]

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g, G3, NV = E.C.GRID, E.G3, E.NV
        B = obs.shape[0]
        vox = rearrange(obs[:, :2 * G3].float(), "b (c x y z) -> b c x y z", c=2, x=g, y=g)     # (B, 2, 32, 32, 32)
        visited = obs[:, 2 * G3:2 * G3 + NV].float()                                              # (B, NV)
        cur = obs[:, 2 * G3 + NV:2 * G3 + 2 * NV].float()                                         # (B, NV)
        left = obs[:, -1:].float() / 255                                                          # (B, 1)
        feat = self.conv(vox)                                                                     # (B, ch, 16, 16, 16)
        # (B, ch, D, H, W) と (B, V, P, 1, 3) → (B, ch, V, P, 1)
        samp = F.grid_sample(feat, self.grid.expand(B, -1, -1, -1, -1), align_corners=False)
        samp = rearrange(samp, "b c v p 1 -> b v (c p)")                                        # (B, V, ch·P)
        dist = (cur @ self.move)[..., None] / E.C.DIST                                            # (B, V, 1) 今の視点からの距離
        extra = torch.cat([visited[..., None], cur[..., None], dist, left[:, None].expand(B, NV, 1)], -1)   # (B, V, 4)
        logits = self.view_mlp(torch.cat([samp, extra], -1)).squeeze(-1).masked_fill(visited.bool(), -1e9)  # (B, V)
        value = self.value(torch.cat([feat.flatten(1), visited, cur, left], 1)).squeeze(1)
        return logits, value


def build_policy(arch: str, cam_to_world: np.ndarray) -> Policy:
    return RayPolicy(cam_to_world) if arch == "ray" else Policy()


def evaluate(model: Policy, data: E.ViewData, budget: int, move_cost: float) -> dict:
    model.eval()
    r = E.rollout_eval(data, model.greedy, budget=budget, move_cost=move_cost)
    model.train()
    return {"coverage": [round(c, 4) for c in r["coverage"]], "coverage_final": round(r["coverage_final"], 4), "move_m": round(r["move_m"], 3)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--budget", type=int, default=6, help="1 エピソードで撮る枚数(最初のランダムな 1 枚を含む)")
    p.add_argument("--move-cost", type=float, default=0.0, help="移動距離 1 m あたりの罰")
    p.add_argument("--envs", type=int, default=512)
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--patience", type=int, default=1000, help="val が良くならない更新の回数がこれを超えたら止める")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fine", type=int, default=0, choices=[0, 128, 256], help="覆えた割合・報酬を数える細かい格子(0 なら観測と同じ 32³)")
    p.add_argument("--arch", choices=["cnn", "ray"], default="cnn", help="cnn: 格子全体から 64 視点の確率を出す。ray: 視点ごとに光線に沿った特徴で点を付ける")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.empty_cache()
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    hist = out / "history.jsonl"
    log(hist, {"event": "start", "args": vars(args)})

    train, val, test = (E.ViewData(s, fine=args.fine) for s in ("train", "val", "test"))
    env = E.NbvEnv(train, args.envs, budget=args.budget, move_cost=args.move_cost, seed=args.seed)
    model = build_policy(args.arch, train.cam_to_world).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    hp = PPOHyperParams(gamma=0.99, gae_lambda=0.95, num_minibatches=8, update_epochs=4, ent_coef=args.ent_coef)
    T = args.budget - 1
    best, best_it, t0 = -1.0, 0, time.time()
    for it in range(1, args.iters + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * (1 - (it - 1) / args.iters)  # CleanRL と同じ線形の減衰
        obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
        o = env.reset()
        cov0 = env.coverage().mean().item()
        with torch.no_grad():
            for t in range(T):
                a, logp, _, v = model.get_action_and_value(o)
                obs_buf.append(o); act_buf.append(a); logp_buf.append(logp); val_buf.append(v)
                done_buf.append(torch.full_like(v, float(t == 0)))
                o, r, _, done = env.step(a)
                rew_buf.append(r)
        cov = env.coverage().mean().item()
        rewards, values, dones = torch.stack(rew_buf), torch.stack(val_buf), torch.stack(done_buf)
        adv, ret = compute_gae(rewards, values, dones, torch.zeros_like(values[0]), torch.ones_like(values[0]),
                               hp.gamma, hp.gae_lambda)
        stats = ppo_update(model, opt, hp, torch.cat(obs_buf), torch.cat(act_buf), torch.cat(logp_buf),
                           adv.flatten(), ret.flatten(), values.flatten())
        if any(isinstance(v, float) and not math.isfinite(v) for v in stats.values()):
            log(hist, {"event": "abort", "reason": "損失が NaN・inf になった", "iter": it, **stats})
            raise SystemExit(1)
        if it % 10 == 0:
            log(hist, {"iter": it, "transitions": it * T * args.envs, "train_coverage_final": round(cov, 4), "train_coverage_first": round(cov0, 4),
                       "return": round(rewards.sum(0).mean().item(), 4), **stats, "sec": round(time.time() - t0),
                       "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
        if it % args.eval_every == 0 or it == args.iters:
            rv, rt = evaluate(model, val, args.budget, args.move_cost), evaluate(model, test, args.budget, args.move_cost)
            if rv["coverage_final"] > best:
                best, best_it = rv["coverage_final"], it
                torch.save({"model": model.state_dict(), "iter": it, "args": vars(args)}, out / "best.pt")
            log(hist, {"event": "eval", "iter": it, "val": rv, "test": rt, "best_val": best, "best_iter": best_it})
            if it - best_it >= args.patience:
                log(hist, {"event": "early_stop", "iter": it, "best_iter": best_it})
                break
    torch.save({"model": model.state_dict(), "iter": it, "args": vars(args)}, out / "last.pt")
    ck = torch.load(out / "best.pt")
    model.load_state_dict(ck["model"])
    res = {"name": args.name, "args": vars(args), "best_iter": ck["iter"],
           "val": evaluate(model, val, args.budget, args.move_cost), "test": evaluate(model, test, args.budget, args.move_cost)}
    (HERE / "results" / f"{args.name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    log(hist, {"event": "done", **{k: res[k] for k in ("best_iter", "val", "test")}})
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
