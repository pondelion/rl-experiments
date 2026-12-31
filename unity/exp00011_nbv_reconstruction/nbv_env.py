"""NBV(次に撮る視点の選択)の環境。キャッシュ(make_cache.py)の視点ごとのボクセルの印だけで、GPU の上で多数の環境を同時に回す。

1 エピソード = 1 つの物。最初の 1 枚はランダムな候補の視点で撮ってあり、方策は撮っていない候補の視点から 1 つずつ選ぶ
(全部で budget 枚。同じ視点は選べない)。
観測の状態(ボクセルごと): 表面 = どれかの視点で物の表面の点が入った、空 = どれかの視点の光線が物に当たる前に通った(表面を除く)、
未知 = どちらでもない。
覆えた割合(coverage) = 表面と分かったボクセルの数 / 全ての候補の視点から見える表面のボクセルの数。
fine に 128 か 256 を渡すと、覆えた割合(と報酬)だけをその細かい格子(make_fine_cache.py)で数える(観測は 32³ のまま)。
報酬 = 覆えた割合の増え分 × reward_scale − move_cost × 移動距離 [m](前の視点から球面に沿って動いた距離)。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

import common as C

DATA = Path(__file__).parent.parent / "data" / "exp00011"
NV, G3 = C.N_VIEWS, C.GRID ** 3
_SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)  # np.packbits の並び(上の桁から)


def unpack(bits: torch.Tensor) -> torch.Tensor:
    """(..., N / 8) uint8 → (..., N) bool。"""
    return ((bits[..., None] >> _SHIFTS.to(bits.device)) & 1).flatten(-2).bool()


class ViewData:
    """1 つの分け方(train / val / test)の、物ごと・視点ごとのボクセルの印(GPU の上に詰めたまま置く)。"""

    def __init__(self, split: str, device: str = "cuda", limit: int | None = None,
                 surf: torch.Tensor | None = None, free: torch.Tensor | None = None, fine: int = 0):
        """surf・free を渡すと、キャッシュの代わりにそれを使う(推定の深度から作った印。(物, 視点, G3 / 8) uint8)。
        fine > 0 なら、その細かい格子の視点ごとの表面の印 (物, 視点, K_max / 8) と表面のボクセルの数 (物,) も載せる。"""
        d = DATA / split
        self.fine = fine
        if fine:
            self.fine_bits = torch.from_numpy(np.load(d / f"fine{fine}_bits.npy")[:limit]).to(device)
            self.fine_total = torch.from_numpy(np.load(d / f"fine{fine}_count.npy")[:limit]).float().to(device)
        self.surf = surf if surf is not None else torch.from_numpy(np.load(d / "surf.npy", mmap_mode="r")[:limit].copy()).to(device)
        self.free = free if free is not None else torch.from_numpy(np.load(d / "free.npy", mmap_mode="r")[:limit].copy()).to(device)
        self.cam_to_world = np.load(d / "cam_to_world.npy")
        self.n = self.surf.shape[0]
        # 全ての候補の視点から見える表面のボクセルの数(覆えた割合の分母)
        self.total = torch.stack([unpack(self.surf[i]).any(0).sum() for i in range(self.n)]).float()
        dirs = torch.from_numpy(C.view_dirs(C.candidate_views())).float().to(device)
        self.move = C.DIST * torch.arccos((dirs @ dirs.T).clamp(-1, 1))  # (NV, NV) 視点の間の球面の上の距離 [m]


class NbvEnv:
    """B 個の環境を同時に回す。obs は 1 行 = 1 環境の uint8 のベクトル(model.split_obs で分ける):
    [表面の印 G3 | 空の印 G3 | 撮った視点 NV | 今の視点 NV | 残りの枚数の割合 × 255]。
    """

    obs_dim = 2 * G3 + 2 * NV + 1

    def __init__(self, data: ViewData, n_envs: int, budget: int = 8, reward_scale: float = 10.0, move_cost: float = 0.0,
                 seed: int = 0):
        self.d, self.B, self.budget, self.reward_scale, self.move_cost = data, n_envs, budget, reward_scale, move_cost
        dev = data.surf.device
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.surf = torch.zeros(n_envs, G3, dtype=torch.bool, device=dev)
        self.free = torch.zeros_like(self.surf)
        if data.fine:
            self.fine_surf = torch.zeros(n_envs, data.fine_bits.shape[-1] * 8, dtype=torch.bool, device=dev)
        self.visited = torch.zeros(n_envs, NV, dtype=torch.bool, device=dev)
        self.obj = torch.zeros(n_envs, dtype=torch.long, device=dev)
        self.cur = torch.zeros(n_envs, dtype=torch.long, device=dev)
        self.t = 0
        self.ar = torch.arange(n_envs, device=dev)

    def reset(self, obj: torch.Tensor | None = None, first: torch.Tensor | None = None) -> torch.Tensor:
        """物と最初の視点を決めて(None ならランダム)最初の 1 枚を撮る。"""
        dev = self.surf.device
        self.obj = obj if obj is not None else torch.randint(self.d.n, (self.B,), device=dev, generator=self.gen)
        first = first if first is not None else torch.randint(NV, (self.B,), device=dev, generator=self.gen)
        self.surf.zero_(); self.free.zero_(); self.visited.zero_()
        if self.d.fine:
            self.fine_surf.zero_()
        self.cur = first
        self._take(first)
        self.t = 1
        return self.obs()

    def _take(self, view: torch.Tensor) -> None:
        self.surf |= unpack(self.d.surf[self.obj, view])
        self.free |= unpack(self.d.free[self.obj, view])
        if self.d.fine:
            self.fine_surf |= unpack(self.d.fine_bits[self.obj, view])
        self.visited[self.ar, view] = True

    def coverage(self) -> torch.Tensor:
        if self.d.fine:
            return self.fine_surf.sum(1) / self.d.fine_total[self.obj]
        return self.surf.sum(1) / self.d.total[self.obj]

    def obs(self) -> torch.Tensor:
        cur = torch.zeros_like(self.visited)
        cur[self.ar, self.cur] = True
        left = torch.full((self.B, 1), round(255 * (self.budget - self.t) / (self.budget - 1)), dtype=torch.uint8, device=self.surf.device)
        bits = torch.cat([self.surf, self.free & ~self.surf, self.visited, cur], 1).to(torch.uint8)
        return torch.cat([bits, left], 1)

    def step(self, view: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """視点を撮る。Returns: 次の観測、報酬、移動距離 [m]、エピソードが終わったか(全ての環境で同時に終わる)。"""
        assert not self.visited[self.ar, view].any(), "撮った視点をもう一度選んだ"
        before = self.coverage()
        move = self.d.move[self.cur, view]
        self._take(view)
        self.cur = view
        self.t += 1
        gain = self.coverage() - before
        return self.obs(), self.reward_scale * gain - self.move_cost * move, move, self.t >= self.budget


# ---- 方策を使わない視点の選び方(比べる基準) -----------------------------------------------------------------
def pick_random(env: NbvEnv, gen: torch.Generator) -> torch.Tensor:
    """撮っていない視点からランダムに選ぶ。"""
    score = torch.rand(env.B, NV, device=env.surf.device, generator=gen)
    return score.masked_fill(env.visited, -1).argmax(1)


def pick_farthest(env: NbvEnv, gen: torch.Generator) -> torch.Tensor:
    """撮った視点から最も離れた(球面の上の距離の最小が最大の)視点を選ぶ。形を見ずに視点を散らす方法。"""
    dmin = torch.where(env.visited[:, :, None], env.d.move[None], torch.full_like(env.d.move[None], math.inf)).amin(1)
    return dmin.masked_fill(env.visited, -1).argmax(1)


class UnknownGain:
    """未知のボクセルを数える貪欲法(古典的な NBV の情報利得の近似)。各候補の視点の光線に沿って、表面と分かったボクセルに当たるまでに
    通る未知のボクセルの数を数え、最も多い視点を選ぶ。観測の状態だけを使う(物の正解は使わない)。"""

    def __init__(self, data: ViewData, ray_size: int = 32, chunk: int = 8):
        table = C.RayTable(torch.from_numpy(data.cam_to_world).to(data.surf.device), ray_size=ray_size)
        self.idx, self.inside, self.chunk = table.idx, table.inside, chunk

    def __call__(self, env: NbvEnv, gen: torch.Generator) -> torch.Tensor:
        out = []
        for s in range(0, env.B, self.chunk):
            surf, free = env.surf[s:s + self.chunk], env.free[s:s + self.chunk]
            unknown = ~surf & ~free
            hit = surf[:, self.idx] & self.inside                     # (b, V, R, S)
            before_hit = torch.cumsum(hit.int(), -1) == 0              # 最初の表面より手前
            gain = (unknown[:, self.idx] & self.inside & before_hit).sum((-1, -2)).float()
            out.append(gain.masked_fill(env.visited[s:s + self.chunk], -1).argmax(1))
        return torch.cat(out)


def pick_oracle(env: NbvEnv, gen: torch.Generator) -> torch.Tensor:
    """64 個の候補の視点を全て撮ったと仮定し、各視点で見える表面のボクセルの正解を使って、覆えた割合が最も増える視点を選ぶ
    (撮らない視点の分まで先に知っているので実際には使えない。比べるための参考)。細かい格子があればそちらで数える。"""
    if env.d.fine:
        new = unpack(env.d.fine_bits[env.obj]) & ~env.fine_surf[:, None]   # (B, V, K_max)
        return new.sum(-1).float().masked_fill(env.visited, -1).argmax(1)
    new = unpack(env.d.surf[env.obj]) & ~env.surf[:, None]          # (B, V, G3)
    return new.sum(-1).float().masked_fill(env.visited, -1).argmax(1)


@torch.no_grad()
def rollout_eval(data: ViewData, picker, budget: int, starts: int = 3, seed: int = 0, move_cost: float = 0.0,
                 batch: int = 100) -> dict:
    """全ての物 × 決まった最初の視点 starts 個で 1 エピソードずつ回し、枚数ごとの覆えた割合の平均、移動距離の平均、選んだ視点を返す。"""
    g = torch.Generator().manual_seed(seed)
    firsts = torch.randint(NV, (data.n, starts), generator=g)
    obj_all = torch.arange(data.n).repeat_interleave(starts)
    first_all = firsts.flatten()
    dev = data.surf.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    covs, moves, views = [], [], []
    for s in range(0, len(obj_all), batch):
        obj, first = obj_all[s:s + batch].to(dev), first_all[s:s + batch].to(dev)
        env = NbvEnv(data, len(obj), budget=budget, move_cost=move_cost)
        env.reset(obj, first)
        cov, mv, vw = [env.coverage()], torch.zeros(len(obj), device=dev), [first]
        done = False
        while not done:
            v = picker(env, gen)
            _, _, m, done = env.step(v)
            cov.append(env.coverage()); mv += m; vw.append(v)
        covs.append(torch.stack(cov, 1)); moves.append(mv); views.append(torch.stack(vw, 1))
    cov = torch.cat(covs)
    return {"coverage": cov.mean(0).tolist(), "coverage_final": cov[:, -1].mean().item(),
            "move_m": torch.cat(moves).mean().item(), "views": torch.cat(views).cpu(), "obj": obj_all,
            "coverage_per_episode": cov[:, -1].cpu()}
