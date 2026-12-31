"""exp00011 の共通処理: 候補の視点、深度から 3D の点への戻し方、ボクセルの格子(観測の状態)、TSDF での再構築、形の評価。

座標は Unity のワールド座標(y が上、単位 m)。物は原点の周り(半径 0.5 m ほど)で床 y = 0 の上に立つ。
"""
from __future__ import annotations

import math

import numpy as np
import torch
from einops import rearrange

# ---- 候補の視点 -------------------------------------------------------------------------------------------
N_VIEWS = 64
DIST = 1.8           # 物の中心からカメラまでの距離 [m]
TARGET_Y = 0.35      # カメラが向く物の中心の高さ [m](Unity の NbvStreamClient.Target と同じ)
FOV = 40.0           # 縦の画角 [度]
EL_RANGE = (5.0, 75.0)


def candidate_views(n: int = N_VIEWS) -> np.ndarray:
    """上半球にほぼ均等に並べた n 個の視点(Fibonacci 格子)。返り値は (n, 3) の [方位角 [度], 仰角 [度], 距離 [m]]。"""
    lo, hi = (math.sin(math.radians(e)) for e in EL_RANGE)
    i = np.arange(n) + 0.5
    el = np.degrees(np.arcsin(lo + (hi - lo) * i / n))  # 仰角の正弦を均等に取ると球面の面積に比例して並ぶ
    az = np.degrees(i * math.pi * (3 - math.sqrt(5))) % 360  # 黄金角ずつ回す
    return np.stack([az, el, np.full(n, DIST)], 1).astype(np.float32)


def view_dirs(views: np.ndarray) -> np.ndarray:
    """視点の方向の単位ベクトル (n, 3)(物の中心からカメラへ)。"""
    az, el = np.radians(views[:, 0]), np.radians(views[:, 1])
    return np.stack([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], 1)


def pixel_rays(cam_to_world: torch.Tensor, size: int, fov: float = FOV) -> tuple[torch.Tensor, torch.Tensor]:
    """各画素を通る光線。深度 d の点は origin + d * dir(dir はカメラの前方向の成分が 1 になる長さ)。

    Args:
        cam_to_world: (V, 4, 4)。カメラ座標は x 右・y 上・-z が前(Unity の cameraToWorldMatrix)。
        size: 画像の幅 = 高さ。

    Returns:
        origin (V, 3), dir (V, size, size, 3)。画像の 0 行目が一番上。
    """
    f = 0.5 * size / math.tan(math.radians(fov) / 2)
    c = (torch.arange(size, device=cam_to_world.device, dtype=torch.float32) + 0.5 - size / 2) / f
    y, x = torch.meshgrid(-c, c, indexing="ij")  # 行が下へ進むほど y(上向き)は減る
    cam = torch.stack([x, y, -torch.ones_like(x)], -1)              # (size, size, 3) 深度 1 の点のカメラ座標
    rot = cam_to_world[:, :3, :3]
    dirs = torch.einsum("vij,hwj->vhwi", rot, cam)                    # (V, size, size, 3)
    return cam_to_world[:, :3, 3], dirs


def unproject(depth: torch.Tensor, cam_to_world: torch.Tensor, fov: float = FOV) -> list[torch.Tensor]:
    """深度画像 (V, H, W) から、物の画素の 3D の点を視点ごとに返す(長さ V のリスト、各 (n_i, 3))。"""
    origin, dirs = pixel_rays(cam_to_world, depth.shape[-1], fov)
    pts = origin[:, None, None] + depth[..., None] * dirs
    return [p[d > 0] for p, d in zip(pts, depth)]


# ---- 観測の状態のボクセルの格子 ----------------------------------------------------------------------------
GRID = 32
LO = torch.tensor([-0.6, -0.05, -0.6])
SPAN = 1.2
VOX = SPAN / GRID


def voxel_index(p: torch.Tensor, grid: int = GRID) -> tuple[torch.Tensor, torch.Tensor]:
    """点 (..., 3) の、ボクセルの通し番号 (...,) と格子の中にあるか (...,)。"""
    ijk = torch.floor((p - LO.to(p.device)) / (SPAN / grid)).long()
    inside = ((ijk >= 0) & (ijk < grid)).all(-1)
    ijk = ijk.clamp(0, grid - 1)
    return (ijk[..., 0] * grid + ijk[..., 1]) * grid + ijk[..., 2], inside


class RayTable:
    """候補の視点ごとに、間引いた画素の光線に沿って並べた点の、ボクセルの番号と距離(物によらないので 1 度だけ作る)。

    光線は ray_size × ray_size 本、点は step 間隔で、カメラから格子の範囲を通り抜けるまで。
    観測の状態の更新(何もない空間 = free の切り出し)と、未知のボクセルを数える貪欲法の基準に使う。
    """

    def __init__(self, cam_to_world: torch.Tensor, ray_size: int = 64, step: float = VOX / 2, device: str = "cuda"):
        origin, dirs = pixel_rays(cam_to_world.to(device), ray_size)
        dist = (origin.norm(dim=-1)).max().item()
        t = torch.arange(dist - 1.0, dist + 1.0, step, device=device)  # 物の中心から ±1 m の範囲だけ(格子の外接球は半径 1.04 m)
        pts = origin[:, None, None, None] + t[:, None] * dirs[:, :, :, None]   # (V, R, R, S, 3)
        idx, inside = voxel_index(pts)
        inside &= pts[..., 1] >= 0                                             # 床より下は見えない
        self.ray_size, self.t = ray_size, t
        self.idx = rearrange(idx, "v h w s -> v (h w) s")                       # (V, R², S)
        self.inside = rearrange(inside, "v h w s -> v (h w) s")

    def view_masks(self, depth: torch.Tensor, cam_to_world: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """1 つの物の各視点の深度 (V, H, W) から、視点ごとの表面のボクセル・何もないボクセルの印 (V, GRID³) bool を作る。

        表面 = 物の画素を 3D に戻した点が入るボクセル。何もない = 光線が物に当たるまで(当たらない光線は格子を抜けるか床まで)に
        通ったボクセル(表面のボクセルを除く)。
        """
        V = depth.shape[0]
        surf = torch.zeros(V, GRID ** 3, dtype=torch.bool, device=depth.device)
        for v, p in enumerate(unproject(depth, cam_to_world)):
            i, ok = voxel_index(p)
            surf[v, i[ok]] = True
        # 光線ごとの物までの距離(間引いた解像度で。物のない光線は無限大)
        d = torch.nn.functional.interpolate(depth[:, None], size=(self.ray_size,) * 2, mode="nearest")
        d = rearrange(d, "v 1 h w -> v (h w)")
        d = torch.where(d > 0, d, torch.full_like(d, float("inf")))
        reach = self.inside & (self.t[None, None] < d[..., None] - VOX)        # 物の手前 1 ボクセル分まで
        free = torch.zeros_like(surf)
        free.scatter_(1, rearrange(torch.where(reach, self.idx, 0), "v r s -> v (r s)"),
                      rearrange(reach, "v r s -> v (r s)"))
        # scatter_ は同じ番号に True と False が来ると最後が残るので、reach の無い点を番号 0 に寄せた分を戻す
        free[:, 0] = (reach & (self.idx == 0)).flatten(1).any(1)
        return surf, free & ~surf


# ---- TSDF での再構築と形の評価 ------------------------------------------------------------------------------
def tsdf_fuse(depth: torch.Tensor, cam_to_world: torch.Tensor, res: int = 128, trunc: float = 0.015) -> tuple[np.ndarray, np.ndarray]:
    """深度画像 (K, H, W) を TSDF の格子 (res³) に重ねる。

    各ボクセルの中心を各視点の画像に投影し、その画素の深度 d とボクセルの奥行き z の差 (d - z) / trunc を [-1, 1] に切って平均する。
    物の画素で d - z < -trunc(表面より奥)の視点は数えない。物の無い画素に写る(光線が物に当たらない)ボクセルは +1(空)を足す。
    どの視点からも観測されないボクセルは重み 0 のまま(メッシュを取り出さない)。

    Returns:
        tsdf (res, res, res), weight (res, res, res)。並びは (x, y, z)。
    """
    dev = depth.device
    c = (torch.arange(res, device=dev, dtype=torch.float32) + 0.5) * (SPAN / res)
    gx, gy, gz = torch.meshgrid(c, c, c, indexing="ij")
    pts = torch.stack([gx, gy, gz], -1).reshape(-1, 3) + LO.to(dev)
    tsdf = torch.zeros(pts.shape[0], device=dev)
    weight = torch.zeros_like(tsdf)
    size = depth.shape[-1]
    f = 0.5 * size / math.tan(math.radians(FOV) / 2)
    world_to_cam = torch.linalg.inv(cam_to_world.to(dev))
    for d_img, w2c in zip(depth, world_to_cam):
        pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
        z = -pc[:, 2]
        col = torch.floor(pc[:, 0] / z * f + size / 2).long()
        row = torch.floor(-pc[:, 1] / z * f + size / 2).long()
        ok = (z > 0) & (col >= 0) & (col < size) & (row >= 0) & (row < size)
        d = d_img[row.clamp(0, size - 1), col.clamp(0, size - 1)]
        sdf = torch.where(d > 0, (d - z) / trunc, torch.ones_like(z))   # 物の無い画素 = 光線上は空
        use = ok & (sdf >= -1) & (pts[:, 1] >= 0)
        tsdf += torch.where(use, sdf.clamp(max=1), 0)
        weight += use.float()
    tsdf = torch.where(weight > 0, tsdf / weight.clamp(min=1), torch.ones_like(tsdf))
    return tsdf.reshape(res, res, res).cpu().numpy(), weight.reshape(res, res, res).cpu().numpy()


def extract_points(tsdf: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """TSDF の 0 の面をマーチングキューブで取り出し、その頂点 (n, 3)(ワールド座標)を返す。面が無ければ (0, 3)。"""
    from skimage.measure import marching_cubes
    res = tsdf.shape[0]
    mask = weight > 0
    if not mask.any() or tsdf[mask].min() > 0 or tsdf[mask].max() < 0:
        return np.zeros((0, 3), np.float32)
    verts, *_ = marching_cubes(tsdf, level=0.0, mask=mask)
    return (verts + 0.5) * (SPAN / res) + LO.numpy()


def sample_mesh(verts: np.ndarray, tris: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """メッシュの表面から面積に比例して n 点を一様に取る。"""
    a, b, c = (verts[tris[:, k]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    t = rng.choice(len(tris), n, p=area / area.sum())
    u, v = rng.random((2, n))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[t] + u[:, None] * (b[t] - a[t]) + v[:, None] * (c[t] - a[t])


def visible_points(points: np.ndarray, depth: np.ndarray, cam_to_world: np.ndarray, tol: float = 0.01) -> np.ndarray:
    """表面の点のうち、いずれかの視点で見えている(その画素の深度と tol 以内で一致する)ものの印 (n,) bool。

    部品が重なった内側の面や床に接した底など、どの候補の視点からも見えない面を正解から除くために使う。
    """
    size = depth.shape[-1]
    f = 0.5 * size / math.tan(math.radians(FOV) / 2)
    seen = np.zeros(len(points), bool)
    for d_img, c2w in zip(depth, cam_to_world):
        w2c = np.linalg.inv(c2w)
        pc = points @ w2c[:3, :3].T + w2c[:3, 3]
        z = -pc[:, 2]
        col = np.floor(pc[:, 0] / z * f + size / 2).astype(int)
        row = np.floor(-pc[:, 1] / z * f + size / 2).astype(int)
        ok = (z > 0) & (col >= 0) & (col < size) & (row >= 0) & (row < size)
        d = d_img[row.clip(0, size - 1), col.clip(0, size - 1)]
        seen |= ok & (d > 0) & (np.abs(d - z) < tol)
    return seen


def shape_metrics(pred: np.ndarray, gt: np.ndarray, tau: float = 0.02) -> dict:
    """再構築の点 pred と正解の表面の点 gt の比較。

    Returns:
        accuracy_mm(pred の各点から gt への距離の平均)、completeness_mm(gt の各点から pred への距離の平均)、
        chamfer_mm(その 2 つの平均)、fscore(距離 tau 以内の割合の precision と recall の調和平均)、fscore_1cm(同じく 1 cm 以内。
        細かい部分の再現を見る)。pred が空なら距離は nan、F は 0。
    """
    from scipy.spatial import cKDTree
    if len(pred) == 0:
        return {"accuracy_mm": float("nan"), "completeness_mm": float("nan"), "chamfer_mm": float("nan"), "fscore": 0.0, "fscore_1cm": 0.0}
    d_pg = cKDTree(gt).query(pred)[0]
    d_gp = cKDTree(pred).query(gt)[0]
    def f(t: float) -> float:
        p, r = (d_pg < t).mean(), (d_gp < t).mean()
        return 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return {"accuracy_mm": 1000 * d_pg.mean(), "completeness_mm": 1000 * d_gp.mean(),
            "chamfer_mm": 500 * (d_pg.mean() + d_gp.mean()), "fscore": f(tau), "fscore_1cm": f(0.01)}
