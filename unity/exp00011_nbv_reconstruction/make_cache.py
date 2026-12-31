"""物ごとに全ての候補の視点を Unity で撮り、学習・評価に使うキャッシュを作る(RL の学習は Unity を使わずこのキャッシュだけで回す)。

分け方(物の seed): train 1〜2000、val 100001〜100100、test 200001〜200100。
書き出すもの(unity/data/exp00011/<split>/):
- surf.npy, free.npy: (物, 視点, 32³/8) uint8。視点ごとの表面・何もないボクセルの印(common.RayTable.view_masks。128 px の正解の深度から)を
  8 個ずつ詰めたもの
- cam_to_world.npy: (視点, 4, 4)(全ての物で共通)
- val・test だけ: depth.npy (物, 視点, 256, 256) float16 [m]、rgb.npy (物, 視点, 256, 256, 3) uint8、
  gt_points.npy (物, 20000, 3) float32(物のメッシュの表面の点のうち、いずれかの候補の視点から見えるもの。足りない分は繰り返して埋める)
    .venv/bin/python unity/exp00011_nbv_reconstruction/make_cache.py --split train
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import common as C
from stream import UnityPool

HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "exp00011"
SPLITS = {"train": range(1, 2001), "val": range(100001, 100101), "test": range(200001, 200101)}
N_GT = 20000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(SPLITS), required=True)
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--port", type=int, default=5700)
    args = parser.parse_args()
    seeds = list(SPLITS[args.split])
    full = args.split != "train"
    out = DATA / args.split
    out.mkdir(parents=True, exist_ok=True)
    views = C.candidate_views()
    n, nb = len(seeds), C.GRID ** 3 // 8
    surf = np.lib.format.open_memmap(out / "surf.npy", "w+", np.uint8, (n, C.N_VIEWS, nb))
    free = np.lib.format.open_memmap(out / "free.npy", "w+", np.uint8, (n, C.N_VIEWS, nb))
    if full:
        depth256 = np.lib.format.open_memmap(out / "depth.npy", "w+", np.float16, (n, C.N_VIEWS, 256, 256))
        rgb256 = np.lib.format.open_memmap(out / "rgb.npy", "w+", np.uint8, (n, C.N_VIEWS, 256, 256, 3))
        gt_points = np.lib.format.open_memmap(out / "gt_points.npy", "w+", np.float32, (n, N_GT, 3))
    pool = UnityPool(args.players, HERE / "runs" / f"cache_{args.split}", port=args.port)
    table, c2w_ref = None, None

    def fetch(seed: int) -> tuple:
        r = pool.request(seed, views, size=128)
        r2 = pool.request(seed, views, size=256, rgb=True, mesh=True) if full else None
        return r, r2

    t0 = time.time()
    try:
        with ThreadPoolExecutor(args.players) as ex:
            for i, (r, r2) in enumerate(ex.map(fetch, seeds)):
                c2w = torch.from_numpy(r["cam_to_world"]).cuda()
                if table is None:
                    table, c2w_ref = C.RayTable(c2w), r["cam_to_world"]
                    np.save(out / "cam_to_world.npy", c2w_ref)
                assert np.abs(r["cam_to_world"] - c2w_ref).max() < 1e-5, "視点の姿勢が物によって違う"
                s, f = table.view_masks(torch.from_numpy(r["depth"]).cuda(), c2w)
                surf[i] = np.packbits(s.cpu().numpy(), axis=1)
                free[i] = np.packbits(f.cpu().numpy(), axis=1)
                if full:
                    assert np.abs(r2["cam_to_world"] - c2w_ref).max() < 1e-5
                    depth256[i] = r2["depth"].astype(np.float16)
                    rgb256[i] = r2["rgb"]
                    rng = np.random.default_rng(seeds[i])
                    pts = C.sample_mesh(r2["verts"], r2["tris"], 4 * N_GT, rng)
                    pts = pts[C.visible_points(pts, r2["depth"], r2["cam_to_world"], tol=0.005)]
                    gt_points[i] = pts[rng.choice(len(pts), N_GT, replace=len(pts) < N_GT)]
                if (i + 1) % 100 == 0 or i + 1 == n:
                    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {args.split} {i + 1}/{n} {time.time() - t0:.0f}s "
                          f"surf vox/view {s.sum(1).float().mean():.0f} union {s.any(0).sum()}", flush=True)
    finally:
        pool.close()
    for a in (surf, free) + ((depth256, rgb256, gt_points) if full else ()):
        a.flush()


if __name__ == "__main__":
    main()
