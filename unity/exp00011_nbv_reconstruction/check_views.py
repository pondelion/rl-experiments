"""Unity から受けた深度・カメラの姿勢・メッシュが互いに合っているかを数で確かめる(画像は見ない)。

- 深度を 3D に戻した点から物のメッシュの表面までの距離(合っていれば数 mm 以下)
- 全視点・数視点の TSDF の再構築の形の誤差、視点ごとの表面のボクセルの数、1 つの物を撮る時間
    .venv/bin/python unity/exp00011_nbv_reconstruction/check_views.py
"""
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

import common as C
from stream import UnityPool

HERE = Path(__file__).parent


def main() -> None:
    pool = UnityPool(1, HERE / "runs" / "check_views")
    views = C.candidate_views()
    rng = np.random.default_rng(0)
    try:
        for seed in (1, 2, 3):
            t0 = time.time()
            r = pool.request(seed, views, size=128, mesh=True)
            t1 = time.time()
            r256 = pool.request(seed, views[:8], size=256, rgb=True)
            t2 = time.time()
            depth = torch.from_numpy(r["depth"]).cuda()
            c2w = torch.from_numpy(r["cam_to_world"]).cuda()
            pts = torch.cat(C.unproject(depth, c2w)).cpu().numpy()
            gt = C.sample_mesh(r["verts"], r["tris"], 200_000, rng)
            d = cKDTree(gt).query(pts)[0]
            frac = (r["depth"] > 0).mean(axis=(1, 2))
            print(f"seed {seed}: 64 views@128 {t1 - t0:.2f}s, 8 views@256+rgb {t2 - t1:.2f}s; verts {len(r['verts'])} tris {len(r['tris'])}; "
                  f"object px frac min/mean/max {frac.min():.3f}/{frac.mean():.3f}/{frac.max():.3f}; "
                  f"depth range {r['depth'][r['depth'] > 0].min():.3f}-{r['depth'].max():.3f}; "
                  f"unproject->mesh dist mm p50 {1000 * np.median(d):.2f} p99 {1000 * np.percentile(d, 99):.2f}; "
                  f"rgb mean {r256['rgb'].mean():.1f} std {r256['rgb'].std():.1f}; 256 vs 128 pose diff {np.abs(r256['cam_to_world'] - r['cam_to_world'][:8]).max():.2e}")
            table = C.RayTable(c2w)
            surf, free = table.view_masks(depth, c2w)
            print(f"  surface vox per view mean {surf.sum(1).float().mean():.0f}, union {surf.any(0).sum()}, free union {free.any(0).sum()}, "
                  f"surf&free(union) {(surf.any(0) & free.any(0)).sum()}")
            vis = C.visible_points(gt[:30000], r["depth"], r["cam_to_world"])
            gt_vis = gt[:30000][vis]
            print(f"  visible GT points {vis.mean():.3f}")
            for k in (2, 4, 8, 64):
                idx = rng.choice(64, k, replace=False)
                tsdf, w = C.tsdf_fuse(depth[idx], c2w[idx])
                m = C.shape_metrics(C.extract_points(tsdf, w), gt_vis)
                print(f"  K={k}: " + " ".join(f"{a}={b:.3f}" for a, b in m.items()))
    finally:
        pool.close()


if __name__ == "__main__":
    main()
