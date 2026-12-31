"""参考: 復元の形の細部の精度が何で決まるかの切り分け(test の 100 物 × 最初の視点 1 個、正解の深度)。

同じ視点(最も離れた視点の 6 枚、と 64 視点の全て)で、TSDF の格子と切り捨て幅(128³・15 mm = 今までの評価、256³・15 mm、
256³・7.5 mm)と、TSDF を通さない深度の点そのもの(深度の画像 256 px の限界)を比べる。F 値は 5 mm・1 cm・2 cm 以内。
正解の点(gt_points)の間隔の平均も出す(5 mm の F 値はこの間隔に左右される)。
    .venv/bin/python -u unity/exp00011_nbv_reconstruction/recon_resolution.py
"""
import sys, json, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, torch
from scipy.spatial import cKDTree
import nbv_env as E, common as C
d = E.DATA / "test"
depth = np.load(d / "depth.npy", mmap_mode="r")
c2w = torch.from_numpy(np.load(d / "cam_to_world.npy")).float().cuda()
gt = np.load(d / "gt_points.npy", mmap_mode="r")
data = E.ViewData("test")
r = E.rollout_eval(data, E.pick_farthest, budget=6, starts=1)
six = r["views"].numpy()
def metr(pred, g):
    if len(pred) == 0: return None
    a = cKDTree(g).query(pred)[0]; b = cKDTree(pred).query(g)[0]
    out = {"chamfer_mm": 500 * (a.mean() + b.mean())}
    for t in (0.005, 0.01, 0.02):
        p, q = (a < t).mean(), (b < t).mean(); out[f"F{int(t*1000)}mm"] = 0 if p + q == 0 else 2 * p * q / (p + q)
    return out
rng = np.random.default_rng(0)
res = {}
for vname in ("6 views (farthest)", "64 views"):
    acc = {}
    t0 = time.time()
    for o in range(data.n):
        vs = list(six[o]) if vname != "64 views" else list(range(64))
        dd = torch.from_numpy(np.asarray(depth[o][vs], np.float32)).cuda()
        g = np.asarray(gt[o])
        rows = {}
        for R, tr in ((128, 0.015), (256, 0.015), (256, 0.0075)):
            tsdf, w = C.tsdf_fuse(dd, c2w[vs], res=R, trunc=tr)
            rows[f"tsdf{R}_trunc{tr*1000:g}mm"] = metr(C.extract_points(tsdf, w), g)
        pts = torch.cat(C.unproject(dd, c2w[vs])).cpu().numpy()
        pts = pts[rng.choice(len(pts), min(len(pts), 200000), replace=False)]
        rows["raw_depth_points"] = metr(pts, g)
        for k, m in rows.items():
            if m: [acc.setdefault(k, {}).setdefault(mk, []).append(mv) for mk, mv in m.items()]
    res[vname] = {k: {mk: round(float(np.mean(mv)), 4) for mk, mv in v.items()} for k, v in acc.items()}
    print(vname, f"{time.time()-t0:.0f}s", flush=True)
    for k, v in res[vname].items(): print("  ", k, v, flush=True)
# 正解の点の間隔(評価の床): 正解の点どうしの最近傍の距離
nn = [cKDTree(np.asarray(gt[o])).query(np.asarray(gt[o]), k=2)[0][:, 1].mean() for o in range(0, 100, 10)]
print("gt point spacing mm", round(1000 * float(np.mean(nn)), 2))
res["gt_point_spacing_mm"] = round(1000 * float(np.mean(nn)), 2)
json.dump(res, open(__import__("pathlib").Path(__file__).parent / "results" / "recon_resolution_test.json", "w"), indent=1)
