"""参考: カメラの姿勢の誤差が復元の形の精度をどれだけ崩すか(test、正解の深度、PPO が選んだ 6 視点)。

現実では姿勢をロボットの関節の値・SfM・SLAM などで求めるので、ずれが乗る。ここでは深度は正解のまま、TSDF に重ねるときの
各視点の姿勢にだけ独立な誤差を入れる(推定した姿勢がずれているのと同じ)。
- 向き: カメラの位置を中心に、各軸 N(0, σ²) [度] の小さな回転
- 位置: 各軸 N(0, σ²) [mm] のずれ
復元は 2 つの設定(格子 128³・切り捨て 15 mm = 今までの評価、格子 256³・切り捨て 7.5 mm = 細かい設定)。
評価は test の 100 物 × 最初の視点 1 個(決まったもの)。
    .venv/bin/python -u unity/exp00011_nbv_reconstruction/pose_noise.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import common as C
import nbv_env as E
from train_nbv import build_policy

HERE = Path(__file__).parent
POLICY = "ppo_ray_cov_b6_lr5e-5_s0"
NOISE = [(0, 0), (0.1, 0), (0.3, 0), (1.0, 0), (0, 1), (0, 3), (0, 10), (0.3, 3)]   # (向き [度], 位置 [mm])
RECON = [(128, 0.015), (256, 0.0075)]                                             # (格子, 切り捨て [m])


def noisy_poses(c2w: np.ndarray, rot_deg: float, trans_mm: float, rng: np.random.Generator) -> np.ndarray:
    """姿勢 (V, 4, 4) の各視点に、向き(カメラの位置を中心にした回転)と位置の独立な誤差を入れる。"""
    out = c2w.copy()
    for v in range(len(out)):
        r = Rotation.from_rotvec(np.radians(rng.normal(0, rot_deg, 3))).as_matrix() if rot_deg else np.eye(3)
        out[v, :3, :3] = r @ out[v, :3, :3]
        out[v, :3, 3] += rng.normal(0, trans_mm / 1000, 3) if trans_mm else 0
    return out


def main() -> None:
    d = E.DATA / "test"
    depth = np.load(d / "depth.npy", mmap_mode="r")
    c2w = np.load(d / "cam_to_world.npy")
    gt = np.load(d / "gt_points.npy", mmap_mode="r")
    data = E.ViewData("test")
    ck = torch.load(HERE / "runs" / POLICY / "best.pt")
    model = build_policy(ck["args"].get("arch", "cnn"), data.cam_to_world).cuda()
    model.load_state_dict(ck["model"])
    model.eval()
    r = E.rollout_eval(data, model.greedy, budget=6, starts=1)
    views = r["views"].numpy()
    res = {"policy": POLICY, "episodes": len(views), "results": []}
    for rot, trans in NOISE:
        for grid, trunc in RECON:
            t0 = time.time()
            rng = np.random.default_rng(0)   # 誤差は条件ごとに同じ乱数の列から作る
            ms = []
            for o, vs in enumerate(views):
                vs = list(vs)
                pose = torch.from_numpy(noisy_poses(c2w[vs], rot, trans, rng)).float().cuda()
                dd = torch.from_numpy(np.asarray(depth[o][vs], np.float32)).cuda()
                tsdf, w = C.tsdf_fuse(dd, pose, res=grid, trunc=trunc)
                ms.append(C.shape_metrics(C.extract_points(tsdf, w), np.asarray(gt[o])))
            row = {"rot_deg": rot, "trans_mm": trans, "tsdf_res": grid, "trunc_mm": trunc * 1000,
                   **{k: round(float(np.nanmean([m[k] for m in ms])), 4) for k in ms[0]}}
            res["results"].append(row)
            print(f"{time.time() - t0:.0f}s", json.dumps(row), flush=True)
    (HERE / "results" / "pose_noise_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
