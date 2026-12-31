"""視点の選び方ごとに、選んだ視点の深度から TSDF で形を作り、物の本当の表面と比べる(段 1・段 3 の最終の評価)。

観測(--obs):
- gt: 方策が見る観測の状態も、TSDF に重ねる深度も、Unity の正解の深度(段 1)
- pred: どちらも RGB から推定した深度(段 2 のモデル --depth-model の出力。段 3。学習した方策はそのまま使う)
評価: 分け方の全ての物 × 決まった最初の視点 3 個。budget 枚の視点を選び、
- 覆えた割合(選んだ視点で表面と分かったボクセルの割合。観測が推定でも、正解の深度の印で数える)。32³ に加えて、
  細かい格子 128³・256³(make_fine_cache.py)でも数える(coverage128_final・coverage256_final)
- 形の誤差(Chamfer 距離 [mm]・F 値(2 cm 以内、と 1 cm 以内の fscore_1cm)・精度・完全さ。正解は物のメッシュの表面のうち候補のいずれかの視点から見える点)
- 移動距離 [m]
を求める。参考に、64 視点の全てを使ったときの形の誤差も出す。
--fine 128 / 256 では、64 視点を先に全部見る貪欲法(oracle)がその細かい格子で覆えた割合が最も増える視点を選ぶ。
    .venv/bin/python -u unity/exp00011_nbv_reconstruction/eval_recon.py --split test --obs gt --policies ppo_cov_b6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common as C
import nbv_env as E
from train_nbv import build_policy

HERE = Path(__file__).parent


def masks_from_depth(depth: np.ndarray, c2w: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """深度 (物, 視点, H, W) から、キャッシュと同じ詰めた印 (物, 視点, G3 / 8) を作る。"""
    table = C.RayTable(torch.from_numpy(c2w).cuda())
    c = torch.from_numpy(c2w).cuda()
    surf, free = [], []
    for d in depth:
        s, f = table.view_masks(torch.from_numpy(np.asarray(d, np.float32)).cuda(), c)
        surf.append(torch.from_numpy(np.packbits(s.cpu().numpy(), axis=1)))
        free.append(torch.from_numpy(np.packbits(f.cpu().numpy(), axis=1)))
    return torch.stack(surf).cuda(), torch.stack(free).cuda()


def gt_coverage(gt: E.ViewData, obj: torch.Tensor, views: torch.Tensor) -> np.ndarray:
    """選んだ視点 (エピソード, 枚数) の、正解の印での覆えた割合 (エピソード, 枚数)。"""
    out = []
    for o, vs in zip(obj.tolist(), views.tolist()):
        seen = torch.zeros(E.G3, dtype=torch.bool, device=gt.surf.device)
        row = []
        for v in vs:
            seen |= E.unpack(gt.surf[o, v])
            row.append((seen.sum() / gt.total[o]).item())
        out.append(row)
    return np.array(out)


def fine_coverage(split: str, res: int, obj: torch.Tensor, views: torch.Tensor) -> np.ndarray:
    """選んだ視点 (エピソード, 枚数) の、細かい格子 res³ での最後の枚数の覆えた割合 (エピソード,)。"""
    bits = np.load(E.DATA / split / f"fine{res}_bits.npy", mmap_mode="r")
    total = np.load(E.DATA / split / f"fine{res}_count.npy")
    return np.array([np.unpackbits(np.bitwise_or.reduce(bits[o, vs], axis=0)).sum() / total[o]
                     for o, vs in zip(obj.tolist(), views.tolist())])


def recon(depth: np.ndarray, c2w: torch.Tensor, gt_points: np.ndarray, obj: np.ndarray, views: np.ndarray, trunc: float = 0.015,
          res: int = 128) -> dict:
    ms = []
    for o, vs in zip(obj, views):
        d = torch.from_numpy(np.asarray(depth[o][list(vs)], np.float32)).cuda()
        tsdf, w = C.tsdf_fuse(d, c2w[list(vs)], res=res, trunc=trunc)
        ms.append(C.shape_metrics(C.extract_points(tsdf, w), gt_points[o]))
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--obs", choices=["gt", "pred"], default="gt")
    p.add_argument("--depth-model", default="depth_cnxtt_dinov3_stream_30k")
    p.add_argument("--policies", nargs="*", default=[])
    p.add_argument("--budget", type=int, default=6)
    p.add_argument("--out", default=None)
    p.add_argument("--tsdf-res", type=int, default=128, help="TSDF の格子の数(128 = 1 辺 9.4 mm、256 = 4.7 mm)")
    p.add_argument("--trunc", type=float, default=0.015, help="TSDF の切り捨て幅 [m]")
    p.add_argument("--fine", type=int, default=0, choices=[0, 128, 256], help="oracle が覆えた割合を数える細かい格子(0 なら 32³)")
    p.add_argument("--methods", nargs="*", default=None, help="測る選び方を絞る(省くと全部)")
    args = p.parse_args()
    d = E.DATA / args.split
    c2w_np = np.load(d / "cam_to_world.npy")
    c2w = torch.from_numpy(c2w_np).cuda()
    gt_data = E.ViewData(args.split, fine=args.fine)
    if args.obs == "gt":
        depth, obs_data = np.load(d / "depth.npy", mmap_mode="r"), gt_data
    else:
        depth = np.load(d / f"depth_pred_{args.depth_model}.npy", mmap_mode="r")
        s, f = masks_from_depth(depth, c2w_np)
        obs_data = E.ViewData(args.split, surf=s, free=f)
    gt_points = np.load(d / "gt_points.npy", mmap_mode="r")

    pickers = {"random": E.pick_random, "farthest": E.pick_farthest, "unknown_gain": E.UnknownGain(obs_data)}
    if args.obs == "gt":
        pickers["oracle"] = E.pick_oracle   # 正解を使うので推定の観測では使わない
    for name in args.policies:
        ck = torch.load(HERE / "runs" / name / "best.pt")
        model = build_policy(ck["args"].get("arch", "cnn"), gt_data.cam_to_world).cuda()
        model.load_state_dict(ck["model"])
        model.eval()
        pickers[name] = model.greedy

    if args.methods:
        pickers = {k: v for k, v in pickers.items() if k in args.methods}
    res = {"trunc": args.trunc, "tsdf_res": args.tsdf_res, "fine": args.fine, "split": args.split, "obs": args.obs, "budget": args.budget,
           "depth_model": args.depth_model if args.obs == "pred" else None, "methods": {}}
    for name, picker in pickers.items():
        t0 = time.time()
        r = E.rollout_eval(obs_data, picker, budget=args.budget)
        cov = gt_coverage(gt_data, r["obj"], r["views"])
        m = recon(depth, c2w, gt_points, r["obj"].numpy(), r["views"].numpy(), args.trunc, args.tsdf_res)
        fine = {f"coverage{g}_final": round(float(fine_coverage(args.split, g, r["obj"], r["views"]).mean()), 4) for g in (128, 256)}
        res["methods"][name] = {"coverage": cov.mean(0).round(4).tolist(), "coverage_final": round(float(cov[:, -1].mean()), 4), **fine,
                                "move_m": round(r["move_m"], 3), **{k: round(v, 4) for k, v in m.items()}}
        print(name, f"{time.time() - t0:.0f}s", json.dumps(res["methods"][name]), flush=True)
    # 参考: 64 視点の全て
    allv = np.tile(np.arange(C.N_VIEWS), (gt_data.n, 1))
    res["all_views"] = {k: round(v, 4) for k, v in recon(depth, c2w, gt_points, np.arange(gt_data.n), allv, args.trunc, args.tsdf_res).items()}
    print("all_views", res["all_views"])
    out = HERE / "results" / (args.out or f"recon_{args.split}_{args.obs}.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
