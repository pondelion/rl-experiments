"""Web のデモ用に、test の物ごと・選び方ごとの、選んだ視点と、各枚数で新しく表面と分かったボクセルを書き出す(正解の深度、段 1)。

Unity のデモ(NbvDemo.cs)が、物を seed から作り、カメラを選んだ視点へ順に動かして、覆えたボクセルを隣に積み上げる。
書き出し先: UnityProjectURP の exp00011 の Resources/nbv_demo.json(ビルドに含める)。
デモで選べる細かいボクセルは、ブラウザの Unity がその場で深度を描いて作る。その確かめ用に、細かい格子(128³・256³。
make_fine_cache.py)での覆えた割合も coverage128 / coverage256 に書く。
    .venv/bin/python unity/exp00011_nbv_reconstruction/export_demo.py --out <Unity のプロジェクト>/Assets/Experiments/exp00011_nbv_reconstruction/Resources/nbv_demo.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import common as C
import nbv_env as E
from make_cache import SPLITS
from train_nbv import build_policy

FINE = (128, 256)

HERE = Path(__file__).parent
POLICIES = {"ppo_ray_cov_b6_lr5e-5_s0": "PPO", "ppo_ray_cov_move0.1_b6_lr5e-5_s0": "PPO + 移動の罰"}
LABELS = {"random": "ランダム", "farthest": "最も離れた視点", "unknown_gain": "未知のボクセルを数える貪欲法", "oracle": "64 視点を先に全部見る貪欲法(参考)"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--objects", type=int, default=20)
    args = p.parse_args()
    data = E.ViewData("test")
    fine = {g: (np.load(E.DATA / "test" / f"fine{g}_bits.npy"), np.load(E.DATA / "test" / f"fine{g}_count.npy")) for g in FINE}
    seeds = list(SPLITS["test"])
    pickers = {"random": E.pick_random, "farthest": E.pick_farthest, "unknown_gain": E.UnknownGain(data), "oracle": E.pick_oracle}
    for name in POLICIES:
        ck = torch.load(HERE / "runs" / name / "best.pt")
        m = build_policy(ck["args"].get("arch", "cnn"), data.cam_to_world).cuda()
        m.load_state_dict(ck["model"]); m.eval()
        pickers[name] = m.greedy
    out = {"views": C.candidate_views().round(3).tolist(), "grid": C.GRID, "lo": C.LO.tolist(), "span": C.SPAN,
           "target_y": C.TARGET_Y, "fov": C.FOV, "methods": [{"id": k, "label": POLICIES.get(k, LABELS.get(k))} for k in pickers],  # JsonUtility で読めるよう、辞書や入れ子の配列を使わない
           "objects": []}
    runs = {k: E.rollout_eval(data, f, budget=6) for k, f in pickers.items()}
    for o in range(args.objects):
        ep = o * 3  # 物ごとに決まった最初の視点の 1 つ目のエピソード
        item = {"seed": seeds[o], "runs": []}
        for k, r in runs.items():
            views = r["views"][ep].tolist()
            seen = torch.zeros(E.G3, dtype=torch.bool, device=data.surf.device)
            new, cov = [], []
            for v in views:
                s = E.unpack(data.surf[o, v])
                new.append(torch.nonzero(s & ~seen).flatten().tolist())
                seen |= s
                cov.append(round((seen.sum() / data.total[o]).item(), 4))
            steps = [{"voxels": n} for n in new]
            extra = {}
            for g, (bits, count) in fine.items():
                seen_f = np.zeros(bits.shape[-1] * 8, bool)
                cov_f = []
                for v in views:
                    seen_f |= np.unpackbits(bits[o, v]).astype(bool)
                    cov_f.append(round(float(seen_f.sum() / count[o]), 4))
                extra[f"coverage{g}"] = cov_f
            move = sum(data.move[a, b].item() for a, b in zip(views[:-1], views[1:]))
            item["runs"].append({"method": k, "views": views, "steps": steps, "coverage": cov, **extra,
                                 "move_m": round(move, 2)})
        out["objects"].append(item)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(args.out, args.out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
