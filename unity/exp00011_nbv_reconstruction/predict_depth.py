"""段 2 の深度のモデル(best.pt)で、val・test のキャッシュの全ての視点の深度を推定して書き出す(train_depth.py の学習の最後と同じ処理。
キャッシュを作り直したあとに、学習し直さずに推定の深度だけを作るため)。

    .venv/bin/python -u unity/exp00011_nbv_reconstruction/predict_depth.py --name depth_cnxtt_dinov3_stream_60k --split test
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

import train_depth as T


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="depth_cnxtt_dinov3_stream_60k")
    p.add_argument("--split", choices=["val", "test"], default="test")
    args = p.parse_args()
    torch.cuda.empty_cache()
    model = T.DepthNet(pretrained=False).cuda()
    model.load_state_dict(torch.load(T.HERE / "runs" / args.name / "best.pt")["model"])
    rgb = np.load(T.DATA / args.split / "rgb.npy", mmap_mode="r")
    pred = np.stack([T.predict(model, np.asarray(rgb[i])) for i in range(rgb.shape[0])]).astype(np.float16)
    np.save(T.DATA / args.split / f"depth_pred_{args.name}.npy", pred)
    print(args.split, pred.shape)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
