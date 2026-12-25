"""学習した方策を、Python を通さず Unity の中(Inference Engine)だけで動かして成績を測る。

目的: 量子化(重みを 8 ビット・16 ビットにした .sentis)で成績が落ちないかを、ブラウザのデモと同じ
推論の仕組み(ML-Agents の Agent + Inference Engine の CPU 推論)で確かめる。fp32 の ONNX も同じ手順で測り、
PyTorch で測った test の値と並べて、書き出し・画像の向きなどの食い違いがないかも見る。

評価用の Windows のビルド(場面の FpsDemo に方策を割り当てたもの)を、方策ごとに 1 つずつ起動する:
    -policy 名前 -evalEpisodes 回数 -evalSeed 種 -evalOut 結果の JSON
エピソード i の乱数の種は (種 + i) なので、方策が違っても同じ配置のエピソードで比べられる。

使い方:
    .venv/bin/python unity/exp00002_fps_targets/eval_in_unity.py --build <exe のパス> \
        --policies fp32,fp16,uint8 --out unity/exp00002_fps_targets/runs/mnv4s_ppo/unity_eval.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

# Python の test(種 20000〜)と重ならない種
EVAL_SEED = 30_000


def windows_path(path: Path) -> str:
    """WSL のパスを Windows のパスにする(Unity の側に渡すため)。"""
    return subprocess.run(["wslpath", "-w", str(path)], check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True, help="評価用の Windows のビルドの exe(WSL から見たパス)")
    parser.add_argument("--policies", default="fp32,fp16,uint8")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Unity の側が書く結果は、Windows から書ける場所(exe のフォルダ)に置いてから読む
    work = Path(args.build).resolve().parent / "eval_results"
    work.mkdir(exist_ok=True)

    t0 = time.time()
    procs = {}
    for name in args.policies.split(","):
        result = work / f"{name}.json"
        result.unlink(missing_ok=True)
        procs[name] = (subprocess.Popen(
            [args.build, "-batchmode", "-policy", name, "-evalEpisodes", str(args.episodes),
             "-evalSeed", str(args.seed), "-evalOut", windows_path(result)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), result)

    summary = {"episodes": args.episodes, "seed": args.seed, "policies": {}}
    for name, (proc, result) in procs.items():
        proc.wait()
        data = json.loads(result.read_text())
        hits, shots = np.array(data["hits"]), np.array(data["shots"])
        summary["policies"][name] = {
            "hits": round(float(hits.mean()), 3), "hits_std": round(float(hits.std()), 3),
            "shots": round(float(shots.mean()), 2),
            "accuracy": round(float(hits.sum() / max(shots.sum(), 1)), 4),
            "seconds": data["seconds"], "hits_per_episode": data["hits"],
        }
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "hits_per_episode"}
                      for k, v in summary["policies"].items()}, indent=2))


if __name__ == "__main__":
    main()
