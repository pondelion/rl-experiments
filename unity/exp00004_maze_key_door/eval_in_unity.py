"""学習した方策を、Python を通さず Unity の中(Inference Engine)だけで動かして成績を測る。

目的: 8 ビットに量子化した方策(.sentis)で成績が落ちないかを、ブラウザのデモと同じ推論の仕組み
(ML-Agents の Agent + Inference Engine の CPU 推論)で確かめる。fp32 の ONNX も同じ手順で測る。

評価用の Windows のビルド(場面の MazeDemo に方策を割り当てたもの)を、方策ごとに 1 つずつ起動する:
    -policy 名前 -evalEpisodes 回数 -evalLayout 最初の迷路の番号 -evalSize 大きさ -evalOut 結果の JSON
エピソード i は迷路の番号 (最初の番号 + i) を使うので、方策が違っても同じ迷路で比べられる。

使い方:
    .venv/bin/python unity/exp00004_maze_key_door/eval_in_unity.py --build <exe のパス> \
        --policies count_s1,count_s1_uint8 --size 4 --out unity/exp00004_maze_key_door/runs/unity_eval_size4.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

# 学習・val・test で使う迷路の番号と重ならない番号から始める
EVAL_LAYOUT = 2_000_000


def windows_path(path: Path) -> str:
    """WSL のパスを Windows のパスにする(Unity の側に渡すため)。"""
    return subprocess.run(["wslpath", "-w", str(path)], check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True, help="評価用の Windows のビルドの exe(WSL から見たパス)")
    parser.add_argument("--policies", default="count_s1,count_s1_uint8,count_s2,count_s2_uint8")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--layout", type=int, default=EVAL_LAYOUT)
    parser.add_argument("--size", type=int, default=4, help="迷路の大きさ(部屋の数が size x size)")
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
        result = work / f"{name}_size{args.size}.json"
        result.unlink(missing_ok=True)
        procs[name] = (subprocess.Popen(
            [args.build, "-batchmode", "-policy", name, "-evalEpisodes", str(args.episodes),
             "-evalLayout", str(args.layout), "-evalSize", str(args.size), "-evalOut", windows_path(result)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), result)

    summary = {"episodes": args.episodes, "layout": args.layout, "size": args.size, "policies": {}}
    for name, (proc, result) in procs.items():
        proc.wait()
        data = json.loads(result.read_text())
        success = np.array(data["success"])
        summary["policies"][name] = {
            "success": round(float(success.mean()), 4),
            "key": round(float(np.mean(data["key"])), 4),
            "door": round(float(np.mean(data["door"])), 4),
            "seconds": data["seconds"], "success_per_episode": data["success"],
        }
    # 8 ビット版と fp32 の差を、同じ迷路どうしの差の平均 ± 標準誤差で出す
    for name in list(summary["policies"]):
        base = name.removesuffix("_uint8")
        if name.endswith("_uint8") and base in summary["policies"]:
            diff = (np.array(summary["policies"][name]["success_per_episode"])
                    - np.array(summary["policies"][base]["success_per_episode"]))
            summary["policies"][name]["diff_vs_fp32"] = round(float(diff.mean()), 4)
            summary["policies"][name]["diff_se"] = round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 4)
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "success_per_episode"}
                      for k, v in summary["policies"].items()}, indent=2))


if __name__ == "__main__":
    main()
