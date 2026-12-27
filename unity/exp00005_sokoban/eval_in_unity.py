"""学習した方策を、Python を通さず Unity の中(Inference Engine)だけで動かして成績を測る。

目的: 8 ビットに量子化した方策(.sentis)で成績が落ちないかを、ブラウザのデモと同じ推論の仕組み
(ML-Agents の Agent + Inference Engine の CPU 推論)で確かめる。fp32 の ONNX も同じ手順で測る。

評価用の Windows のビルド(場面の SokobanDemo に方策を割り当てたもの)を、方策ごとに 1 つずつ起動する:
    -policy 名前 -evalSet 面の集まりの名前 -evalCount 面の数 -evalOut 結果の JSON
面の集まりの先頭から順に 1 面 1 回ずつ解かせるので、方策が違っても同じ面で比べられる。
Unity の中の推論は、方策の確率どおりに行動を選ぶ(Python での評価と同じ)。

使い方:
    .venv/bin/python unity/exp00005_sokoban/eval_in_unity.py --build <exe のパス> \
        --policies none_s2,none_s2_uint8 --set "Boxoban test" --out unity/exp00005_sokoban/runs/unity_eval.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np


def windows_path(path: Path) -> str:
    """WSL のパスを Windows のパスにする(Unity の側に渡すため)。"""
    return subprocess.run(["wslpath", "-w", str(path)], check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True, help="評価用の Windows のビルドの exe(WSL から見たパス)")
    parser.add_argument("--policies", required=True, help="カンマ区切りの方策の名前")
    parser.add_argument("--set", default="Boxoban test", help="デモの面の集まりの名前")
    parser.add_argument("--count", type=int, default=1000)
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
            [args.build, "-batchmode", "-policy", name, "-evalSet", args.set, "-evalCount", str(args.count),
             "-evalOut", windows_path(result)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), result)

    summary = {"set": args.set, "count": args.count, "policies": {}}
    for name, (proc, result) in procs.items():
        proc.wait()
        data = json.loads(result.read_text())
        # 名前の方策が見つからないと、Unity の側はランダムな行動で解くので、方策の名前を必ず確かめる
        if data["policy"] != name or len(data["solved"]) != args.count:
            raise RuntimeError(f"{name}: Unity の側の結果が違う(方策 {data['policy']}、面 {len(data['solved'])} 個)")
        solved = np.array(data["solved"])
        summary["policies"][name] = {"success": round(float(solved.mean()), 4), "solved_per_level": data["solved"]}
    # 8 ビット版と fp32 の差を、同じ面どうしの差の平均 ± 標準誤差で出す
    for name in list(summary["policies"]):
        base = name.removesuffix("_uint8")
        if name.endswith("_uint8") and base in summary["policies"]:
            diff = (np.array(summary["policies"][name]["solved_per_level"])
                    - np.array(summary["policies"][base]["solved_per_level"]))
            summary["policies"][name]["diff_vs_fp32"] = round(float(diff.mean()), 4)
            summary["policies"][name]["diff_se"] = round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 4)
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "solved_per_level"}
                      for k, v in summary["policies"].items()}, indent=2))


if __name__ == "__main__":
    main()
