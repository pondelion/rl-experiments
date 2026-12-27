"""学習した方策を、Python を通さず Unity の中(Inference Engine)だけで走らせて成績を測る。

元: exp00005 の eval_in_unity.py(方策ごとに評価用のビルドを起動し、結果の JSON を集める)。
差分: 面の代わりにコースの番号で測り、完走率・周回の時間を集める。

評価用の Windows のビルド(場面の CarRacing の RaceDemo に方策を割り当てたもの)を、方策ごとに 1 つずつ起動する:
    -policy 名前 -evalStart 最初のコースの番号 -evalCount コースの数 -evalOut 結果の JSON
番号の続くコースをスタートの位置から 1 回ずつ走らせる(方策の平均の行動。Python での評価と同じ)。

使い方:
    .venv/bin/python unity/exp00006_car_racing/eval_in_unity.py --build <exe のパス> \
        --policies ray_s1,ray_s1_uint8 --out unity/exp00006_car_racing/runs/unity_eval.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

TEST_START = 2_000_000  # race_env.py の TEST_START と同じ


def windows_path(path: Path) -> str:
    """WSL のパスを Windows のパスにする(Unity の側に渡すため)。"""
    return subprocess.run(["wslpath", "-w", str(path)], check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True, help="評価用の Windows のビルドの exe(WSL から見たパス)")
    parser.add_argument("--policies", required=True, help="カンマ区切りの方策の名前")
    parser.add_argument("--start", type=int, default=TEST_START)
    parser.add_argument("--count", type=int, default=100)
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
            [args.build, "-batchmode", "-policy", name, "-evalStart", str(args.start), "-evalCount", str(args.count),
             "-evalOut", windows_path(result)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), result)

    summary = {"start": args.start, "count": args.count, "policies": {}}
    for name, (proc, result) in procs.items():
        proc.wait()
        data = json.loads(result.read_text())
        # 名前の方策が見つからないと、Unity の側はランダムな行動で走るので、方策の名前を必ず確かめる
        if data["policy"] != name or len(data["lapped"]) != args.count:
            raise RuntimeError(f"{name}: Unity の側の結果が違う(方策 {data['policy']}、コース {len(data['lapped'])} 個)")
        lapped, seconds = np.array(data["lapped"]), np.array(data["seconds"])
        summary["policies"][name] = {
            "lap_rate": round(float(lapped.mean()), 4),
            "lap_seconds": round(float(seconds[lapped == 1].mean()), 2) if lapped.any() else None,
            "lapped_per_track": data["lapped"]}
    # 8 ビット版と fp32 の完走の差を、同じコースどうしの差の平均 ± 標準誤差で出す
    for name in list(summary["policies"]):
        base = name.removesuffix("_uint8")
        if name.endswith("_uint8") and base in summary["policies"]:
            diff = (np.array(summary["policies"][name]["lapped_per_track"])
                    - np.array(summary["policies"][base]["lapped_per_track"]))
            summary["policies"][name]["diff_vs_fp32"] = round(float(diff.mean()), 4)
            summary["policies"][name]["diff_se"] = round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 4)
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "lapped_per_track"}
                      for k, v in summary["policies"].items()}, indent=2))


if __name__ == "__main__":
    main()
