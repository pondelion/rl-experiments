"""学習した方策を、Python を通さず Unity の中(Inference Engine)だけで動かして成績を測る。

元: exp00006 の eval_in_unity.py(方策ごとに評価用のビルドを起動し、結果の JSON を集める)。
差分: 方策 × 評価の集まり(val・test 4 種)ごとに起動し(同時に動かす数に上限)、成功率を集める。
  minilm の方策は、指示の文を Unity の中の all-MiniLM-L6-v2(デモと同じ 8 ビット)で埋め込みにして使う。

評価用の Windows のビルド(場面の FetchDemo に方策を割り当てたもの)を、次の引数で起動する:
    -policy 名前 -evalSplit 集まり -evalOut 結果の JSON
集まりの配置 200 個(Python の評価と同じ配置・文。FetchData.cs)を 1 回ずつ、最も確率が高い行動で動かす。

使い方:
    .venv/bin/python unity/exp00007_language_fetch/eval_in_unity.py --build <exe のパス> \
        --policies base_s1,base_s1_uint8 --out unity/exp00007_language_fetch/runs/unity_eval.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from instructions import EVAL_EPISODES, SPLITS


def windows_path(path: Path) -> str:
    """WSL のパスを Windows のパスにする(Unity の側に渡すため)。"""
    return subprocess.run(["wslpath", "-w", str(path)], check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True, help="評価用の Windows のビルドの exe(WSL から見たパス)")
    parser.add_argument("--policies", required=True, help="カンマ区切りの方策の名前")
    parser.add_argument("--splits", default=",".join(SPLITS))
    parser.add_argument("--parallel", type=int, default=6, help="同時に動かす Unity の数")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Unity の側が書く結果は、Windows から書ける場所(exe のフォルダ)に置いてから読む
    work = Path(args.build).resolve().parent / "eval_results"
    work.mkdir(exist_ok=True)

    t0 = time.time()
    jobs = [(p, s) for p in args.policies.split(",") for s in args.splits.split(",")]
    running, results = [], {}
    while jobs or running:
        while jobs and len(running) < args.parallel:
            name, split = jobs.pop(0)
            result = work / f"{name}_{split}.json"
            result.unlink(missing_ok=True)
            proc = subprocess.Popen([args.build, "-batchmode", "-policy", name, "-evalSplit", split,
                                     "-evalOut", windows_path(result)],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            running.append((proc, name, split, result))
        time.sleep(2)
        for job in [j for j in running if j[0].poll() is not None]:
            running.remove(job)
            _, name, split, result = job
            data = json.loads(result.read_text())
            # 名前の方策が見つからないと、Unity の側はランダムな行動で動くので、方策の名前と数を必ず確かめる
            if data["policy"] != name or data["split"] != split or len(data["success"]) != EVAL_EPISODES:
                raise RuntimeError(f"{name}/{split}: Unity の側の結果が違う({data['policy']}, {data['split']}, "
                                   f"{len(data['success'])} 個)")
            results.setdefault(name, {})[split] = data["success"]

    summary = {"policies": {}}
    for name, per_split in results.items():
        summary["policies"][name] = {split: {"success_rate": round(float(np.mean(s)), 4), "success": s}
                                     for split, s in per_split.items()}
    # 8 ビット版と fp32 の成功の差を、同じ配置どうしの差の平均 ± 標準誤差で出す
    for name, per_split in summary["policies"].items():
        base = name.removesuffix("_uint8").removesuffix("_fp16")
        if base != name and base in summary["policies"]:
            for split, r in per_split.items():
                diff = np.array(r["success"]) - np.array(summary["policies"][base][split]["success"])
                r["diff_vs_fp32"] = round(float(diff.mean()), 4)
                r["diff_se"] = round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 4)
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({n: {s: {k: v for k, v in r.items() if k != "success"} for s, r in p.items()}
                      for n, p in summary["policies"].items()}, indent=2))


if __name__ == "__main__":
    main()
