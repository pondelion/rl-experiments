"""exp00010: 段 2a の学習中に方策が選んだ場面の設定(ラウンドごと、history.jsonl の teacher の記録)を、Web のデモのビルド用の JSON にする。

カメラの距離・高さ・画角は -1(版 3 と同じ乱数)にする(学習では、方策が決めた中心に場面ごとの一様乱数を足していた)。
出力は Unity の GreenhouseBuilder.BuildWebVariant の -sceneParams に渡す({"items": [SceneParams, ...]})。

使い方(リポジトリ直下で):
    .venv/bin/python unity/exp00010_greenhouse_tomato/demo_scene_params.py --run unity/exp00010_greenhouse_tomato/runs/<段 2a の名前>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    items = []
    for line in (a.run / "history.jsonl").open():
        r = json.loads(line)
        if r.get("event") == "teacher" and "params" in r:
            items.append(r["params"] | {"cam_dist": -1.0, "cam_height": -1.0, "fov": -1.0})
    (a.run / "demo_scene_params.json").write_text(json.dumps({"items": items}))
    print(f"{len(items)} 個の設定 → {a.run / 'demo_scene_params.json'}")


if __name__ == "__main__":
    main()
