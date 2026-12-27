"""各 run の最後の評価(best の重み)を、README の結果の表(Markdown)にして出す。

使い方:
    .venv/bin/python unity/exp00006_car_racing/summarize_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
# (表の行の名前, run の名前の頭)。seed は 1・2
ROWS = [
    ("camera(車 128 台・200 万回)", "camera"),
    ("camera + ずらしの増強(車 128 台・200 万回)", "camera_shift"),
    ("ray(車 128 台・200 万回)", "ray_like_camera"),
    ("ray(車 256 台・2,000 万回)", "ray"),
]


def final(run: str) -> dict | None:
    """run の最後の評価(best の重みの val・test)。

    camera は、150 万回から続けた run(_rest)と比べて、学習中の val の最高値(best の重みを選んだのと同じ値)が高い方。
    最後の評価で測り直した val は比べるのに使わない(同じ重みでも測るたびに数ポイント変わるため)。
    """
    candidates = [run, f"{run}_rest"] if run.startswith("camera_s") else [run]
    best, best_score = None, -1.0
    for name in candidates:
        path = EXP_DIR / "runs" / name / "log.jsonl"
        if not path.exists():
            continue
        records = [json.loads(line) for line in path.read_text().splitlines()]
        finals = [r for r in records if r.get("event") == "final_test"]
        score = max((r["val"]["lap_rate"] for r in records if r.get("event") == "eval"), default=-1.0)
        if finals and score > best_score:
            best, best_score = finals[-1], score
    return best


def main() -> None:
    print("| 条件 | seed | test の完走率 | test の周回の時間 | val の完走率 | val の周回の時間 |")
    print("|---|---|---|---|---|---|")
    for label, prefix in ROWS:
        for seed in (1, 2):
            r = final(f"{prefix}_s{seed}")
            if r is None:
                print(f"| {label} | {seed} | 未測定 | 未測定 | 未測定 | 未測定 |")
                continue
            cells = []
            for split in ("test", "val"):
                cells += [f"{r[split]['lap_rate']:.0%}", f"{r[split]['lap_seconds']:.2f} 秒"]
            print(f"| {label} | {seed} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
