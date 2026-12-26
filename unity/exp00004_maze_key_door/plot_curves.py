"""exp00004 の 2 条件(出口の報酬だけ・初めての部屋の報酬あり)× 2 seed の、学習中の成功率と val の指標の推移を 1 枚の図にする。

使い方:
    .venv/bin/python unity/exp00004_maze_key_door/plot_curves.py
"""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
from lib_common.plots import EvalPanel, plot_condition_comparison  # noqa: E402

CONDITIONS = {"exit reward only": "none", "+0.1 per new room": "count"}
SEEDS = (1, 2)


def main() -> None:
    runs = {label: [EXP_DIR / "runs" / f"{key}_s{s}" / "log.jsonl" for s in SEEDS
                    if (EXP_DIR / "runs" / f"{key}_s{s}" / "log.jsonl").exists()]
            for label, key in CONDITIONS.items()}
    plot_condition_comparison(
        runs, EXP_DIR / "figures" / "training_curves.png", train_ylabel="success rate (training episodes)",
        panels=[EvalPanel("Success rate", lambda r: r["success"], "success (%)", percent=True),
                EvalPanel("Key picked up", lambda r: r["key"], "key (%)", percent=True),
                EvalPanel("Rooms visited", lambda r: r["visited"], "visited rooms (%)", percent=True)],
        split="val", train_window=10)


if __name__ == "__main__":
    main()
