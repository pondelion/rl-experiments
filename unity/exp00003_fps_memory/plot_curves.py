"""exp00003 の 3 条件(記憶なし・画像 4 枚・LSTM)× 2 seed と、追加の条件(画像 4 枚、新しい画像だけで始める)
の、学習中の報酬と val の指標の推移を 1 枚の図にする。

使い方:
    .venv/bin/python unity/exp00003_fps_memory/plot_curves.py
"""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
from lib_common.plots import EvalPanel, plot_condition_comparison  # noqa: E402

CONDITIONS = {"none (no memory)": "none", "stack4 (4 frames)": "stack4", "lstm": "lstm",
              "stack4, latest-frame init": "stack4_latest"}
SEEDS = (1, 2)


def main() -> None:
    runs = {label: [EXP_DIR / "runs" / f"{key}_s{s}" / "log.jsonl" for s in SEEDS
                    if (EXP_DIR / "runs" / f"{key}_s{s}" / "log.jsonl").exists()]
            for label, key in CONDITIONS.items()}
    plot_condition_comparison(
        runs, EXP_DIR / "figures" / "training_curves.png", train_ylabel="return per episode",
        panels=[EvalPanel("Targets hit per episode", lambda r: r["hits"], "hits"),
                EvalPanel("Hit accuracy", lambda r: r["accuracy"], "accuracy (%)", percent=True)],
        split="val", train_window=5)


if __name__ == "__main__":
    main()
