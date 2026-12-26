"""exp00001 の学習中の報酬と、val・test の成功率・目標までの行動の回数の推移の図を作る。

使い方:
    .venv/bin/python unity/exp00001_hello_world/plot_curves.py
"""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
from lib_common.plots import EvalPanel, plot_training_curves  # noqa: E402

if __name__ == "__main__":
    plot_training_curves(
        EXP_DIR / "runs/ppo_default/log.jsonl", EXP_DIR / "figures/training_curves.png",
        train_ylabel="mean episode return",
        panels=[EvalPanel("Success rate", lambda r: r["success_rate"], "success rate (%)", percent=True),
                EvalPanel("Steps to reach the target", lambda r: r["length"], "decisions per episode")],
        train_window=5,  # 1 回の更新ごとの平均を、5 回分でならす
    )
