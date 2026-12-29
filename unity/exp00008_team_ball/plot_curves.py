"""exp00008 の条件ごとの、学習中のゴールの割合と、val・test の得点の推移を図にする。

PBT とリーグは、評価のときの 1 番の個体(Elo が最も高い個体)の得点を描く。

使い方:
    .venv/bin/python unity/exp00008_team_ball/plot_curves.py
"""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
from lib_common.plots import EvalPanel, plot_condition_comparison  # noqa: E402

CONDITIONS = {"self-play (latest)": "self_latest_progress_s1", "self-play (past)": "self_past_progress_s1",
              "PBT": "pbt_s1", "league": "league_s1", "camera (self-play past)": "self_past_camera_s1"}


def main() -> None:
    runs = {label: [p] for label, key in CONDITIONS.items() if (p := EXP_DIR / "runs" / key / "log.jsonl").exists()}
    panels = [EvalPanel("Score", lambda r: r["score"], "score (win 1, draw 0.5)", split="val"),
              EvalPanel("Score", lambda r: r["score"], "score (win 1, draw 0.5)", split="test")]
    plot_condition_comparison(runs, EXP_DIR / "figures" / "training_curves.png", train_ylabel="goal rate (training matches)",
                              panels=panels, train_key="train_goal_rate", train_title="Training goal rate", train_window=5)


if __name__ == "__main__":
    main()
