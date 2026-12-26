"""exp00002 の学習中の報酬と、val・test の当てた数・命中率の推移の図を作る。

使い方:
    .venv/bin/python unity/exp00002_fps_targets/plot_curves.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
from lib_common.plots import EvalPanel, load_log, plot_training_curves  # noqa: E402

RUN = EXP_DIR / "runs/mnv4s_ppo"

if __name__ == "__main__":
    records = load_log(RUN / "log.jsonl")
    best_step = max((r for r in records if r["event"] == "eval"), key=lambda r: r["val"]["hits"])["global_step"]
    stop_step = [r for r in records if r["event"] == "train"][-1]["global_step"]
    plot_training_curves(
        RUN / "log.jsonl", EXP_DIR / "figures/training_curves.png",
        train_ylabel="mean episode return (50 s)",
        panels=[EvalPanel("Targets hit per episode", lambda r: r["hits"], "hits (50 s episode)"),
                EvalPanel("Hit accuracy", lambda r: r["accuracy"], "hits / shots (%)", percent=True)],
        markers={"best (val)": best_step, "stopped": stop_step},
    )
    print(json.dumps({"best_step": best_step, "stop_step": stop_step}))
