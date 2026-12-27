"""exp00005 の面の出し方の条件 × 2 seed の、学習中の成功率と val(Boxoban valid の 1,000 面)の成功率の推移を図にする。

図は 2 枚:
- figures/training_curves.png: 面の出し方の比較(none / stages / plr / plr の保持 128,000 面)。どれも乱数の初期値から 100M 行動
- figures/finetune_curves.png: none の best の重みから続けて学習したもの(横軸は続きの学習を始めてからの行動の回数)

使い方:
    .venv/bin/python unity/exp00005_sokoban/plot_curves.py
"""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
from lib_common.plots import EvalPanel, load_log, plot_condition_comparison  # noqa: E402

CONDITIONS = {"none (uniform)": "none", "stages (1→2→3→4 boxes)": "stages",
              "plr (buffer 4,000)": "plr", "plr (buffer 128,000)": "plr128k"}
SEEDS = (1, 2)
# none の続きの学習は、途中(5,000 万回の行動)で一度止まり、その時点の重みから残りの 1.5 億回を別の run(none_ftb)として回した
FT_FIRST, FT_REST, FT_RESUME_STEP = "none_ft", "none_ftb", 50_003_968


def finetune_records(seed: int) -> list[dict]:
    """none の続きの学習の 2 つの run の記録を、続きの学習を始めてからの行動の回数でつないだものを返す。"""
    first = [r for r in load_log(EXP_DIR / "runs" / f"{FT_FIRST}_s{seed}" / "log.jsonl")
             if "global_step" in r and r["global_step"] <= FT_RESUME_STEP]
    rest = [{**r, "global_step": r["global_step"] + FT_RESUME_STEP}
            for r in load_log(EXP_DIR / "runs" / f"{FT_REST}_s{seed}" / "log.jsonl") if "global_step" in r]
    return first + rest


def runs_of(conditions: dict[str, str]) -> dict[str, list[Path]]:
    return {label: [p for s in SEEDS if (p := EXP_DIR / "runs" / f"{key}_s{s}" / "log.jsonl").exists()]
            for label, key in conditions.items()}


def main() -> None:
    panels = [EvalPanel("Success rate", lambda r: r["success"], "success (%)", percent=True)]
    common = dict(train_ylabel="success rate (training episodes)", panels=panels, split="boxoban_valid",
                  split_label="val", train_window=10, train_key="train_success", train_title="Training success")
    plot_condition_comparison(runs_of(CONDITIONS), EXP_DIR / "figures" / "training_curves.png", **common)
    plot_condition_comparison({"none → continued (+200M)": [finetune_records(s) for s in SEEDS]},
                              EXP_DIR / "figures" / "finetune_curves.png", **common)


if __name__ == "__main__":
    main()
