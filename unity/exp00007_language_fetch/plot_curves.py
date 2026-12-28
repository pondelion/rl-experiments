"""exp00007 の条件ごとの、学習中の成功率と、val・test(初めての組み合わせ)の成功率の推移を図にする。

図は 2 枚:
- figures/history_curves.png: 解けるまでの経緯(1 基準、2 カリキュラム、3 細かい段階 + 罰、9 寄せる配置、11 + 画像の補助の損失)
- figures/visaux_curves.png: 画像の補助の損失を入れた条件どうし(11〜15)

学習中の成功率は、カリキュラムで易しくした学習の配置での値(段階が上がると下がる)。

使い方:
    .venv/bin/python unity/exp00007_language_fetch/plot_curves.py
"""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
from lib_common.plots import EvalPanel, plot_condition_comparison  # noqa: E402

CLUSTER = "curriculum_cluster_penalty_grabfail"
HISTORY = {"1 base": "base", "2 curriculum": "curriculum", "3 finer stages + penalties": "curriculum_smooth_penalty",
           "9 clustered layout": CLUSTER, "11 + image aux loss": f"{CLUSTER}_langaux_visaux"}
VISAUX = {"11 image aux loss": f"{CLUSTER}_langaux_visaux", "12 + still penalty": f"{CLUSTER}_langaux_visaux_still",
          "13 MiniLM": f"{CLUSTER}_langaux_visaux_minilm", "14 + color/shape mates": f"{CLUSTER}_langaux_visaux_mates",
          "15 + text augmentation": f"{CLUSTER}_langaux_visaux_textaug"}


def runs_of(conditions: dict[str, str]) -> dict[str, list[Path]]:
    return {label: [EXP_DIR / "runs" / f"{key}_s1" / "log.jsonl"] for label, key in conditions.items()}


def main() -> None:
    success = lambda r: r["success_rate"]  # noqa: E731
    panels = [EvalPanel("Success", success, "success (%)", percent=True),
              EvalPanel("Success", success, "success (%)", percent=True, split="test_new_pair")]
    common = dict(train_ylabel="success (training layouts)", panels=panels, split="val", train_window=10,
                  train_key="train_success_rate", train_title="Training success")
    plot_condition_comparison(runs_of(HISTORY), EXP_DIR / "figures" / "history_curves.png", **common)
    plot_condition_comparison(runs_of(VISAUX), EXP_DIR / "figures" / "visaux_curves.png", **common)


if __name__ == "__main__":
    main()
