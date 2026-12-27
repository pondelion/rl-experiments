"""exp00006 の観測の条件 × 2 seed の、学習中に 1 周できた割合と、val(見たことのないコース 100 個)の完走率・周回の時間の推移を図にする。

図は 2 枚:
- figures/training_curves.png: 同じ設定(車 128 台、200 万回の行動)で観測だけを変えた比較(camera / camera + ずらしの増強 / ray)
- figures/ray_long_curves.png: 距離センサーの条件を長く(車 256 台、2,000 万回)学習したもの

使い方:
    .venv/bin/python unity/exp00006_car_racing/plot_curves.py
"""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
from lib_common.plots import EvalPanel, load_log, plot_condition_comparison  # noqa: E402

SEEDS = (1, 2)
SAME_SETTING = {"camera": "camera", "camera + random shift": "camera_shift", "ray": "ray_like_camera"}
RAY_LONG = {"ray (20M steps, 256 cars)": "ray"}
# camera は 150 万回の評価のあとで学習が止まったので、そこで保存した重みから残りを別の run(camera_s{n}_rest)で続けた
CAMERA_RESUME_STEP = 1_507_328


def camera_records(seed: int) -> list[dict]:
    """camera の 2 つの run の記録を、通しの行動の回数でつないだものを返す。"""
    first = [r for r in load_log(EXP_DIR / "runs" / f"camera_s{seed}" / "log.jsonl")
             if "global_step" in r and r["global_step"] <= CAMERA_RESUME_STEP]
    rest_path = EXP_DIR / "runs" / f"camera_s{seed}_rest" / "log.jsonl"
    rest = [{**r, "global_step": r["global_step"] + CAMERA_RESUME_STEP}
            for r in (load_log(rest_path) if rest_path.exists() else []) if "global_step" in r]
    return first + rest


def runs_of(conditions: dict[str, str]) -> dict[str, list]:
    return {label: [camera_records(s) if key == "camera" else p for s in SEEDS
                    if (p := EXP_DIR / "runs" / f"{key}_s{s}" / "log.jsonl").exists()]
            for label, key in conditions.items()}


def main() -> None:
    panels = [EvalPanel("Lap rate", lambda r: r["lap_rate"], "lap rate (%)", percent=True),
              EvalPanel("Lap time", lambda r: r["lap_seconds"], "lap time (s)")]
    common = dict(train_ylabel="lap rate (training episodes)", panels=panels, split="val", train_window=10,
                  train_key="train_lap_rate", train_title="Training lap rate")
    plot_condition_comparison(runs_of(SAME_SETTING), EXP_DIR / "figures" / "training_curves.png", **common)
    plot_condition_comparison(runs_of(RAY_LONG), EXP_DIR / "figures" / "ray_long_curves.png", **common)


if __name__ == "__main__":
    main()
