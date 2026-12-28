"""学習の記録(log.jsonl)から、学習中の報酬と評価の指標の推移の図を作る。

図は指標ごとに 1 枚ずつ横に並べる(縦軸を 2 つ持つ図にはしない)。val と test は、どの図でも同じ色にする。
図の中の文字は英語(日本語のフォントがない環境でも崩れないように)。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# 色: 1 = val(青)、2 = test(橙)。学習中の値は val と同じ青を使わず、文字の色に近い灰色にする
COLORS = {"val": "#257de0", "test": "#f47230", "train": "#666666"}
TEXT, GRID = "#191919", "#e6e6e6"


@dataclass
class EvalPanel:
    """評価(event = "eval")の 1 つの指標の図。

    Attributes:
        title: 図の題。
        value: val・test の結果の dict から値を取り出す関数。
        ylabel: 縦軸の名前。
        percent: 値を % で出すか(0〜1 の値を 100 倍する)。
        split: この図だけ別の評価の集まりを描くときのキー("test_new_pair" など)。省略すると図全体の split。
    """

    title: str
    value: Callable[[dict], float]
    ylabel: str
    percent: bool = False
    split: str | None = None


def load_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _style(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.set_xlabel("environment steps", fontsize=9, color=TEXT)
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, colors=TEXT)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k"))


def plot_training_curves(log_path: Path, out_path: Path, train_ylabel: str, panels: list[EvalPanel],
                         train_window: int = 1, markers: dict[str, float] | None = None) -> None:
    """学習中の報酬の図と、評価の指標の図を横に並べて PNG に保存する。

    Args:
        log_path: 学習の記録(log.jsonl)。
        out_path: 保存先の PNG。
        train_ylabel: 学習中の報酬の縦軸の名前。
        panels: 評価の指標の図(左から順に並べる)。
        train_window: 学習中の報酬を何回分の記録で平均してならすか(1 ならそのまま)。
        markers: 縦の点線で印を付ける行動の回数と、その名前(例: {"best (val)": 153600})。
    """
    records = load_log(log_path)
    train = [(r["global_step"], r["train_return"]) for r in records
             if r["event"] == "train" and r.get("train_return") is not None]
    evals = [r for r in records if r["event"] == "eval"]

    fig, axes = plt.subplots(1, 1 + len(panels), figsize=(4.2 * (1 + len(panels)), 3.3), dpi=130)
    ax = axes[0]
    steps, values = np.array([s for s, _ in train]), np.array([v for _, v in train])
    if train_window > 1 and len(values) >= train_window:
        kernel = np.ones(train_window) / train_window
        values = np.convolve(values, kernel, mode="valid")
        steps = steps[train_window - 1:]
    ax.plot(steps, values, color=COLORS["train"], linewidth=2)
    _style(ax, "Training episode return", train_ylabel)

    eval_steps = [r["global_step"] for r in evals]
    for ax, panel in zip(axes[1:], panels):
        for split in ("val", "test"):
            y = np.array([panel.value(r[split]) for r in evals]) * (100 if panel.percent else 1)
            ax.plot(eval_steps, y, color=COLORS[split], linewidth=2, marker="o", markersize=4, label=split)
        _style(ax, panel.title, panel.ylabel)
        ax.legend(fontsize=8, frameon=False)

    for ax in axes:
        for name, step in (markers or {}).items():
            ax.axvline(step, color="#9c9c9c", linewidth=1, linestyle="--")
            ax.text(step, ax.get_ylim()[1], f" {name}", fontsize=7, color="#666666", va="top", ha="left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


# 条件を比べる図の色(既定の配色の 1〜5 番目。この順なら色覚の違いがあっても見分けやすい。凡例も付ける)
CONDITION_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def plot_condition_comparison(runs: dict[str, list[Path]], out_path: Path, train_ylabel: str,
                              panels: list[EvalPanel], split: str = "val", train_window: int = 1,
                              train_key: str = "train_return", train_title: str = "Training episode return",
                              split_label: str | None = None) -> None:
    """条件ごと(seed が複数ならその本数)の学習中の報酬と、評価の指標の推移を 1 枚に重ねて PNG に保存する。

    条件は色で分け、同じ条件の seed は同じ色の線にする。

    Args:
        runs: 条件の名前 → その条件の run の学習の記録(log.jsonl のパスか、読み込み済みの記録の list)の一覧。並びの順に色を割り当てる(5 つまで)。
        out_path: 保存先の PNG。
        train_ylabel: 学習中の報酬の縦軸の名前。
        panels: 評価の指標の図。
        split: 評価の記録のどのキーの値を描くか("val" か "test" など)。
        train_window: 学習中の報酬をならす回数。
        train_key: 学習中の値として描く、学習の記録のキー。
        train_title: 学習中の値の図の題。
        split_label: 評価の図の題に括弧で付ける名前(省略すると split)。
    """
    fig, axes = plt.subplots(1, 1 + len(panels), figsize=(4.2 * (1 + len(panels)), 3.3), dpi=130)
    for color, (name, paths) in zip(CONDITION_COLORS, runs.items()):
        for k, path in enumerate(paths):
            records = load_log(path) if isinstance(path, Path) else path  # 読み込み済みの記録も渡せる
            label = name if k == 0 else None  # 凡例は条件ごとに 1 つ
            train = [(r["global_step"], r[train_key]) for r in records
                     if r["event"] == "train" and r.get(train_key) is not None]
            steps, values = np.array([s for s, _ in train]), np.array([v for _, v in train])
            if train_window > 1 and len(values) >= train_window:
                values = np.convolve(values, np.ones(train_window) / train_window, mode="valid")
                steps = steps[train_window - 1:]
            axes[0].plot(steps, values, color=color, linewidth=1.5, label=label)
            evals = [r for r in records if r["event"] == "eval"]
            for ax, panel in zip(axes[1:], panels):
                y = np.array([panel.value(r[panel.split or split]) for r in evals]) * (100 if panel.percent else 1)
                ax.plot([r["global_step"] for r in evals], y, color=color, linewidth=1.5,
                        marker="o", markersize=3, label=label)
    _style(axes[0], train_title, train_ylabel)
    for ax, panel in zip(axes[1:], panels):
        _style(ax, f"{panel.title} ({panel.split or split_label or split})", panel.ylabel)
    for ax in axes:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
