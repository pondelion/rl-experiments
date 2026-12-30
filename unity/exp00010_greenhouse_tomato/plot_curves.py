"""exp00010 の段 1 の条件(場面の版 1〜3)と段 2a ごとの、評価の推移を図にする。

描く値(どれも mask AP、評価のたびに EMA のモデルで測った値):
- Unity の val(版 1。全条件で同じ画像)
- 実写の val(Laboro Tomato の train から選んだ 150 枚)のクラスを区別しない値。Laboro の熟度のクラスは赤い部分の割合で
  分けてあり、この exp のクラスと定義が違うため、こちらを主に見る
- 実写の val の 3 クラスの値(参考)

版 1 は学習中に実写を測っていないので、最後に測った値(results/ の json)を点で描く。

使い方:
    .venv/bin/python unity/exp00010_greenhouse_tomato/plot_curves.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent
RUNS = {"scene v1": "gtr_light_cnxtt_dinov3_stream_random_200k",
        "scene v2": "gtr_light_cnxtt_dinov3_stream_random_scene_v2_200k",
        "scene v3": "gtr_light_cnxtt_dinov3_stream_random_scene_v3_200k",
        "scene v3 + PPO scene policy (2a)": "gtr_light_cnxtt_dinov3_stream_ppo_teacher_scene_v3_200k"}
PANELS = [("Unity val (scene v1)", "val_mask_AP", None),
          ("Real val, class-agnostic", "real_val_mask_agnostic_AP", "mask_agnostic"),
          ("Real val, 3 classes (reference)", "real_val_mask_AP", "mask")]


def main() -> None:
    fig, axes = plt.subplots(1, len(PANELS), figsize=(5 * len(PANELS), 4))
    for label, name in RUNS.items():
        hist = EXP_DIR / "runs" / name / "history.jsonl"
        if not hist.exists():
            continue
        evals = [r for r in map(json.loads, hist.open()) if r.get("event") == "eval"]
        result = EXP_DIR / "results" / f"{name}.json"
        final = json.loads(result.read_text()) if result.exists() else {}
        for ax, (title, key, real_key) in zip(axes, PANELS):
            pts = [(r["step"], r[key]) for r in evals if key in r]
            if pts:
                ax.plot(*zip(*pts), marker="o", label=label)
            elif real_key and "real_val_laboro" in final:
                # 学習中に測っていない条件は、best.pt で最後に測った値を点で描く
                ax.plot([final["best_step"]], [final["real_val_laboro"][real_key]["AP"]], marker="*", markersize=12,
                        linestyle="none", label=f"{label} (best.pt only)")
    for ax, (title, _, _) in zip(axes, PANELS):
        ax.set_title(title)
        ax.set_xlabel("update step (batch 16)")
        ax.set_ylabel("mask AP")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    out = EXP_DIR / "figures" / "training_curves.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    main()
