"""各 run の最後の評価(best の重み)を、README の結果の表(Markdown)にして出す。

使い方:
    .venv/bin/python unity/exp00005_sokoban/summarize_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
# (表の行の名前, run の名前の頭)。seed は 1・2
ROWS = [
    ("none(一様)", "none"),
    ("stages(箱 1→2→3→4 個)", "stages"),
    ("plr(保持 4,000 面)", "plr"),
    ("plr(保持 128,000 面)", "plr128k"),
    ("none の続き(+200M)", "none_ftb"),
]
SETS = [("通常の test", "boxoban_test"), ("通常の val", "boxoban_valid"), ("medium", "boxoban_medium_valid"),
        ("hard", "boxoban_hard")]


def final(run: str) -> dict | None:
    path = EXP_DIR / "runs" / run / "log.jsonl"
    if not path.exists():
        return None
    records = [json.loads(line) for line in path.read_text().splitlines() if '"final_test"' in line]
    return records[-1] if records else None


def main() -> None:
    header = "| 条件 | seed | " + " | ".join(name for name, _ in SETS) + " |"
    print(header)
    print("|" + "---|" * (len(SETS) + 2))
    for label, prefix in ROWS:
        for seed in (1, 2):
            rec = final(f"{prefix}_s{seed}")
            if rec is None:
                cells = ["未測定"] * len(SETS)
            else:
                cells = [f"{rec[key]['success'] * 100:.1f}%" for _, key in SETS]
            print(f"| {label} | {seed} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
