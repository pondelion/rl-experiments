"""Unity の側で使う決まったデータ(単語の表と、評価の配置)を C# のファイルに書き出す。

- 単語の表(instructions.VOCAB): デモで、入力した英文を単語の番号の列にする(単語の埋め込みを学習した方策の入力)
- 評価の配置(val・test 4 種、各 200): デモの「test の配置」と、Unity の中での評価(Python と同じ配置で比べる)

使い方:
    .venv/bin/python unity/exp00007_language_fetch/export_unity_data.py <Unity の exp00007 の Scripts フォルダ>/FetchData.cs
"""

from __future__ import annotations

import json
import sys

from instructions import (AUG_TRAIN_WORDS, COLORS, EVAL_EPISODES, MAX_TOKENS, SHAPES, SPLITS, TRAIN_WORDS, UNKNOWN_ID,
                          VOCAB, make_episode)


def main() -> None:
    out = sys.argv[1]
    lines = [
        "// export_unity_data.py が書き出したファイル。手で直さない。",
        "public static class FetchData",
        "{",
        f"    public const int MaxTokens = {MAX_TOKENS}, UnknownId = {UNKNOWN_ID};",
        "    /// <summary>単語の表(番号 = 並びの番号 + 1。0 は空き)。</summary>",
        "    public static readonly string[] Vocab = { " + ", ".join(json.dumps(w) for w in VOCAB) + " };",
        "    /// <summary>単語の埋め込みを学習した方策が知っている単語(学習の文に出てくる単語。増強なし / あり)。</summary>",
        "    public static readonly string[] TrainWords = { " + ", ".join(json.dumps(w) for w in TRAIN_WORDS) + " };",
        "    public static readonly string[] AugTrainWords = { " + ", ".join(json.dumps(w) for w in AUG_TRAIN_WORDS) + " };",
        "    public static readonly string[] Splits = { " + ", ".join(json.dumps(s) for s in SPLITS) + " };",
        f"    public const int EpisodesPerSplit = {EVAL_EPISODES};",
        "    /// <summary>評価の配置: 集まりごとに EpisodesPerSplit 個。(配置の番号, 目標の色, 形, 台の色, 見た目)。</summary>",
        "    public static readonly int[] Episodes =",
        "    {",
    ]
    texts = []
    for split, start in SPLITS.items():
        for k in range(EVAL_EPISODES):
            e = make_episode(split, start + k)
            lines.append(f"        {e.seed}, {COLORS.index(e.color)}, {SHAPES.index(e.shape)}, {COLORS.index(e.pad)}, {e.look},")
            texts.append(e.text)
    lines += ["    };", "    /// <summary>評価の配置の指示の文(Episodes と同じ順)。</summary>", "    public static readonly string[] Texts =",
              "    {"]
    lines += [f"        {json.dumps(t)}," for t in texts]
    lines += ["    };", "}", ""]
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {out}: {len(VOCAB)} words, {len(texts)} episodes")


if __name__ == "__main__":
    main()
