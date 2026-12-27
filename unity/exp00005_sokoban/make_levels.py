"""カリキュラムの易しい段階に使う、箱が 1〜3 個の 10 x 10 の倉庫番の面を作る。

作り方(gym-sokoban・Boxoban の面と同じ考え方。コードは自作):
1. 部屋の形: 盤面の内側をランダムに歩き、通った所に 3 x 3 の形(5 種類のどれか)で床を掘る。
   歩く回数は 1.7 × (縦 + 横) = 34、向きを変える確率は 0.35(gym-sokoban の既定値と同じ)。外周は必ず壁。
2. 目標と人: 床のマスからランダムに選ぶ。
3. 逆向きに遊ぶ: 箱を全部目標に乗せた完成形から始め、人が「箱を引く・ただ歩く」を繰り返して崩す。
   引いた手順を前向きにたどれば押して戻せるので、どの面も必ず解ける。
   ランダムな逆向きの歩み(長さ 300)を 100 本試し、途中の状態のうち
   「箱を動かした回数(別の箱に移った回数)× 箱の目標からの距離の和」が最大のものを面にする(gym-sokoban と同じ点数)。
4. Boxoban の面と同じく、最初から目標に乗っている箱があるもの、人が目標の上に立つものは使わない。

出力は Boxoban と同じ形式のテキスト(「; 番号」の行の後に 10 行の盤面)。

使い方:
    .venv/bin/python unity/exp00005_sokoban/make_levels.py --out unity/data/exp00005_levels \
        --boxes 1,2,3 --train 20000 --valid 1000 --test 1000
"""

from __future__ import annotations

import argparse
import random
import time
from multiprocessing import Pool
from pathlib import Path

SIZE = 10
# 床を掘る 3 x 3 の形(gym-sokoban と同じ 5 種類: 縦の線、横の線、L 字 2 つ、十字)
MASKS = [
    [(0, 1), (1, 1), (2, 1)],
    [(1, 0), (1, 1), (1, 2)],
    [(1, 1), (1, 2), (2, 1)],
    [(0, 1), (1, 0), (1, 1)],
    [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)],
]
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def make_room(rng: random.Random) -> list[list[bool]]:
    """床なら True の 10 x 10 の格子を作る(外周は必ず壁)。"""
    floor = [[False] * SIZE for _ in range(SIZE)]
    r, c = rng.randrange(1, SIZE - 1), rng.randrange(1, SIZE - 1)
    direction = rng.choice(MOVES)
    for _ in range(int(1.7 * (SIZE + SIZE))):
        if rng.random() < 0.35:
            direction = rng.choice(MOVES)
        r = min(max(r + direction[0], 1), SIZE - 2)
        c = min(max(c + direction[1], 1), SIZE - 2)
        for dr, dc in rng.choice(MASKS):
            rr, cc = r + dr - 1, c + dc - 1
            if 0 < rr < SIZE - 1 and 0 < cc < SIZE - 1:
                floor[rr][cc] = True
    return floor


def reverse_play(floor, targets, player, rng: random.Random, walks: int = 100, length: int = 300):
    """完成形から逆向きに遊び、点数が最大の (箱の位置, 人の位置) を返す。崩せなければ None。"""
    best, best_score = None, 0
    for _ in range(walks):
        boxes = {t: t for t in targets}  # 今の位置 → 元の目標
        pos = player
        last_box, swaps = None, 0
        for _ in range(length):
            dr, dc = rng.choice(MOVES)
            nxt = (pos[0] + dr, pos[1] + dc)
            if not floor[nxt[0]][nxt[1]] or nxt in boxes:
                continue
            behind = (pos[0] - dr, pos[1] - dc)
            # 人の後ろに箱があれば、半分の確率で引く(箱は人がいたマスに来る)
            if behind in boxes and rng.random() < 0.5:
                origin = boxes.pop(behind)
                boxes[pos] = origin
                if last_box != origin:
                    swaps += 1
                    last_box = origin
            pos = nxt
            if any(p in targets for p in boxes):
                continue  # 目標に乗ったままの箱がある状態は使わない
            if pos in targets:
                continue  # 人が目標の上にいる状態は使わない
            displacement = sum(abs(p[0] - o[0]) + abs(p[1] - o[1]) for p, o in boxes.items())
            score = swaps * displacement
            if score > best_score:
                best_score, best = score, (frozenset(boxes), pos)
    return best


def make_level(seed: int, num_boxes: int) -> str:
    """種 seed から面を 1 つ作り、10 行の文字列にする(作れるまで種をずらして試す)。"""
    attempt = 0
    while True:
        rng = random.Random(seed * 1000 + attempt)
        attempt += 1
        floor = make_room(rng)
        cells = [(r, c) for r in range(SIZE) for c in range(SIZE) if floor[r][c]]
        if len(cells) < num_boxes + 2:
            continue
        chosen = rng.sample(cells, num_boxes + 1)
        targets, player = set(chosen[:num_boxes]), chosen[num_boxes]
        result = reverse_play(floor, targets, player, rng)
        if result is None:
            continue
        boxes, pos = result
        rows = []
        for r in range(SIZE):
            row = []
            for c in range(SIZE):
                cell = (r, c)
                if not floor[r][c]:
                    row.append("#")
                elif cell == pos:
                    row.append("@")
                elif cell in boxes:
                    row.append("$")
                elif cell in targets:
                    row.append(".")
                else:
                    row.append(" ")
            rows.append("".join(row))
        return "\n".join(rows)


def _work(args):
    return make_level(*args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--boxes", default="1,2,3")
    parser.add_argument("--train", type=int, default=20000)
    parser.add_argument("--valid", type=int, default=1000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    out = Path(args.out)
    # 分け方ごとに種の範囲を分ける(学習・val・test で同じ面が出ないように)
    # val・test を先に作り、学習の面からは val・test と同じ面を除く(箱が少ない小さい面では、同じ面がまれにできる)
    splits = {"valid": (10_000_000, args.valid), "test": (20_000_000, args.test), "train": (0, args.train)}
    with Pool(args.workers) as pool:
        for n in [int(x) for x in args.boxes.split(",")]:
            heldout: set[str] = set()
            for split, (base, count) in splits.items():
                t0 = time.time()
                # 箱の数ごとにも種をずらす
                jobs = [(n * 100_000_000 + base + i, n) for i in range(count)]
                levels = pool.map(_work, jobs, chunksize=64)
                if split == "train":
                    levels = [lv for lv in levels if lv not in heldout]
                else:
                    heldout.update(levels)
                count = len(levels)
                path = out / f"boxes{n}" / f"{split}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(f"; {i}\n{lv}\n\n" for i, lv in enumerate(levels)))
                print(f"boxes {n} {split}: {count} levels, {len(set(levels))} distinct, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
