"""Unity で書き出した正解データ(bbox・インスタンスマスク・キーポイント)が正しいかを数値で確かめる。

確かめること(フレームごと):
1. 画像の形式: rgb は 8 bit の 3 チャンネル、instance と depth は 16 bit の 1 チャンネル。
2. マスクに現れる番号の集合と、ラベル JSON の annotations の番号の集合が一致する。
3. JSON の bbox と area が、マスクから計算し直した値と一致する。
4. 向きの一致(マスクと RGB): 熟した実(ripeness >= 0.8)のマスク内の RGB は赤が緑より強く、
   未熟な実(ripeness < 0.07、いちばん緑の材質)では緑が赤より強い、という割合。マスクの上下が RGB とずれていれば下がる。
5. 向きの一致(キーポイントとマスク): 見えている(v=2)ヘタ・花落ちの点から、
   自分のマスクまでの距離(画素)。投影がずれていれば大きくなる。

確認用に、輪郭・bbox・キーポイントを重ねた画像(<番号>.jpg)と、描く前の画像(<番号>_raw.jpg)を results/gt_check/ に保存する。

使い方:
    .venv/bin/python unity/exp00010_greenhouse_tomato/check_gt.py <出力フォルダ> [--out <確認画像の保存先>]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

KEYPOINT_NAMES = ["pedicel", "calyx", "blossom_end"]
KEYPOINT_COLORS = [(0, 128, 255), (255, 255, 0), (255, 0, 255)]


def check_frame(root: Path, name: str, out_dir: Path | None) -> dict:
    """1 フレームを確かめ、集計用の数値を返す。"""
    rgb_img = Image.open(root / "rgb" / f"{name}.png")
    inst_img = Image.open(root / "instance" / f"{name}.png")
    depth_img = Image.open(root / "depth" / f"{name}.png")
    label = json.loads((root / "labels" / f"{name}.json").read_text())

    rgb = np.asarray(rgb_img.convert("RGB")).astype(np.float32)  # (H, W, 3)
    inst = np.asarray(inst_img).astype(np.int64)  # (H, W) 実の番号
    depth = np.asarray(depth_img).astype(np.int64)  # (H, W) [mm]
    formats = (rgb_img.mode, inst_img.mode, depth_img.mode)

    anns = {a["id"]: a for a in label["annotations"]}
    mask_ids = set(np.unique(inst).tolist()) - {0}

    # bbox・area をマスクから計算し直す(find_objects は番号ごとの外接スライスを返す)。
    bbox_bad, area_bad = 0, 0
    slices = ndimage.find_objects(inst)
    areas = np.bincount(inst.ravel())
    for i, a in anns.items():
        sl = slices[i - 1]
        x0, y0 = sl[1].start, sl[0].start
        bbox = [x0, y0, sl[1].stop - x0, sl[0].stop - y0]
        bbox_bad += bbox != a["bbox"]
        area_bad += int(areas[i]) != a["area"]

    # 向き(マスクと RGB): 面積が十分ある実だけで、色が熟度と合うか。
    color_ok, color_n = 0, 0
    for i, a in anns.items():
        if a["area"] < 300 or 0.07 <= a["ripeness"] < 0.8:
            continue
        r, g = rgb[inst == i][:, :2].mean(0)
        color_ok += (r > g) == (a["ripeness"] >= 0.8)
        color_n += 1

    # 向き(キーポイントとマスク): 自分のマスクまでの距離。
    dists = {k: [] for k in KEYPOINT_NAMES}
    vis_count = np.zeros(3, dtype=np.int64)  # v = 0, 1, 2 の数
    for i, a in anns.items():
        own = inst == i
        sl = slices[i - 1]
        ys, xs = np.nonzero(own[sl])
        ys, xs = ys + sl[0].start, xs + sl[1].start
        kp = np.asarray(a["keypoints"], dtype=np.float64).reshape(3, 3)  # (点, [x, y, v])
        for k, (x, y, v) in enumerate(kp):
            vis_count[int(v)] += 1
            if v == 2:
                dists[KEYPOINT_NAMES[k]].append(np.sqrt(((xs + 0.5 - x) ** 2 + (ys + 0.5 - y) ** 2).min()))

    if out_dir is not None:
        save_overlay(rgb, inst, anns, out_dir / f"{name}.jpg")
        rgb_img.convert("RGB").save(out_dir / f"{name}_raw.jpg", quality=90)  # 描く前の画像(見た目の比べ用)

    return {
        "name": name,
        "formats": formats,
        "ids_match": mask_ids == set(anns),
        "n_ann": len(anns),
        "bbox_bad": bbox_bad,
        "area_bad": area_bad,
        "color_ok": color_ok,
        "color_n": color_n,
        "dists": dists,
        "vis_count": vis_count,
        "depth_range_m": (depth[depth > 0].min() / 1000, depth.max() / 1000),
    }


def save_overlay(rgb: np.ndarray, inst: np.ndarray, anns: dict, path: Path) -> None:
    """RGB の上にマスク(実ごとに別の色で半透明に塗り、輪郭は白)・bbox(緑)・キーポイント(色付き。隠れている点は白抜き)を描く。"""
    edge = (inst != np.roll(inst, 1, axis=0)) | (inst != np.roll(inst, 1, axis=1))
    edge &= ndimage.binary_dilation(inst > 0)
    palette = np.random.default_rng(0).integers(60, 256, size=(inst.max() + 1, 3)).astype(np.float32)  # (番号数, 3)
    fg = inst > 0
    img = rgb.copy()
    img[fg] = 0.45 * img[fg] + 0.55 * palette[inst[fg]]
    img[edge] = 255
    pil = Image.fromarray(img.astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    for a in anns.values():
        if a["area"] < 100:
            continue
        x, y, w, h = a["bbox"]
        draw.rectangle([x, y, x + w - 1, y + h - 1], outline=(0, 255, 0))
        kp = np.asarray(a["keypoints"]).reshape(3, 3)
        for k, (u, v, vis) in enumerate(kp):
            if vis == 0:
                continue
            box = [u - 3, v - 3, u + 3, v + 3]
            if vis == 2:
                draw.ellipse(box, fill=KEYPOINT_COLORS[k])
            else:
                draw.ellipse(box, outline=KEYPOINT_COLORS[k])
    path.parent.mkdir(parents=True, exist_ok=True)
    pil.save(path, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "gt_check")
    args = parser.parse_args()

    names = sorted(p.stem for p in (args.root / "labels").glob("*.json"))
    results = [check_frame(args.root, n, args.out) for n in names]
    for r in results:
        print(
            f"{r['name']}: formats={r['formats']} ids_match={r['ids_match']} n_ann={r['n_ann']} "
            f"bbox_bad={r['bbox_bad']} area_bad={r['area_bad']} color_ok={r['color_ok']}/{r['color_n']} "
            f"v0/v1/v2={r['vis_count'].tolist()} depth[m]={r['depth_range_m'][0]:.2f}-{r['depth_range_m'][1]:.2f}"
        )
    print("自分のマスクまでの距離(画素、見えている点):")
    for k in KEYPOINT_NAMES:
        d = np.concatenate([r["dists"][k] for r in results]) if results else np.zeros(0)
        if len(d):
            print(f"  {k:12s} n={len(d):4d} 中央値={np.median(d):.2f} 95%点={np.percentile(d, 95):.2f} <=2px の割合={np.mean(d <= 2):.3f}")
    print(f"確認画像: {args.out}")


if __name__ == "__main__":
    main()
